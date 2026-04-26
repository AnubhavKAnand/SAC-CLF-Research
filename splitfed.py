"""
SplitFed Learning Pipeline.
- MobileNetV2 split at dynamic cut layer
- Student model with knowledge distillation
- Cascading offload chain management
- Gradient reverse routing
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torch.utils.data import DataLoader, Subset
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import config as cfg


# ─────────────────────────────────────────────
# Model Splitting
# ─────────────────────────────────────────────

class SplitMobileNet:
    """
    MobileNetV2 split into client-side and server-side at a dynamic cut layer.
    Manages the forward chain and gradient backpropagation.
    """

    def __init__(self, num_classes: int = cfg.NUM_CLASSES, device: str = 'cuda'):
        self.device = device
        self.num_classes = num_classes

        # Build MobileNetV2 with width=0.5 (smaller)
        self.full_model = models.mobilenet_v2(weights=None)
        # Modify first conv for smaller input and classifier for our classes
        self.full_model.classifier[1] = nn.Linear(
            self.full_model.classifier[1].in_features, num_classes
        )
        self.full_model = self.full_model.to(device)

        # Extract feature layers for splitting
        self.features = list(self.full_model.features)
        self.classifier = self.full_model.classifier
        self.total_layers = len(self.features)  # 19 layers (0-18)

    def get_client_model(self, lcut: int) -> nn.Sequential:
        """Get layers 0 to lcut-1 (client-side)."""
        lcut = min(lcut, self.total_layers)
        return nn.Sequential(*self.features[:lcut]).to(self.device)

    def get_server_model(self, lcut: int) -> nn.Module:
        """Get layers lcut to end + classifier (server-side)."""
        lcut = min(lcut, self.total_layers)

        class ServerModel(nn.Module):
            def __init__(self, features, classifier):
                super().__init__()
                self.features = nn.Sequential(*features)
                self.pool = nn.AdaptiveAvgPool2d(1)
                self.classifier = classifier

            def forward(self, x):
                x = self.features(x)
                x = self.pool(x)
                x = torch.flatten(x, 1)
                x = self.classifier(x)
                return x

        return ServerModel(self.features[lcut:], self.classifier).to(self.device)

    def get_smashed_data_size(self, lcut: int, input_size: int = cfg.IMAGE_SIZE) -> int:
        """Estimate activation size at cut layer in bytes."""
        # Use precomputed sizes or compute dynamically
        closest_lcut = min(cfg.SMASHED_DATA_SIZES.keys(), key=lambda k: abs(k - lcut))
        return cfg.SMASHED_DATA_SIZES[closest_lcut]

    def compute_client_flops(self, lcut: int) -> float:
        """Approximate FLOPs for client-side computation."""
        total_flops = cfg.TOTAL_MODEL_FLOPS
        frac = sum(cfg.FLOPS_PER_LAYER_FRACTION.get(i, 0)
                    for i in range(1, lcut + 1))
        return total_flops * frac

    def compute_server_flops(self, lcut: int) -> float:
        """Approximate FLOPs for server-side computation."""
        total_flops = cfg.TOTAL_MODEL_FLOPS
        frac = sum(cfg.FLOPS_PER_LAYER_FRACTION.get(i, 0)
                    for i in range(lcut + 1, cfg.TOTAL_LAYERS + 1))
        return total_flops * frac


# ─────────────────────────────────────────────
# Student Model (Lightweight, on-drone)
# ─────────────────────────────────────────────

class StudentModel(nn.Module):
    """
    Lightweight model that resides entirely on the drone.
    Trained via knowledge distillation from the server's soft labels.
    Architecture adapts based on drone's GPU memory.
    """

    def __init__(self, input_channels: int = 3, num_classes: int = cfg.NUM_CLASSES,
                 hidden_dim: int = cfg.STUDENT_HIDDEN_DIM,
                 num_layers: int = cfg.STUDENT_NUM_LAYERS):
        super().__init__()

        # Simple CNN student
        layers = []
        in_ch = input_channels
        for i in range(num_layers):
            out_ch = hidden_dim // (2 ** max(0, num_layers - i - 2))
            out_ch = max(out_ch, 16)
            layers.extend([
                nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ])
            in_ch = out_ch

        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(in_ch, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def kd_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
            labels: torch.Tensor, temperature: float = cfg.KD_TEMPERATURE,
            alpha: float = cfg.KD_ALPHA) -> torch.Tensor:
    """Knowledge distillation loss combining soft and hard targets."""
    soft_loss = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction='batchmean'
    ) * (temperature ** 2)

    hard_loss = F.cross_entropy(student_logits, labels)

    return alpha * soft_loss + (1 - alpha) * hard_loss


# ─────────────────────────────────────────────
# Chain Router & SplitFed Manager
# ─────────────────────────────────────────────

@dataclass
class OffloadResult:
    """Result of one SplitFed round for a drone."""
    drone_id: int
    success: bool
    chain: List[int]                # [drone_a, drone_b, ..., BS(-1)]
    total_latency: float = 0.0     # seconds
    total_energy: float = 0.0      # mAh
    compute_latency: float = 0.0
    comm_latency: float = 0.0
    used_student: bool = False
    lcut: int = 0
    loss: float = float('inf')
    accuracy: float = 0.0


class SplitFedManager:
    """
    Manages the full SplitFed pipeline for one round:
    1. Client forward pass (layers 1 to Lcut)
    2. Offload smashed data through chain
    3. Server forward pass (Lcut to output)
    4. Gradient backward through reverse chain
    5. Knowledge distillation to student model
    6. Fallback to student if chain fails
    """

    def __init__(self, device: str = 'cuda'):
        self.device = device
        self.split_model = SplitMobileNet(device=device)

        # Global model weights (aggregated across drones)
        self.global_model_state = self.split_model.full_model.state_dict()

        # Per-drone student models
        self.student_models: Dict[int, StudentModel] = {}
        self.student_optimizers: Dict[int, torch.optim.Adam] = {}

        # Server-side optimizer
        self.server_optimizer = torch.optim.Adam(
            self.split_model.full_model.parameters(), lr=cfg.LEARNING_RATE
        )

    def init_student(self, drone_id: int, gpu_mem: int):
        """Initialize student model adapted to drone's GPU memory."""
        # Scale hidden dim based on available memory
        if gpu_mem <= 256:
            hidden_dim = 64
            num_layers = 2
        elif gpu_mem <= 512:
            hidden_dim = 96
            num_layers = 2
        elif gpu_mem <= 1024:
            hidden_dim = 128
            num_layers = 3
        else:
            hidden_dim = 192
            num_layers = 3

        model = StudentModel(hidden_dim=hidden_dim, num_layers=num_layers).to(self.device)
        self.student_models[drone_id] = model
        self.student_optimizers[drone_id] = torch.optim.Adam(
            model.parameters(), lr=cfg.LEARNING_RATE
        )

    def execute_splitfed_round(
        self,
        drone_id: int,
        data_batch: Tuple[torch.Tensor, torch.Tensor],
        lcut: int,
        chain: List[int],
        drone_compute_times: Dict[int, float],
        comm_times: Dict[Tuple[int, int], float],
        comm_energies: Dict[Tuple[int, int], float],
        drone_compute_energies: Dict[int, float],
    ) -> OffloadResult:
        """
        Execute one SplitFed round for a drone.
        Chain: [drone_a_id, drone_b_id, ..., -1 (BS)]
        Each intermediate drone trains from its lcut to next lcut.
        """
        images, labels = data_batch
        images, labels = images.to(self.device), labels.to(self.device)

        result = OffloadResult(drone_id=drone_id, success=True, chain=chain, lcut=lcut)

        try:
            # --- Client forward pass ---
            client_model = self.split_model.get_client_model(lcut)
            client_model.load_state_dict(
                {k: v for k, v in self.global_model_state.items()
                 if k.startswith(tuple(f'features.{i}' for i in range(lcut)))},
                strict=False
            )
            smashed_data = client_model(images)
            smashed_data.retain_grad()

            # Client compute cost
            result.compute_latency += drone_compute_times.get(drone_id, 0.01)
            result.total_energy += drone_compute_energies.get(drone_id, 0.1)

            # --- Forward through chain ---
            current_data = smashed_data
            current_lcut = lcut
            chain_activations = [(drone_id, smashed_data, lcut)]

            for hop_idx in range(1, len(chain)):
                hop_from = chain[hop_idx - 1]
                hop_to = chain[hop_idx]

                # Communication cost
                comm_key = (hop_from, hop_to)
                result.comm_latency += comm_times.get(comm_key, 0.05)
                result.total_energy += comm_energies.get(comm_key, 0.05)

                if hop_to == -1:
                    # Reached base station — server forward
                    server_model = self.split_model.get_server_model(current_lcut)
                    output = server_model(current_data)

                    # Server compute (fast)
                    server_time = self.split_model.compute_server_flops(current_lcut) / (1e9 * cfg.BS_COMPUTE_FACTOR)
                    result.compute_latency += server_time
                else:
                    # Intermediate drone processes some layers
                    # This drone trains from current_lcut to a new lcut (heuristic: +3 layers)
                    next_lcut = min(current_lcut + 3, cfg.MAX_CUT_LAYER)
                    if next_lcut > current_lcut:
                        intermediate_model = nn.Sequential(
                            *self.split_model.features[current_lcut:next_lcut]
                        ).to(self.device)
                        current_data = intermediate_model(current_data)
                        current_data.retain_grad()
                        chain_activations.append((hop_to, current_data, next_lcut))

                        result.compute_latency += drone_compute_times.get(hop_to, 0.01)
                        result.total_energy += drone_compute_energies.get(hop_to, 0.05)
                        current_lcut = next_lcut

            # --- Compute loss ---
            if 'output' not in dir():
                # If we never reached BS, something went wrong
                result.success = False
                return result

            loss = F.cross_entropy(output, labels)
            result.loss = loss.item()

            # Accuracy
            preds = output.argmax(dim=1)
            result.accuracy = (preds == labels).float().mean().item()

            # --- Backward pass ---
            self.server_optimizer.zero_grad()
            loss.backward()
            self.server_optimizer.step()

            # --- Gradient reverse chain ---
            # Communication cost for gradients (same chain, reversed)
            for hop_idx in range(len(chain) - 1, 0, -1):
                hop_from = chain[hop_idx]
                hop_to = chain[hop_idx - 1]
                comm_key = (hop_from, hop_to)
                result.comm_latency += comm_times.get(comm_key, 0.05) * 0.5  # gradients smaller
                result.total_energy += comm_energies.get(comm_key, 0.05) * 0.5

            # --- Knowledge Distillation to student ---
            if drone_id in self.student_models:
                student = self.student_models[drone_id]
                student_opt = self.student_optimizers[drone_id]
                student.train()
                student_opt.zero_grad()

                student_logits = student(images)
                teacher_logits = output.detach()
                distill_loss = kd_loss(student_logits, teacher_logits, labels)
                distill_loss.backward()
                student_opt.step()

            result.total_latency = result.compute_latency + result.comm_latency

        except Exception as e:
            result.success = False
            result.loss = float('inf')

        return result

    def execute_student_fallback(
        self,
        drone_id: int,
        data_batch: Tuple[torch.Tensor, torch.Tensor],
        drone_compute_time: float,
        drone_compute_energy: float,
    ) -> OffloadResult:
        """Fallback: train purely on student model (no communication)."""
        result = OffloadResult(
            drone_id=drone_id, success=True, chain=[drone_id],
            used_student=True, lcut=0
        )

        images, labels = data_batch
        images, labels = images.to(self.device), labels.to(self.device)

        if drone_id not in self.student_models:
            self.init_student(drone_id, 256)

        student = self.student_models[drone_id]
        student_opt = self.student_optimizers[drone_id]

        student.train()
        student_opt.zero_grad()
        output = student(images)
        loss = F.cross_entropy(output, labels)
        loss.backward()
        student_opt.step()

        result.loss = loss.item()
        result.accuracy = (output.argmax(dim=1) == labels).float().mean().item()
        result.compute_latency = drone_compute_time * 0.3  # student is much smaller
        result.total_energy = drone_compute_energy * 0.3
        result.total_latency = result.compute_latency
        # No communication cost!
        result.comm_latency = 0.0

        return result

    def aggregate_weights(self, participating_drones: List[int]):
        """Federated averaging of model weights from participating drones."""
        # In SplitFed, the server model is shared, so we just keep it updated
        # The client models sync from the global state each round
        self.global_model_state = self.split_model.full_model.state_dict()

    def get_model_accuracy(self, test_loader: DataLoader) -> float:
        """Evaluate global model on test set."""
        self.split_model.full_model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                output = self.split_model.full_model(images)
                preds = output.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        self.split_model.full_model.train()
        return correct / max(total, 1)
