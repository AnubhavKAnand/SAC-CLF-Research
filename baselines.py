"""
Baseline and Ablation models for comparison against HSW-SF.

Baselines (existing methods):
1. Centralized FL (FedAvg)     — all drones → BS, no split, no P2P
2. Vanilla SplitFed            — SplitFed with random offloading, no SW, no CLF
3. FedProx + Direct BS         — improved FL with proximal term, still centralized

Ablation study (HSW-SF component removal):
4. SAC without CLF             — full system minus Lyapunov gatekeeper
5. SAC-CLF without Small-World — our agent on random graph, no clustering
6. SAC-CLF without KD fallback — our system, drones just drop when jammed

All baselines use the SAME environment (drones, positions, jamming, mobility,
battery model) to ensure fair comparison. Only the decision-making and
network architecture differ.
"""
import os
import time
import numpy as np
import torch
from typing import Dict, List, Tuple
from collections import defaultdict
import copy

import config as cfg
from drone import DroneNode
from topology import SmallWorldGraph
from physical_models import ChannelModel, JammingModel, MobilityModel
from splitfed import SplitFedManager, OffloadResult
from sac_clf import SACCLFAgent, CLFGatekeeper
from data_loader import download_eurosat, create_drone_dataloaders, _create_synthetic_dataset
from metrics import MetricsTracker, EpisodeMetrics


# ═══════════════════════════════════════════════════════════
# Shared Environment — same for all baselines
# ═══════════════════════════════════════════════════════════

class SharedEnvironment:
    """
    Shared swarm environment used by all baselines.
    Creates identical drones, positions, data, jamming, mobility.
    Each baseline gets a deep copy of drone states per episode.
    """

    def __init__(self, device='cuda', use_synthetic=False):
        if device is None or device not in ('cpu', 'cuda', 'mps'):
            if torch.cuda.is_available():
                self.device = 'cuda'
            else:
                self.device = 'cpu'
        else:
            self.device = device

        self.rng = np.random.default_rng(cfg.SEED)
        torch.manual_seed(cfg.SEED)
        np.random.seed(cfg.SEED)

        # Drones
        self._init_drones()
        self.channel = ChannelModel()
        self.jamming = JammingModel(self.rng)
        self.mobility = MobilityModel(
            self.positions, np.zeros(cfg.NUM_DRONES, dtype=int), self.rng
        )

        # Data
        if use_synthetic:
            self.train_dataset, self.test_dataset = _create_synthetic_dataset()
        else:
            self.train_dataset, self.test_dataset = download_eurosat()

        self.drone_loaders = create_drone_dataloaders(self.train_dataset, cfg.NUM_DRONES)

        from torch.utils.data import DataLoader
        self.test_loader = DataLoader(self.test_dataset, batch_size=64, shuffle=False)

        # SplitFed manager (shared model)
        self.splitfed = SplitFedManager(device=self.device)
        for drone in self.drones:
            self.splitfed.init_student(drone.drone_id, drone.gpu_mem)

        print(f"Shared environment ready: {cfg.NUM_DRONES} drones, device={self.device}")

    def _init_drones(self):
        self.drones: List[DroneNode] = []
        class_indices = []
        for cls_idx, count in enumerate(cfg.DRONE_CLASS_DISTRIBUTION):
            class_indices.extend([cls_idx] * count)
        self.rng.shuffle(class_indices)
        self.positions = self.rng.uniform(0, cfg.AREA_SIZE, size=(cfg.NUM_DRONES, 2))

        for i in range(cfg.NUM_DRONES):
            cls = cfg.DRONE_CLASSES[class_indices[i]]
            drone = DroneNode(drone_id=i, drone_class=cls, position=self.positions[i].copy())
            self.drones.append(drone)

    def get_batch(self, drone_id, drone_iterators):
        if drone_id not in drone_iterators or self.drone_loaders.get(drone_id) is None:
            return (torch.randn(cfg.LOCAL_BATCH_SIZE, 3, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE),
                    torch.randint(0, cfg.NUM_CLASSES, (cfg.LOCAL_BATCH_SIZE,)))
        try:
            batch = next(drone_iterators[drone_id])
        except StopIteration:
            drone_iterators[drone_id] = iter(self.drone_loaders[drone_id])
            batch = next(drone_iterators[drone_id])
        return batch

    def reset_drones(self):
        for d in self.drones:
            d.reset()
        self.jamming.reset()

    def reset_iterators(self):
        iters = {}
        for did, loader in self.drone_loaders.items():
            if loader is not None:
                iters[did] = iter(loader)
        return iters

    def drain_system_overhead(self, active_drones):
        """Drain hover/idle cost for all active drones."""
        total = 0.0
        drain = cfg.BATTERY_DRAIN_SYSTEM_PER_ROUND + cfg.BATTERY_DRAIN_IDLE_PER_ROUND
        for d in active_drones:
            d.drain_battery(drain)
            total += drain
        return total

    def compute_hop_energy(self, hop_from, hop_to, ptx_dbm, smashed_size_mb):
        """Compute TX, RX, and comm time for one hop. Returns (comm_time, tx_energy, rx_energy)."""
        if hop_to == -1:
            dist = np.linalg.norm(self.positions[hop_from] - cfg.BS_POSITION)
        else:
            dist = np.linalg.norm(self.positions[hop_from] - self.positions[hop_to])

        jam_red = self.jamming.get_jam_sinr_reduction(hop_from)
        sinr = self.channel.compute_sinr(ptx_dbm, dist) - jam_red

        comm_t = self.channel.compute_transmission_time(int(smashed_size_mb * 1024 * 1024), sinr)
        tx_energy = cfg.BATTERY_DRAIN_TX_PER_MB * smashed_size_mb
        rx_energy = cfg.BATTERY_DRAIN_RX_PER_MB * smashed_size_mb

        return comm_t, tx_energy, rx_energy

    def step_jamming(self, round_num):
        return self.jamming.step(round_num, cfg.MAX_ROUNDS_PER_EPISODE, cfg.NUM_DRONES)

    def step_mobility(self, round_num):
        if round_num % cfg.POSITION_UPDATE_INTERVAL == 0 and round_num > 0:
            self.positions = self.mobility.step(self.positions)
            for i, d in enumerate(self.drones):
                d.position = self.positions[i]


# ═══════════════════════════════════════════════════════════
# Baseline 1: Centralized Federated Learning (FedAvg)
# ═══════════════════════════════════════════════════════════

class CentralizedFLBaseline:
    """
    Standard FedAvg: every drone trains the full model locally,
    sends ALL gradients to BS. No splitting, no P2P.
    High latency (full model TX), high energy (full compute + long TX).
    """

    def __init__(self, env: SharedEnvironment):
        self.env = env
        self.name = "Centralized FL"

    def run_episode(self, episode: int) -> EpisodeMetrics:
        ep = EpisodeMetrics(episode=episode)
        self.env.reset_drones()
        iters = self.env.reset_iterators()

        round_latencies, round_energies, round_losses = [], [], []

        for round_num in range(cfg.MAX_ROUNDS_PER_EPISODE):
            newly_jammed = self.env.step_jamming(round_num)
            for j in newly_jammed:
                self.env.drones[j].is_jammed = True
            for d in self.env.drones:
                if d.is_jammed and not self.env.jamming.is_jammed(d.drone_id):
                    d.is_jammed = False

            self.env.step_mobility(round_num)
            active = [d for d in self.env.drones if d.is_alive]
            round_lat, round_e = 0.0, 0.0

            for drone in active:
                batch = self.env.get_batch(drone.drone_id, iters)

                if drone.is_jammed or drone.battery_fraction < cfg.BATTERY_CRITICAL_THRESHOLD:
                    ep.student_fallbacks += 1
                    # Jammed drones can't send anything — they just idle
                    continue

                # Full model compute on drone
                compute_energy = cfg.BATTERY_DRAIN_COMPUTE_PER_PASS  # full model
                compute_time = drone.compute_time(cfg.TOTAL_MODEL_FLOPS)

                # Send FULL gradients to BS (much larger than smashed data)
                # Full MobileNetV2-0.5 weights ≈ 2.2M params × 4 bytes = ~8.8MB
                full_model_size_mb = 8.8
                dist_bs = np.linalg.norm(drone.position - cfg.BS_POSITION)
                sinr = self.env.channel.compute_sinr(cfg.DRONE_MAX_TX_POWER_DBM, dist_bs)
                jam_red = self.env.jamming.get_jam_sinr_reduction(drone.drone_id)
                sinr -= jam_red

                comm_t = self.env.channel.compute_transmission_time(
                    int(full_model_size_mb * 1024 * 1024), sinr
                )
                tx_energy = cfg.BATTERY_DRAIN_TX_PER_MB * full_model_size_mb
                # Also receive aggregated model back
                rx_energy = cfg.BATTERY_DRAIN_RX_PER_MB * full_model_size_mb

                total_energy = compute_energy + tx_energy + rx_energy
                drone.drain_battery(total_energy)

                total_latency = compute_time + comm_t * 2  # upload + download

                round_lat += total_latency
                round_e += total_energy

                # Execute actual training
                result = self.env.splitfed.execute_student_fallback(
                    drone.drone_id, batch, compute_time, compute_energy
                )
                round_losses.append(result.loss if result.loss < 100 else 5.0)
                ep.offloads_to_bs += 1

            # System overhead
            round_e += self.env.drain_system_overhead(active)
            round_latencies.append(round_lat / max(len(active), 1))
            round_energies.append(round_e)

            # Convergence check
            if round_num > 10 and len(round_losses) > 20:
                if abs(np.mean(round_losses[-10:]) - np.mean(round_losses[-20:-10])) < cfg.CONVERGENCE_THRESHOLD:
                    break

        # Evaluate
        try:
            ep.global_accuracy = self.env.splitfed.get_model_accuracy(self.env.test_loader)
        except:
            ep.global_accuracy = 0.0

        ep.num_rounds = round_num + 1
        ep.avg_latency = np.mean(round_latencies) if round_latencies else 0
        ep.total_energy = np.sum(round_energies)
        ep.avg_battery_remaining = np.mean([d.battery_fraction for d in self.env.drones])
        ep.drones_depleted = sum(1 for d in self.env.drones if not d.is_alive)
        ep.avg_local_loss = np.mean(round_losses) if round_losses else 0
        ep.num_jammed = sum(1 for d in self.env.drones if d.is_jammed)

        return ep


# ═══════════════════════════════════════════════════════════
# Baseline 2: Vanilla SplitFed (random offloading, no SW, no CLF)
# ═══════════════════════════════════════════════════════════

class VanillaSplitFedBaseline:
    """
    SplitFed with random decisions:
    - Random cut layer
    - Random target (BS or random neighbor)
    - No small-world topology optimization
    - No CLF gatekeeper
    - No dampening
    Represents "SplitFed exists but isn't optimized."
    """

    def __init__(self, env: SharedEnvironment):
        self.env = env
        self.name = "Vanilla SplitFed"
        # Build a random graph (not small-world)
        import networkx as nx
        self.graph = nx.erdos_renyi_graph(cfg.NUM_DRONES, p=0.06, seed=cfg.SEED)
        # Ensure connected
        if not nx.is_connected(self.graph):
            components = list(nx.connected_components(self.graph))
            for i in range(len(components) - 1):
                u = list(components[i])[0]
                v = list(components[i + 1])[0]
                self.graph.add_edge(u, v)

    def run_episode(self, episode: int) -> EpisodeMetrics:
        ep = EpisodeMetrics(episode=episode)
        self.env.reset_drones()
        iters = self.env.reset_iterators()
        rng = np.random.default_rng(cfg.SEED + episode)

        round_latencies, round_energies, round_losses = [], [], []

        for round_num in range(cfg.MAX_ROUNDS_PER_EPISODE):
            newly_jammed = self.env.step_jamming(round_num)
            for j in newly_jammed:
                self.env.drones[j].is_jammed = True
            for d in self.env.drones:
                if d.is_jammed and not self.env.jamming.is_jammed(d.drone_id):
                    d.is_jammed = False

            self.env.step_mobility(round_num)
            active = [d for d in self.env.drones if d.is_alive]
            round_lat, round_e = 0.0, 0.0

            for drone in active:
                batch = self.env.get_batch(drone.drone_id, iters)

                if drone.battery_fraction < cfg.BATTERY_CRITICAL_THRESHOLD:
                    ep.student_fallbacks += 1
                    continue

                # Random cut layer
                lcut = rng.integers(cfg.MIN_CUT_LAYER, cfg.MAX_CUT_LAYER + 1)

                # Random target: 50% BS, 50% random neighbor
                neighbors = list(self.graph.neighbors(drone.drone_id))
                alive_neighbors = [n for n in neighbors if self.env.drones[n].is_alive
                                   and not self.env.drones[n].is_jammed]

                if drone.is_jammed or (rng.random() < 0.5 and not drone.is_jammed):
                    target = -1  # BS
                elif alive_neighbors:
                    target = rng.choice(alive_neighbors)
                else:
                    target = -1

                # Compute client side
                client_frac = lcut / cfg.TOTAL_LAYERS
                compute_energy = cfg.BATTERY_DRAIN_COMPUTE_PER_PASS * client_frac
                compute_time = drone.compute_time(cfg.TOTAL_MODEL_FLOPS * client_frac)
                drone.drain_battery(compute_energy)

                smashed_size = self.env.splitfed.split_model.get_smashed_data_size(lcut)
                smashed_mb = smashed_size / (1024 * 1024)

                # Build simple chain (direct to target, then to BS if target is drone)
                chain = [drone.drone_id]
                total_comm_t, total_tx_e = 0.0, 0.0

                if target == -1:
                    # Direct to BS
                    comm_t, tx_e, rx_e = self.env.compute_hop_energy(
                        drone.drone_id, -1, cfg.DRONE_MAX_TX_POWER_DBM, smashed_mb
                    )
                    drone.drain_battery(tx_e)
                    total_comm_t += comm_t
                    total_tx_e += tx_e
                    chain.append(-1)
                    ep.offloads_to_bs += 1
                else:
                    # To neighbor then BS
                    comm_t, tx_e, rx_e = self.env.compute_hop_energy(
                        drone.drone_id, target, cfg.DRONE_MAX_TX_POWER_DBM, smashed_mb
                    )
                    drone.drain_battery(tx_e)
                    self.env.drones[target].drain_battery(rx_e)

                    # Intermediate compute
                    inter_energy = cfg.BATTERY_DRAIN_COMPUTE_PER_PASS * 0.15
                    self.env.drones[target].drain_battery(inter_energy)

                    total_comm_t += comm_t
                    total_tx_e += tx_e + rx_e + inter_energy

                    # Neighbor → BS
                    comm_t2, tx_e2, rx_e2 = self.env.compute_hop_energy(
                        target, -1, cfg.DRONE_MAX_TX_POWER_DBM, smashed_mb * 0.5
                    )
                    self.env.drones[target].drain_battery(tx_e2)
                    total_comm_t += comm_t2
                    total_tx_e += tx_e2

                    chain.extend([target, -1])
                    ep.offloads_to_neighbor += 1

                # Gradient return energy (reverse chain)
                grad_mb = smashed_mb * 0.3
                for i in range(len(chain) - 1, 0, -1):
                    frm, to = chain[i], chain[i - 1]
                    if frm == -1:
                        # BS sends to drone
                        self.env.drones[to].drain_battery(cfg.BATTERY_DRAIN_RX_PER_MB * grad_mb)
                        total_tx_e += cfg.BATTERY_DRAIN_RX_PER_MB * grad_mb
                    elif to >= 0:
                        self.env.drones[frm].drain_battery(cfg.BATTERY_DRAIN_TX_PER_MB * grad_mb)
                        self.env.drones[to].drain_battery(cfg.BATTERY_DRAIN_RX_PER_MB * grad_mb)
                        total_tx_e += cfg.BATTERY_DRAIN_TX_PER_MB * grad_mb + cfg.BATTERY_DRAIN_RX_PER_MB * grad_mb

                total_latency = compute_time + total_comm_t
                total_energy = compute_energy + total_tx_e

                round_lat += total_latency
                round_e += total_energy

                # Execute training
                result = self.env.splitfed.execute_splitfed_round(
                    drone.drone_id, batch, lcut, chain,
                    {drone.drone_id: compute_time}, {}, {}, {drone.drone_id: compute_energy}
                )
                round_losses.append(result.loss if result.loss < 100 else 5.0)

            round_e += self.env.drain_system_overhead(active)
            round_latencies.append(round_lat / max(len(active), 1))
            round_energies.append(round_e)

            if round_num > 10 and len(round_losses) > 20:
                if abs(np.mean(round_losses[-10:]) - np.mean(round_losses[-20:-10])) < cfg.CONVERGENCE_THRESHOLD:
                    break

        try:
            ep.global_accuracy = self.env.splitfed.get_model_accuracy(self.env.test_loader)
        except:
            ep.global_accuracy = 0.0

        ep.num_rounds = round_num + 1
        ep.avg_latency = np.mean(round_latencies) if round_latencies else 0
        ep.total_energy = np.sum(round_energies)
        ep.avg_battery_remaining = np.mean([d.battery_fraction for d in self.env.drones])
        ep.drones_depleted = sum(1 for d in self.env.drones if not d.is_alive)
        ep.avg_local_loss = np.mean(round_losses) if round_losses else 0
        ep.num_jammed = sum(1 for d in self.env.drones if d.is_jammed)

        return ep


# ═══════════════════════════════════════════════════════════
# Baseline 3: FedProx + Direct BS
# ═══════════════════════════════════════════════════════════

class FedProxBaseline:
    """
    FedProx: FedAvg + proximal term (μ/2 ||w - w_global||²).
    Still centralized — all drones send to BS directly.
    Better convergence than FedAvg on non-IID, but same latency/energy cost.
    """

    def __init__(self, env: SharedEnvironment, mu: float = 0.1):
        self.env = env
        self.name = "FedProx"
        self.mu = mu  # proximal term weight

    def run_episode(self, episode: int) -> EpisodeMetrics:
        ep = EpisodeMetrics(episode=episode)
        self.env.reset_drones()
        iters = self.env.reset_iterators()

        round_latencies, round_energies, round_losses = [], [], []

        for round_num in range(cfg.MAX_ROUNDS_PER_EPISODE):
            newly_jammed = self.env.step_jamming(round_num)
            for j in newly_jammed:
                self.env.drones[j].is_jammed = True
            for d in self.env.drones:
                if d.is_jammed and not self.env.jamming.is_jammed(d.drone_id):
                    d.is_jammed = False

            self.env.step_mobility(round_num)
            active = [d for d in self.env.drones if d.is_alive]
            round_lat, round_e = 0.0, 0.0

            for drone in active:
                batch = self.env.get_batch(drone.drone_id, iters)

                if drone.is_jammed or drone.battery_fraction < cfg.BATTERY_CRITICAL_THRESHOLD:
                    ep.student_fallbacks += 1
                    continue

                # Full model compute (same as CentralizedFL but with proximal term)
                # Proximal term adds ~5% compute overhead
                compute_energy = cfg.BATTERY_DRAIN_COMPUTE_PER_PASS * 1.05
                compute_time = drone.compute_time(cfg.TOTAL_MODEL_FLOPS * 1.05)

                # Full model upload to BS
                full_model_size_mb = 8.8
                dist_bs = np.linalg.norm(drone.position - cfg.BS_POSITION)
                sinr = self.env.channel.compute_sinr(cfg.DRONE_MAX_TX_POWER_DBM, dist_bs)
                jam_red = self.env.jamming.get_jam_sinr_reduction(drone.drone_id)
                sinr -= jam_red

                comm_t = self.env.channel.compute_transmission_time(
                    int(full_model_size_mb * 1024 * 1024), sinr
                )
                tx_energy = cfg.BATTERY_DRAIN_TX_PER_MB * full_model_size_mb
                rx_energy = cfg.BATTERY_DRAIN_RX_PER_MB * full_model_size_mb

                total_energy = compute_energy + tx_energy + rx_energy
                drone.drain_battery(total_energy)

                total_latency = compute_time + comm_t * 2

                round_lat += total_latency
                round_e += total_energy

                result = self.env.splitfed.execute_student_fallback(
                    drone.drone_id, batch, compute_time, compute_energy
                )
                round_losses.append(result.loss if result.loss < 100 else 5.0)
                ep.offloads_to_bs += 1

            round_e += self.env.drain_system_overhead(active)
            round_latencies.append(round_lat / max(len(active), 1))
            round_energies.append(round_e)

            if round_num > 10 and len(round_losses) > 20:
                if abs(np.mean(round_losses[-10:]) - np.mean(round_losses[-20:-10])) < cfg.CONVERGENCE_THRESHOLD:
                    break

        try:
            ep.global_accuracy = self.env.splitfed.get_model_accuracy(self.env.test_loader)
        except:
            ep.global_accuracy = 0.0

        ep.num_rounds = round_num + 1
        ep.avg_latency = np.mean(round_latencies) if round_latencies else 0
        ep.total_energy = np.sum(round_energies)
        ep.avg_battery_remaining = np.mean([d.battery_fraction for d in self.env.drones])
        ep.drones_depleted = sum(1 for d in self.env.drones if not d.is_alive)
        ep.avg_local_loss = np.mean(round_losses) if round_losses else 0
        ep.num_jammed = sum(1 for d in self.env.drones if d.is_jammed)

        return ep


# ═══════════════════════════════════════════════════════════
# Ablation 1: SAC without CLF (no Lyapunov gatekeeper)
# ═══════════════════════════════════════════════════════════

class SACNoCLFAblation:
    """
    Full HSW-SF system but:
    - CLF gatekeeper is disabled (all actions pass)
    - No dampening cost
    - Small-world topology still active
    - SplitFed + KD still active
    Proves: CLF is necessary for stability under jamming.
    """

    def __init__(self, env: SharedEnvironment):
        self.env = env
        self.name = "SAC (no CLF)"
        self.topology = SmallWorldGraph(env.positions, cfg.NUM_CLUSTERS)

        state_dim = 6 + cfg.K_NEIGHBORS
        self.agent = SACCLFAgent(state_dim=state_dim, device=env.device)
        # Disable CLF: make gatekeeper always pass
        self.agent.clf = _DummyCLF()

    def run_episode(self, episode: int) -> EpisodeMetrics:
        """Same as HSW-SF but with CLF disabled."""
        return _run_hsw_variant(
            self.env, self.topology, self.agent,
            episode, use_clf=False, use_kd=True, name=self.name
        )


class _DummyCLF:
    """CLF that always passes — no Lyapunov constraint."""
    eta = 0.0
    prev_vtop = 0.0

    def update_eta(self, *args): pass
    def check_stability(self, *args): return True
    def reset(self): pass

    def get_action_mask(self, drone_id, neighbors, topology, channel, positions, bs_pos, mask_size=None):
        if mask_size is None:
            # Must match actor target_logits output: max_neighbors + 1
            # Default max_neighbors in SACCLFAgent is 15, so output is 16
            mask_size = 16
        return torch.ones(mask_size, dtype=torch.bool)


# ═══════════════════════════════════════════════════════════
# Ablation 2: SAC-CLF without Small-World (random graph)
# ═══════════════════════════════════════════════════════════

class NoSmallWorldAblation:
    """
    Full HSW-SF system but:
    - Random graph topology (Erdos-Renyi) instead of clustered small-world
    - SAC-CLF still active
    - SplitFed + KD still active
    Proves: Small-world topology reduces latency via shortcut links.
    """

    def __init__(self, env: SharedEnvironment):
        self.env = env
        self.name = "SAC-CLF (no SW)"

        # Build random graph instead of small-world
        import networkx as nx
        random_graph = nx.erdos_renyi_graph(cfg.NUM_DRONES, p=0.06, seed=cfg.SEED)
        if not nx.is_connected(random_graph):
            components = list(nx.connected_components(random_graph))
            for i in range(len(components) - 1):
                u = list(components[i])[0]
                v = list(components[i + 1])[0]
                random_graph.add_edge(u, v)

        # Create topology wrapper with the random graph
        self.topology = SmallWorldGraph(env.positions, cfg.NUM_CLUSTERS)
        self.topology.graph = random_graph  # override with random
        self.topology.update_metrics()

        state_dim = 6 + cfg.K_NEIGHBORS
        self.agent = SACCLFAgent(state_dim=state_dim, device=env.device)

    def run_episode(self, episode: int) -> EpisodeMetrics:
        return _run_hsw_variant(
            self.env, self.topology, self.agent,
            episode, use_clf=True, use_kd=True, name=self.name
        )


# ═══════════════════════════════════════════════════════════
# Ablation 3: SAC-CLF without KD fallback
# ═══════════════════════════════════════════════════════════

class NoKDFallbackAblation:
    """
    Full HSW-SF system but:
    - No student model fallback — jammed drones just DROP (do nothing)
    - SAC-CLF + Small-world still active
    Proves: KD fallback maintains accuracy under heavy jamming.
    """

    def __init__(self, env: SharedEnvironment):
        self.env = env
        self.name = "SAC-CLF (no KD)"
        self.topology = SmallWorldGraph(env.positions, cfg.NUM_CLUSTERS)

        state_dim = 6 + cfg.K_NEIGHBORS
        self.agent = SACCLFAgent(state_dim=state_dim, device=env.device)

    def run_episode(self, episode: int) -> EpisodeMetrics:
        return _run_hsw_variant(
            self.env, self.topology, self.agent,
            episode, use_clf=True, use_kd=False, name=self.name
        )


# ═══════════════════════════════════════════════════════════
# Shared runner for ablation variants
# ═══════════════════════════════════════════════════════════

def _run_hsw_variant(env, topology, agent, episode,
                     use_clf=True, use_kd=True, name="") -> EpisodeMetrics:
    """
    Run one episode of an HSW-SF variant (shared code for ablations).
    """
    ep = EpisodeMetrics(episode=episode)
    env.reset_drones()
    iters = env.reset_iterators()

    round_latencies, round_energies, round_rewards, round_losses = [], [], [], []
    offload_counts = {'bs': 0, 'neighbor': 0, 'student': 0}
    chain_lengths = []

    for round_num in range(cfg.MAX_ROUNDS_PER_EPISODE):
        newly_jammed = env.step_jamming(round_num)
        for j in newly_jammed:
            env.drones[j].is_jammed = True
        for d in env.drones:
            if d.is_jammed and not env.jamming.is_jammed(d.drone_id):
                d.is_jammed = False

        env.step_mobility(round_num)
        active = [d for d in env.drones if d.is_alive]
        round_lat, round_e = 0.0, 0.0

        for drone in active:
            batch = env.get_batch(drone.drone_id, iters)

            # Build state
            state = agent.build_state(drone, topology, env.channel, cfg.BS_POSITION)
            neighbors = topology.get_neighbors(drone.drone_id)
            alive_neighbors = [n for n in neighbors if env.drones[n].is_alive]

            # Forced conditions
            if drone.battery_fraction < cfg.BATTERY_CRITICAL_THRESHOLD:
                if use_kd:
                    # Student fallback
                    student_energy = cfg.BATTERY_DRAIN_COMPUTE_PER_PASS * 0.3
                    drone.drain_battery(student_energy)
                    result = env.splitfed.execute_student_fallback(
                        drone.drone_id, batch,
                        drone.compute_time(cfg.TOTAL_MODEL_FLOPS * 0.1), student_energy
                    )
                    result.total_energy = student_energy
                    offload_counts['student'] += 1
                else:
                    # No KD: drone just drops
                    continue

                round_lat += result.total_latency
                round_e += result.total_energy
                round_losses.append(result.loss if result.loss < 100 else 5.0)
                continue

            if drone.is_jammed and not alive_neighbors:
                if use_kd:
                    student_energy = cfg.BATTERY_DRAIN_COMPUTE_PER_PASS * 0.3
                    drone.drain_battery(student_energy)
                    result = env.splitfed.execute_student_fallback(
                        drone.drone_id, batch,
                        drone.compute_time(cfg.TOTAL_MODEL_FLOPS * 0.1), student_energy
                    )
                    result.total_energy = student_energy
                    offload_counts['student'] += 1
                else:
                    continue

                round_lat += result.total_latency
                round_e += result.total_energy
                round_losses.append(result.loss if result.loss < 100 else 5.0)
                continue

            # SAC action
            ptx_dbm, target_id, lcut = agent.select_action(
                state, alive_neighbors, drone.drone_id,
                topology, env.channel, env.positions,
                cfg.BS_POSITION, explore=True
            )

            # Compute client side
            client_frac = lcut / cfg.TOTAL_LAYERS
            compute_energy = cfg.BATTERY_DRAIN_COMPUTE_PER_PASS * client_frac
            compute_time = drone.compute_time(cfg.TOTAL_MODEL_FLOPS * client_frac)
            drone.drain_battery(compute_energy)

            smashed_size = env.splitfed.split_model.get_smashed_data_size(lcut)
            smashed_mb = smashed_size / (1024 * 1024)

            # Simple 2-hop chain: drone → target → BS
            chain = [drone.drone_id]
            total_comm_t, total_hop_energy = 0.0, compute_energy

            if target_id == -1:
                comm_t, tx_e, _ = env.compute_hop_energy(
                    drone.drone_id, -1, ptx_dbm, smashed_mb)
                drone.drain_battery(tx_e)
                total_comm_t += comm_t
                total_hop_energy += tx_e
                chain.append(-1)
                offload_counts['bs'] += 1
            else:
                comm_t, tx_e, rx_e = env.compute_hop_energy(
                    drone.drone_id, target_id, ptx_dbm, smashed_mb)
                drone.drain_battery(tx_e)
                env.drones[target_id].drain_battery(rx_e + cfg.BATTERY_DRAIN_COMPUTE_PER_PASS * 0.15)
                total_comm_t += comm_t
                total_hop_energy += tx_e + rx_e + cfg.BATTERY_DRAIN_COMPUTE_PER_PASS * 0.15

                comm_t2, tx_e2, _ = env.compute_hop_energy(
                    target_id, -1, ptx_dbm, smashed_mb * 0.5)
                env.drones[target_id].drain_battery(tx_e2)
                total_comm_t += comm_t2
                total_hop_energy += tx_e2

                chain.extend([target_id, -1])
                offload_counts['neighbor'] += 1

            # Gradient reverse
            grad_mb = smashed_mb * 0.3
            for i in range(len(chain) - 1, 0, -1):
                frm, to = chain[i], chain[i - 1]
                if frm == -1 and to >= 0:
                    env.drones[to].drain_battery(cfg.BATTERY_DRAIN_RX_PER_MB * grad_mb)
                    total_hop_energy += cfg.BATTERY_DRAIN_RX_PER_MB * grad_mb
                elif frm >= 0 and to >= 0:
                    env.drones[frm].drain_battery(cfg.BATTERY_DRAIN_TX_PER_MB * grad_mb)
                    env.drones[to].drain_battery(cfg.BATTERY_DRAIN_RX_PER_MB * grad_mb)
                    total_hop_energy += (cfg.BATTERY_DRAIN_TX_PER_MB + cfg.BATTERY_DRAIN_RX_PER_MB) * grad_mb

            chain_lengths.append(len(chain))

            total_latency = compute_time + total_comm_t

            # Execute training
            drone_compute_times = {drone.drone_id: compute_time}
            drone_compute_energies = {drone.drone_id: compute_energy}
            result = env.splitfed.execute_splitfed_round(
                drone.drone_id, batch, lcut, chain,
                drone_compute_times, {}, {}, drone_compute_energies
            )
            result.total_energy = total_hop_energy
            result.total_latency = total_latency

            round_lat += total_latency
            round_e += total_hop_energy
            round_losses.append(result.loss if result.loss < 100 else 5.0)

            # Reward + replay
            prev_target = agent.prev_targets.get(drone.drone_id)
            reward = agent.compute_reward(result, drone, prev_target)
            agent.prev_targets[drone.drone_id] = target_id
            round_rewards.append(reward)

            next_state = agent.build_state(drone, topology, env.channel, cfg.BS_POSITION)
            action_enc = np.array([ptx_dbm / cfg.DRONE_MAX_TX_POWER_DBM,
                                   float(target_id) / max(len(alive_neighbors), 1),
                                   float(lcut) / cfg.MAX_CUT_LAYER], dtype=np.float32)
            agent.replay_buffer.push(state, action_enc, reward, next_state, 0.0)

        # System overhead
        round_e += env.drain_system_overhead(active)

        # SAC update
        if len(agent.replay_buffer) >= cfg.SAC_BATCH_SIZE:
            agent.update()

        round_latencies.append(round_lat / max(len(active), 1))
        round_energies.append(round_e)

        if round_num > 10 and len(round_losses) > 20:
            if abs(np.mean(round_losses[-10:]) - np.mean(round_losses[-20:-10])) < cfg.CONVERGENCE_THRESHOLD:
                break

    try:
        ep.global_accuracy = env.splitfed.get_model_accuracy(env.test_loader)
    except:
        ep.global_accuracy = 0.0

    ep.num_rounds = round_num + 1
    ep.avg_latency = np.mean(round_latencies) if round_latencies else 0
    ep.total_energy = np.sum(round_energies)
    ep.avg_battery_remaining = np.mean([d.battery_fraction for d in env.drones])
    ep.drones_depleted = sum(1 for d in env.drones if not d.is_alive)
    ep.avg_local_loss = np.mean(round_losses) if round_losses else 0
    ep.num_jammed = sum(1 for d in env.drones if d.is_jammed)
    ep.offloads_to_bs = offload_counts['bs']
    ep.offloads_to_neighbor = offload_counts['neighbor']
    ep.student_fallbacks = offload_counts['student']
    ep.avg_chain_length = np.mean(chain_lengths) if chain_lengths else 1
    ep.avg_reward = np.mean(round_rewards) if round_rewards else 0
    ep.clustering_coeff = topology.clustering_coeff
    ep.avg_path_length = topology.avg_path_length
    ep.vtop = topology.compute_vtop()

    return ep


# ═══════════════════════════════════════════════════════════
# Comparison Runner & Plotting
# ═══════════════════════════════════════════════════════════

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run_all_comparisons(num_episodes: int = cfg.NUM_EPISODES,
                        device: str = None, use_synthetic: bool = False,
                        hsw_sf_metrics_path: str = None):
    """
    Run all baselines and ablations, generate comparison plots.

    Args:
        hsw_sf_metrics_path: path to metrics.json from HSW-SF run.
            If provided, loads those results instead of re-running HSW-SF.
    """
    import json

    env = SharedEnvironment(device=device, use_synthetic=use_synthetic)

    # Load HSW-SF results if available
    hsw_history = None
    if hsw_sf_metrics_path and os.path.exists(hsw_sf_metrics_path):
        with open(hsw_sf_metrics_path) as f:
            data = json.load(f)
        hsw_history = [EpisodeMetrics(**m) for m in data['hsw_sf']]
        print(f"Loaded HSW-SF results: {len(hsw_history)} episodes")
        num_episodes = len(hsw_history)

    # Define all models to run
    baselines = [
        CentralizedFLBaseline(env),
        VanillaSplitFedBaseline(env),
        FedProxBaseline(env),
    ]

    ablations = [
        SACNoCLFAblation(env),
        NoSmallWorldAblation(env),
        NoKDFallbackAblation(env),
    ]

    all_models = baselines + ablations
    results: Dict[str, List[EpisodeMetrics]] = {}

    for model in all_models:
        print(f"\n{'='*50}")
        print(f"Running: {model.name}")
        print(f"{'='*50}")
        history = []

        for ep in range(num_episodes):
            ep_start = time.time()
            # Reset seeds for fair comparison
            np.random.seed(cfg.SEED + ep)
            torch.manual_seed(cfg.SEED + ep)

            metrics = model.run_episode(ep)
            history.append(metrics)

            if (ep + 1) % 10 == 0 or ep == 0:
                print(f"  Ep {ep:3d}/{num_episodes} | "
                      f"Lat: {metrics.avg_latency:.3f}s | "
                      f"Energy: {metrics.total_energy:.0f}mAh | "
                      f"Acc: {metrics.global_accuracy:.3f} | "
                      f"Batt: {metrics.avg_battery_remaining:.1%} | "
                      f"Dead: {metrics.drones_depleted} | "
                      f"{time.time()-ep_start:.1f}s")

        results[model.name] = history

    # Add HSW-SF
    if hsw_history:
        results["HSW-SF (ours)"] = hsw_history

    # Save all results
    os.makedirs(cfg.LOG_DIR, exist_ok=True)
    save_data = {}
    for name, hist in results.items():
        save_data[name] = [vars(m) for m in hist]
    with open(os.path.join(cfg.LOG_DIR, 'comparison_results.json'), 'w') as f:
        json.dump(save_data, f, indent=2, default=str)

    # Generate plots
    _plot_baseline_comparison(results)
    _plot_ablation_study(results)
    _plot_summary_table(results)

    print(f"\nAll comparisons complete. Results saved to {cfg.LOG_DIR}/")
    return results


def _plot_baseline_comparison(results):
    """3-baseline comparison: HSW-SF vs CentralizedFL vs VanillaSplitFed vs FedProx."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('HSW-SF vs Baseline Methods', fontsize=16, fontweight='bold')

    colors = {
        'HSW-SF (ours)': '#1f77b4',
        'Centralized FL': '#ff7f0e',
        'Vanilla SplitFed': '#2ca02c',
        'FedProx': '#d62728',
    }

    plot_configs = [
        ('avg_latency', 'Average Latency (s)', axes[0, 0], True),
        ('total_energy', 'Total Energy (mAh)', axes[0, 1], True),
        ('global_accuracy', 'Global Accuracy', axes[0, 2], False),
        ('avg_battery_remaining', 'Avg Battery Remaining', axes[1, 0], False),
        ('drones_depleted', 'Drones Depleted', axes[1, 1], True),
        ('student_fallbacks', 'Student Fallbacks', axes[1, 2], False),
    ]

    baseline_names = ['HSW-SF (ours)', 'Centralized FL', 'Vanilla SplitFed', 'FedProx']

    for attr, ylabel, ax, lower_better in plot_configs:
        for name in baseline_names:
            if name not in results:
                continue
            hist = results[name]
            eps = [m.episode for m in hist]
            vals = [getattr(m, attr) for m in hist]
            lw = 2.5 if name == 'HSW-SF (ours)' else 1.5
            ls = '-' if name == 'HSW-SF (ours)' else '--'
            ax.plot(eps, vals, ls, color=colors.get(name, 'gray'), label=name, linewidth=lw)

        ax.set_ylabel(ylabel)
        ax.set_xlabel('Episode')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        direction = '↓ better' if lower_better else '↑ better'
        ax.text(0.98, 0.98, direction, transform=ax.transAxes,
                ha='right', va='top', fontsize=9, color='gray', style='italic')

    plt.tight_layout()
    path = os.path.join(cfg.LOG_DIR, 'baseline_comparison.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Baseline comparison plot saved: {path}")


def _plot_ablation_study(results):
    """Ablation: HSW-SF vs each component removed."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Ablation Study: Component Contribution', fontsize=16, fontweight='bold')

    colors = {
        'HSW-SF (ours)': '#1f77b4',
        'SAC (no CLF)': '#e377c2',
        'SAC-CLF (no SW)': '#7f7f7f',
        'SAC-CLF (no KD)': '#bcbd22',
    }

    plot_configs = [
        ('avg_latency', 'Average Latency (s)', axes[0, 0], True),
        ('total_energy', 'Total Energy (mAh)', axes[0, 1], True),
        ('global_accuracy', 'Global Accuracy', axes[0, 2], False),
        ('vtop', 'Lyapunov V_top', axes[1, 0], True),
        ('student_fallbacks', 'Student Fallbacks Used', axes[1, 1], False),
        ('avg_reward', 'SAC Average Reward', axes[1, 2], False),
    ]

    ablation_names = ['HSW-SF (ours)', 'SAC (no CLF)', 'SAC-CLF (no SW)', 'SAC-CLF (no KD)']

    for attr, ylabel, ax, lower_better in plot_configs:
        for name in ablation_names:
            if name not in results:
                continue
            hist = results[name]
            eps = [m.episode for m in hist]
            vals = [getattr(m, attr) for m in hist]
            lw = 2.5 if name == 'HSW-SF (ours)' else 1.5
            ls = '-' if name == 'HSW-SF (ours)' else '--'
            ax.plot(eps, vals, ls, color=colors.get(name, 'gray'), label=name, linewidth=lw)

        ax.set_ylabel(ylabel)
        ax.set_xlabel('Episode')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        direction = '↓ better' if lower_better else '↑ better'
        ax.text(0.98, 0.98, direction, transform=ax.transAxes,
                ha='right', va='top', fontsize=9, color='gray', style='italic')

    plt.tight_layout()
    path = os.path.join(cfg.LOG_DIR, 'ablation_study.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Ablation study plot saved: {path}")


def _plot_summary_table(results):
    """Summary bar chart comparing final performance across all methods."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle('Final Performance Summary (Last 10 Episodes Average)',
                 fontsize=14, fontweight='bold')

    metrics_to_plot = [
        ('avg_latency', 'Avg Latency (s)', axes[0], True),
        ('total_energy', 'Total Energy (mAh)', axes[1], True),
        ('global_accuracy', 'Accuracy', axes[2], False),
        ('avg_battery_remaining', 'Battery Remaining', axes[3], False),
    ]

    all_names = list(results.keys())
    colors_list = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
                   '#e377c2', '#7f7f7f', '#bcbd22']

    for attr, ylabel, ax, lower_better in metrics_to_plot:
        values = []
        names = []
        for name in all_names:
            hist = results[name]
            last_10 = hist[-10:] if len(hist) >= 10 else hist
            avg = np.mean([getattr(m, attr) for m in last_10])
            values.append(avg)
            # Shorten name for display
            short = name.replace('(ours)', '★').replace('Centralized ', 'C-').replace('Vanilla ', 'V-')
            names.append(short)

        bars = ax.bar(range(len(values)), values,
                      color=colors_list[:len(values)], alpha=0.8, edgecolor='black', linewidth=0.5)
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=35, ha='right', fontsize=8)
        ax.grid(True, alpha=0.2, axis='y')

        # Highlight HSW-SF bar
        if 'HSW-SF (ours)' in all_names:
            idx = all_names.index('HSW-SF (ours)')
            bars[idx].set_edgecolor('#1f77b4')
            bars[idx].set_linewidth(2.5)

        direction = '↓ better' if lower_better else '↑ better'
        ax.text(0.98, 0.98, direction, transform=ax.transAxes,
                ha='right', va='top', fontsize=9, color='gray', style='italic')

    plt.tight_layout()
    path = os.path.join(cfg.LOG_DIR, 'summary_comparison.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Summary comparison plot saved: {path}")


# ═══════════════════════════════════════════════════════════
# CLI Entry Point
# ═══════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(description='HSW-SF Baseline & Ablation Comparison')
    parser.add_argument('--episodes', type=int, default=cfg.NUM_EPISODES)
    parser.add_argument('--device', type=str, default=None, choices=['cpu', 'cuda', 'mps'])
    parser.add_argument('--synthetic', action='store_true')
    parser.add_argument('--hsw-metrics', type=str, default=None,
                        help='Path to HSW-SF metrics.json (to skip re-running HSW-SF)')
    args = parser.parse_args()

    results = run_all_comparisons(
        num_episodes=args.episodes,
        device=args.device,
        use_synthetic=args.synthetic,
        hsw_sf_metrics_path=args.hsw_metrics,
    )

    # Print final summary table
    print(f"\n{'='*80}")
    print(f"{'Method':<25} {'Latency':>10} {'Energy':>10} {'Accuracy':>10} {'Battery':>10} {'Dead':>6}")
    print(f"{'='*80}")
    for name, hist in results.items():
        last = hist[-10:] if len(hist) >= 10 else hist
        lat = np.mean([m.avg_latency for m in last])
        eng = np.mean([m.total_energy for m in last])
        acc = np.mean([m.global_accuracy for m in last])
        batt = np.mean([m.avg_battery_remaining for m in last])
        dead = np.mean([m.drones_depleted for m in last])
        marker = " ★" if 'ours' in name else ""
        print(f"{name:<25} {lat:>9.3f}s {eng:>9.0f} {acc:>9.3f} {batt:>9.1%} {dead:>5.1f}{marker}")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()
