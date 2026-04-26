"""
SAC-CLF Agent: Soft Actor-Critic with Control Lyapunov Function constraints.
- Hybrid action space: continuous Ptx, discrete target, discrete Lcut
- CLF gatekeeper blocks unsafe actions
- Adaptive constraint strength η(t)
- Dampening cost for route stability
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Categorical
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import deque
import random
import config as cfg


# ─────────────────────────────────────────────
# Replay Buffer
# ─────────────────────────────────────────────

class ReplayBuffer:
    """Experience replay buffer for SAC."""

    def __init__(self, capacity: int = cfg.SAC_BUFFER_SIZE):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int = cfg.SAC_BATCH_SIZE):
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.FloatTensor(np.array(states)),
            torch.FloatTensor(np.array(actions)),
            torch.FloatTensor(np.array(rewards)).unsqueeze(1),
            torch.FloatTensor(np.array(next_states)),
            torch.FloatTensor(np.array(dones)).unsqueeze(1),
        )

    def __len__(self):
        return len(self.buffer)


# ─────────────────────────────────────────────
# Networks
# ─────────────────────────────────────────────

class HybridActor(nn.Module):
    """
    Actor network for hybrid action space.
    Outputs:
    - Continuous: Ptx (transmission power)
    - Discrete: target node selection
    - Discrete: cut layer selection
    """

    def __init__(self, state_dim: int, max_neighbors: int,
                 num_lcut_options: int, hidden_dim: int = cfg.SAC_HIDDEN_DIM):
        super().__init__()
        self.max_neighbors = max_neighbors  # max possible targets (neighbors + BS)
        self.num_lcut_options = num_lcut_options

        # Shared backbone
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Continuous head: Ptx (mean, log_std)
        self.ptx_mean = nn.Linear(hidden_dim, 1)
        self.ptx_log_std = nn.Linear(hidden_dim, 1)

        # Discrete head: target selection
        self.target_logits = nn.Linear(hidden_dim, max_neighbors + 1)  # +1 for BS

        # Discrete head: cut layer selection
        self.lcut_logits = nn.Linear(hidden_dim, num_lcut_options)

    def forward(self, state, action_mask=None):
        """
        Returns:
        - ptx_dist: Normal distribution for transmission power
        - target_dist: Categorical for target selection
        - lcut_dist: Categorical for cut layer selection
        """
        h = self.backbone(state)

        # Continuous: Ptx
        ptx_mean = self.ptx_mean(h)
        ptx_log_std = self.ptx_log_std(h).clamp(-5, 2)
        ptx_dist = Normal(ptx_mean, ptx_log_std.exp())

        # Discrete: target
        t_logits = self.target_logits(h)
        if action_mask is not None:
            # Mask out unsafe/unavailable targets
            t_logits = t_logits.masked_fill(~action_mask, -1e8)
        target_dist = Categorical(logits=t_logits)

        # Discrete: Lcut
        lcut_dist = Categorical(logits=self.lcut_logits(h))

        return ptx_dist, target_dist, lcut_dist

    def sample(self, state, action_mask=None):
        """Sample action and compute log probability."""
        ptx_dist, target_dist, lcut_dist = self.forward(state, action_mask)

        # Sample continuous
        ptx_raw = ptx_dist.rsample()
        ptx = torch.sigmoid(ptx_raw)  # normalize to [0, 1], scale to [0, Pmax] later
        log_prob_ptx = ptx_dist.log_prob(ptx_raw) - torch.log(ptx * (1 - ptx) + 1e-6)

        # Sample discrete
        target = target_dist.sample()
        log_prob_target = target_dist.log_prob(target)

        lcut = lcut_dist.sample()
        log_prob_lcut = lcut_dist.log_prob(lcut)

        # Combined action
        action = torch.cat([ptx, target.float().unsqueeze(-1),
                           lcut.float().unsqueeze(-1)], dim=-1)

        log_prob = log_prob_ptx.squeeze(-1) + log_prob_target + log_prob_lcut

        return action, log_prob


class TwinCritic(nn.Module):
    """Twin Q-networks for SAC."""

    def __init__(self, state_dim: int, action_dim: int,
                 hidden_dim: int = cfg.SAC_HIDDEN_DIM):
        super().__init__()

        self.q1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        self.q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state, action):
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa), self.q2(sa)


# ─────────────────────────────────────────────
# CLF Gatekeeper
# ─────────────────────────────────────────────

class CLFGatekeeper:
    """
    Control Lyapunov Function gatekeeper.
    Blocks actions that would violate topological stability.
    """

    def __init__(self):
        self.eta = cfg.CLF_ETA_BASE
        self.prev_vtop = 0.0
        self.latency_expected = 0.0
        self.latency_actual = 0.0

    def update_eta(self, latency_expected: float, latency_actual: float):
        """Adaptive constraint strength (Eq. 8-9)."""
        delta_net = abs(latency_expected - latency_actual)
        self.eta = cfg.CLF_ETA_BASE * (1 + cfg.CLF_ETA_SCALE * delta_net)
        self.latency_expected = latency_expected
        self.latency_actual = latency_actual

    def check_stability(self, vtop: float, vtop_derivative: float) -> bool:
        """
        Check Lyapunov stability condition (Eq. 7).
        Returns True if action is SAFE (condition satisfied).
        """
        # V̇_top ≤ -η(t) * V_top
        return vtop_derivative <= -self.eta * vtop

    def get_action_mask(self, drone_id: int, neighbors: List[int],
                    topology, channel_model, positions,
                    bs_position, mask_size: int = None) -> torch.Tensor:
        if mask_size is None:
            mask_size = cfg.K_NEIGHBORS * 2 + 1
        mask = torch.zeros(mask_size, dtype=torch.bool)

        vtop = topology.compute_vtop()
        mask[0] = True  # BS is always an option

        # MATHEMATICAL FIX: Tie the safe radius directly to the Lyapunov constraint strength η(t)
        # As η(t) increases (during jamming), the safe radius dynamically shrinks.
        safe_radius = cfg.COMM_RANGE / max(1.0, self.eta)

        for idx, n_id in enumerate(neighbors[:mask_size - 1], start=1):
            if topology.graph.has_edge(drone_id, n_id):
                mask[idx] = True

                # Enforce the adaptive Lyapunov radius
                if vtop > cfg.CLF_VTOP_THRESHOLD:
                    dist = np.linalg.norm(positions[drone_id] - positions[n_id])
                    if dist > safe_radius:
                        mask[idx] = False  
        return mask

    def reset(self):
        self.eta = cfg.CLF_ETA_BASE
        self.prev_vtop = 0.0


# ─────────────────────────────────────────────
# SAC-CLF Agent
# ─────────────────────────────────────────────

class SACCLFAgent:
    """
    Full SAC-CLF agent combining:
    - Hybrid actor for (Ptx, target, Lcut) selection
    - Twin critics
    - CLF gatekeeper
    - Dampening cost
    - Auto-tuned entropy
    """

    def __init__(self, state_dim: int, max_neighbors: int = 15,
                 device: str = 'cuda'):
        self.device = device
        self.state_dim = state_dim
        self.max_neighbors = max_neighbors
        self.action_dim = 3  # [ptx, target, lcut]

        # Lcut options
        lcut_range = list(range(cfg.MIN_CUT_LAYER, cfg.MAX_CUT_LAYER + 1, 2))
        self.lcut_options = lcut_range
        self.num_lcut_options = len(lcut_range)

        # Networks
        self.actor = HybridActor(state_dim, max_neighbors,
                                  self.num_lcut_options).to(device)
        self.critic = TwinCritic(state_dim, self.action_dim).to(device)
        self.critic_target = TwinCritic(state_dim, self.action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # Optimizers
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=cfg.SAC_LEARNING_RATE
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=cfg.SAC_LEARNING_RATE
        )

        # Auto-tune entropy
        self.target_entropy = -self.action_dim
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=cfg.SAC_LEARNING_RATE)

        # CLF and dampening
        self.clf = CLFGatekeeper()
        self.replay_buffer = ReplayBuffer()

        # Dampening state: track previous targets per drone
        self.prev_targets: Dict[int, int] = {}

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def build_state(self, drone, topology, channel_model, bs_position) -> np.ndarray:
        """
        Construct state vector for a drone (Eq. 1).
        s_t = {E_batt, Q_len, h_BS, h_neigh, σ_top}
        """
        # Battery fraction
        e_batt = drone.battery_fraction

        # Queue length (normalized)
        q_len = drone.queue_length / drone.max_queue

        # Channel quality to BS
        dist_bs = np.linalg.norm(drone.position - bs_position)
        h_bs = channel_model.compute_sinr(cfg.DRONE_MAX_TX_POWER_DBM, dist_bs) / 30.0  # normalize

        # Channel quality to neighbors (top-k)
        neighbors = topology.get_neighbors(drone.drone_id)
        h_neigh = np.zeros(cfg.K_NEIGHBORS)
        for idx, n_id in enumerate(neighbors[:cfg.K_NEIGHBORS]):
            dist_n = np.linalg.norm(drone.position - topology.positions[n_id])
            h_neigh[idx] = channel_model.compute_sinr(
                cfg.DRONE_MAX_TX_POWER_DBM, dist_n
            ) / 30.0

        # Topological stability
        sigma_top = topology.compute_vtop()

        # Additional features
        is_jammed = float(drone.is_jammed)
        compute_factor = drone.compute_factor / 1.5  # normalize

        state = np.concatenate([
            [e_batt, q_len, h_bs, sigma_top, is_jammed, compute_factor],
            h_neigh
        ])

        return state.astype(np.float32)

    def select_action(self, state: np.ndarray, neighbors: List[int],
                      drone_id: int, topology, channel_model,
                      positions, bs_position,
                      explore: bool = True) -> Tuple[float, int, int]:
        """
        Select action (Ptx, target, Lcut) with CLF gatekeeper.
        Returns: (ptx_watts, target_id, lcut)
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        # Get action mask from CLF gatekeeper
        mask_size = self.max_neighbors + 1  # must match actor target_logits output
        action_mask = self.clf.get_action_mask(
            drone_id, neighbors, topology, channel_model, positions, bs_position,
            mask_size=mask_size
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():
            if explore:
                action, log_prob = self.actor.sample(state_tensor, action_mask)
            else:
                ptx_dist, target_dist, lcut_dist = self.actor(state_tensor, action_mask)
                ptx = torch.sigmoid(ptx_dist.mean)
                target = target_dist.probs.argmax(dim=-1)
                lcut = lcut_dist.probs.argmax(dim=-1)
                action = torch.cat([ptx, target.float().unsqueeze(-1),
                                   lcut.float().unsqueeze(-1)], dim=-1)

        action_np = action.cpu().numpy().flatten()

        # Decode action
        ptx_normalized = float(np.clip(action_np[0], 0, 1))
        ptx_dbm = ptx_normalized * cfg.DRONE_MAX_TX_POWER_DBM

        target_idx = int(np.clip(action_np[1], 0, len(neighbors)))
        if target_idx == 0:
            target_id = -1  # BS
        else:
            target_id = neighbors[min(target_idx - 1, len(neighbors) - 1)] if neighbors else -1

        lcut_idx = int(np.clip(action_np[2], 0, self.num_lcut_options - 1))
        lcut = self.lcut_options[lcut_idx]

        return ptx_dbm, target_id, lcut

    def compute_reward(self, result, drone, prev_target: Optional[int]) -> float:
        """
        Compute reward (Eq. 3) with dampening (Eq. 10).
        R = -[w1*T_total + w2*E_total] + α*H(π) - β*||target_change||
        """
        # Normalize latency and energy
        latency_norm = result.total_latency / 10.0  # ~10s max
        energy_norm = result.total_energy / drone.battery_max

        # Base reward
        reward = -(cfg.REWARD_W_LATENCY * latency_norm +
                   cfg.REWARD_W_ENERGY * energy_norm)

        # Bonus for successful completion
        if result.success:
            reward += 0.5
            # Accuracy bonus
            reward += 0.3 * result.accuracy
        else:
            reward -= 1.0

        # Dampening penalty (Eq. 10)
        if prev_target is not None and result.chain:
            current_target = result.chain[1] if len(result.chain) > 1 else result.chain[0]
            if current_target != prev_target:
                reward -= cfg.DAMPENING_BETA

        # Battery critical penalty
        if drone.battery_fraction < cfg.BATTERY_CRITICAL_THRESHOLD:
            reward -= 0.5

        return reward

    def update(self, batch_size: int = cfg.SAC_BATCH_SIZE):
        """Update actor and critic networks."""
        if len(self.replay_buffer) < batch_size:
            return {}

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # --- Critic update ---
        with torch.no_grad():
            next_actions, next_log_probs = self.actor.sample(next_states)
            q1_next, q2_next = self.critic_target(next_states, next_actions)
            q_next = torch.min(q1_next, q2_next) - self.alpha * next_log_probs.unsqueeze(1)
            q_target = rewards + cfg.SAC_GAMMA * (1 - dones) * q_next

        q1, q2 = self.critic(states, actions)
        critic_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()

        # --- Actor update ---
        new_actions, log_probs = self.actor.sample(states)
        q1_new, q2_new = self.critic(states, new_actions)
        q_new = torch.min(q1_new, q2_new)
        actor_loss = (self.alpha * log_probs.unsqueeze(1) - q_new).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()

        # --- Alpha update (auto-tune entropy) ---
        alpha_loss = -(self.log_alpha * (log_probs.detach() + self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # --- Soft target update ---
        for param, target_param in zip(self.critic.parameters(),
                                        self.critic_target.parameters()):
            target_param.data.copy_(
                cfg.SAC_TAU * param.data + (1 - cfg.SAC_TAU) * target_param.data
            )

        return {
            'critic_loss': critic_loss.item(),
            'actor_loss': actor_loss.item(),
            'alpha': self.alpha.item(),
            'buffer_size': len(self.replay_buffer),
        }

    def save(self, path: str):
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'log_alpha': self.log_alpha.data,
        }, path)

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        self.log_alpha.data = checkpoint['log_alpha']