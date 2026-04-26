"""
Main simulation runner for HSW-SF.
Runs the full training loop: episodes → rounds → drone decisions → SplitFed execution.
"""
import os
import sys
import time
import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

import config as cfg
from drone import DroneNode
from topology import SmallWorldGraph
from physical_models import ChannelModel, JammingModel, MobilityModel
from splitfed import SplitFedManager, OffloadResult
from sac_clf import SACCLFAgent
from data_loader import download_eurosat, create_drone_dataloaders, _create_synthetic_dataset
from metrics import MetricsTracker, EpisodeMetrics


class HSWSFSimulation:
    """
    Main simulation orchestrator.

    Episode flow:
    1. Reset environment (positions, battery, graph)
    2. Each drone gets data partition
    3. For each round in episode:
       a. SAC agent observes state for each drone
       b. CLF gatekeeper filters unsafe actions
       c. Agent selects (Ptx, target, Lcut) per drone
       d. SplitFed executes: client forward → chain offload → server forward
       e. Gradients reverse chain → KD to student
       f. Collect rewards, update SAC
    4. Episode ends when convergence or max rounds
    5. Log metrics, repeat
    """

    def __init__(self, device: str = None, use_synthetic: bool = False):
        # Device — auto-detect if not specified or invalid
        if device is None or device not in ('cpu', 'cuda', 'mps'):
            if torch.cuda.is_available():
                self.device = 'cuda'
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = 'mps'
            else:
                self.device = 'cpu'
            if device is not None and device not in ('cpu', 'cuda', 'mps'):
                print(f"Warning: '{device}' is not a valid device, auto-detected '{self.device}'")
        else:
            self.device = device
        print(f"Using device: {self.device}")

        # Random state
        self.rng = np.random.default_rng(cfg.SEED)
        torch.manual_seed(cfg.SEED)
        np.random.seed(cfg.SEED)

        # Initialize components
        self._init_drones()
        self._init_topology()
        self._init_physical_models()
        self._init_data(use_synthetic)
        self._init_learning()
        self._init_agent()

        # Metrics
        self.metrics = MetricsTracker(cfg.LOG_DIR)

        print(f"Simulation initialized: {cfg.NUM_DRONES} drones, "
              f"{cfg.NUM_CLUSTERS} clusters, device={self.device}")

    def _init_drones(self):
        """Create heterogeneous drone fleet."""
        self.drones: List[DroneNode] = []

        # Assign classes based on distribution
        class_indices = []
        for cls_idx, count in enumerate(cfg.DRONE_CLASS_DISTRIBUTION):
            class_indices.extend([cls_idx] * count)
        self.rng.shuffle(class_indices)

        # Random initial positions
        positions = self.rng.uniform(0, cfg.AREA_SIZE, size=(cfg.NUM_DRONES, 2))
        self.positions = positions

        for i in range(cfg.NUM_DRONES):
            cls = cfg.DRONE_CLASSES[class_indices[i]]
            drone = DroneNode(
                drone_id=i,
                drone_class=cls,
                position=positions[i].copy(),
            )
            self.drones.append(drone)

        print(f"Created {cfg.NUM_DRONES} drones across "
              f"{len(cfg.DRONE_CLASSES)} classes")

    def _init_topology(self):
        """Build initial small-world graph."""
        self.topology = SmallWorldGraph(self.positions, cfg.NUM_CLUSTERS)

        # Update drone cluster assignments
        for i, drone in enumerate(self.drones):
            drone.cluster_id = self.topology.cluster_assignments[i]

        print(f"Topology: C={self.topology.clustering_coeff:.3f}, "
              f"L={self.topology.avg_path_length:.2f}, "
              f"Vtop={self.topology.compute_vtop():.4f}")

    def _init_physical_models(self):
        """Initialize channel, jamming, and mobility models."""
        self.channel = ChannelModel()
        self.jamming = JammingModel(self.rng)
        self.mobility = MobilityModel(
            self.positions, self.topology.cluster_assignments, self.rng
        )

    def _init_data(self, use_synthetic: bool = False):
        """Load EuroSAT and partition across drones."""
        if use_synthetic:
            train_dataset, test_dataset = _create_synthetic_dataset()
        else:
            train_dataset, test_dataset = download_eurosat()

        self.drone_loaders = create_drone_dataloaders(train_dataset, cfg.NUM_DRONES)

        # Create iterators
        self.drone_iterators: Dict[int, iter] = {}
        for drone_id, loader in self.drone_loaders.items():
            if loader is not None:
                self.drone_iterators[drone_id] = iter(loader)

        # Test loader
        from torch.utils.data import DataLoader
        self.test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

        print(f"Data loaded: {len(train_dataset)} train, {len(test_dataset)} test")

    def _init_learning(self):
        """Initialize SplitFed manager."""
        self.splitfed = SplitFedManager(device=self.device)

        # Init student models for all drones
        for drone in self.drones:
            self.splitfed.init_student(drone.drone_id, drone.gpu_mem)

    def _init_agent(self):
        """Initialize SAC-CLF agent."""
        state_dim = 6 + cfg.K_NEIGHBORS  # [battery, queue, h_bs, vtop, jammed, compute] + h_neigh
        self.agent = SACCLFAgent(
            state_dim=state_dim,
            max_neighbors=cfg.K_NEIGHBORS * 2,
            device=self.device
        )

    def _get_batch(self, drone_id: int):
        """Get next batch for a drone (cycles through data)."""
        if drone_id not in self.drone_iterators or self.drone_loaders.get(drone_id) is None:
            # Drone has no data — return synthetic batch
            return (torch.randn(cfg.LOCAL_BATCH_SIZE, 3, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE),
                    torch.randint(0, cfg.NUM_CLASSES, (cfg.LOCAL_BATCH_SIZE,)))

        try:
            batch = next(self.drone_iterators[drone_id])
        except StopIteration:
            self.drone_iterators[drone_id] = iter(self.drone_loaders[drone_id])
            batch = next(self.drone_iterators[drone_id])

        return batch

    def _compute_comm_costs(self, drone: DroneNode, target_id: int,
                            ptx_dbm: float) -> Tuple[float, float]:
        """Compute communication time and energy for an offload."""
        if target_id == -1:
            # To base station
            dist = np.linalg.norm(drone.position - cfg.BS_POSITION)
        else:
            dist = np.linalg.norm(drone.position - self.positions[target_id])

        # SINR with possible jamming
        jam_reduction = self.jamming.get_jam_sinr_reduction(drone.drone_id)
        sinr = self.channel.compute_sinr(ptx_dbm, dist) - jam_reduction

        # Smashed data size depends on Lcut (set externally)
        return sinr, dist

    def _build_chain(self, drone_id: int, target_id: int, lcut: int,
                     visited: set = None) -> List[int]:
        """
        Build offload chain from drone to eventual BS.
        Cascading: if target is a neighbor, that neighbor decides its own target.
        """
        if visited is None:
            visited = set()

        chain = [drone_id]
        visited.add(drone_id)

        if target_id == -1:
            # Direct to BS
            chain.append(-1)
            return chain

        # Offload to neighbor drone
        if target_id in visited:
            # Loop detected — fallback to BS
            chain.append(-1)
            return chain

        target_drone = self.drones[target_id]

        # Check if target can accept
        if not target_drone.can_accept_offload():
            # Target busy/dead — try BS directly
            chain.append(-1)
            return chain

        chain.append(target_id)
        target_drone.queue_length += 1

        # Target drone now decides: BS or another neighbor?
        # Heuristic: if close to BS, go direct; otherwise chain further
        dist_to_bs = np.linalg.norm(target_drone.position - cfg.BS_POSITION)
        sinr_to_bs = self.channel.compute_sinr(cfg.DRONE_MAX_TX_POWER_DBM, dist_to_bs)

        if sinr_to_bs > 10.0 or len(chain) >= 5:
            # Good channel to BS or chain too long
            chain.append(-1)
        else:
            # Try to find next hop
            neighbors = self.topology.get_neighbors(target_id)
            neighbors = [n for n in neighbors if n not in visited and
                        self.drones[n].can_accept_offload()]

            if neighbors:
                # Pick closest to BS
                dists = [np.linalg.norm(self.positions[n] - cfg.BS_POSITION) for n in neighbors]
                next_hop = neighbors[np.argmin(dists)]
                sub_chain = self._build_chain(target_id, next_hop, lcut, visited)
                chain = chain[:-1] + sub_chain  # merge, avoiding duplicate target_id
            else:
                chain.append(-1)

        return chain

    def run_episode(self, episode: int, explore: bool = True, warmup: bool = False) -> EpisodeMetrics:
        """Run one full episode (many SplitFed rounds until convergence).
        warmup: if True, take random actions and don't update SAC weights.
        """
        ep_metrics = EpisodeMetrics(episode=episode)

        # Reset dynamic state
        for drone in self.drones:
            drone.reset()
        self.jamming.reset()  # also randomizes episode intensity

        # Track per-round metrics
        round_latencies = []
        round_energies = []
        round_rewards = []
        round_losses = []
        offload_counts = {'bs': 0, 'neighbor': 0, 'student': 0}
        chain_lengths = []

        prev_vtop = self.topology.compute_vtop()
        sac_update_info = {}

        for round_num in range(cfg.MAX_ROUNDS_PER_EPISODE):
            # --- Jamming events ---
            newly_jammed = self.jamming.step(round_num, cfg.MAX_ROUNDS_PER_EPISODE, cfg.NUM_DRONES)
            for j_id in newly_jammed:
                self.drones[j_id].is_jammed = True
            # Un-jam drones whose jam expired
            for drone in self.drones:
                if drone.is_jammed and not self.jamming.is_jammed(drone.drone_id):
                    drone.is_jammed = False

            # --- Mobility update ---
            if round_num % cfg.POSITION_UPDATE_INTERVAL == 0 and round_num > 0:
                self.positions = self.mobility.step(self.positions)
                for i, drone in enumerate(self.drones):
                    drone.position = self.positions[i]
                # Update graph with new positions (every few rounds to save compute)
                if round_num % 5 == 0:
                    self.topology.update_positions(self.positions)

            # --- Rewire if nodes failed ---
            dead_nodes = [d.drone_id for d in self.drones if not d.is_alive]
            alive_nodes = [d.drone_id for d in self.drones if d.is_alive]
            for dead_id in dead_nodes:
                # Pass the current adaptive eta down to the topology manager
                new_edges = self.topology.rewire_after_failure(dead_id, alive_nodes, self.agent.clf.eta)
                ep_metrics.rewiring_events += len(new_edges)

            # --- CLF update ---
            current_vtop = self.topology.compute_vtop()
            vtop_deriv = self.topology.compute_vtop_derivative(prev_vtop, current_vtop)
            self.agent.clf.prev_vtop = prev_vtop
            prev_vtop = current_vtop

            # --- Process each drone ---
            round_total_latency = 0.0
            round_total_energy = 0.0
            active_drones = [d for d in self.drones if d.is_alive]

            for drone in active_drones:
                # Get batch
                batch = self._get_batch(drone.drone_id)

                # Build state
                state = self.agent.build_state(
                    drone, self.topology, self.channel, cfg.BS_POSITION
                )

                # Get neighbors
                neighbors = self.topology.get_neighbors(drone.drone_id)
                alive_neighbors = [n for n in neighbors if self.drones[n].is_alive]

                # --- Decision: SAC agent or heuristic ---
                if drone.battery_fraction < cfg.BATTERY_CRITICAL_THRESHOLD:
                    # Critical battery — forced student fallback
                    ptx_dbm, target_id, lcut = 0, drone.drone_id, 0
                    use_student = True
                elif drone.is_jammed and not alive_neighbors:
                    # Completely jammed, no neighbors — student fallback
                    ptx_dbm, target_id, lcut = 0, drone.drone_id, 0
                    use_student = True
                elif drone.battery_fraction < cfg.BATTERY_LOW_THRESHOLD and not drone.is_jammed:
                    # Low battery — SAC decides but state reflects urgency
                    ptx_dbm, target_id, lcut = self.agent.select_action(
                        state, alive_neighbors, drone.drone_id,
                        self.topology, self.channel, self.positions,
                        cfg.BS_POSITION, explore=explore
                    )
                    use_student = False
                else:
                    # Normal: SAC agent selects action
                    ptx_dbm, target_id, lcut = self.agent.select_action(
                        state, alive_neighbors, drone.drone_id,
                        self.topology, self.channel, self.positions,
                        cfg.BS_POSITION, explore=explore
                    )
                    use_student = False

                # --- Execute ---
                if use_student:
                    # Student fallback — only local compute, NO communication
                    student_flops = cfg.TOTAL_MODEL_FLOPS * 0.1
                    compute_time = drone.compute_time(student_flops)

                    # Realistic student energy: compute + system overhead
                    student_compute_energy = cfg.BATTERY_DRAIN_COMPUTE_PER_PASS * 0.3  # student is small
                    drone.drain_battery(student_compute_energy)

                    result = self.splitfed.execute_student_fallback(
                        drone.drone_id, batch, compute_time, student_compute_energy
                    )
                    result.total_energy = student_compute_energy
                    offload_counts['student'] += 1
                    drone.using_student = True

                else:
                    # Build offload chain
                    chain = self._build_chain(drone.drone_id, target_id, lcut)
                    chain_lengths.append(len(chain))

                    if target_id == -1:
                        offload_counts['bs'] += 1
                    else:
                        offload_counts['neighbor'] += 1

                    # --- Compute realistic costs for each hop ---
                    drone_compute_times = {}
                    drone_compute_energies = {}
                    comm_times = {}
                    comm_energies = {}

                    # Source drone: client-side compute
                    client_flops = self.splitfed.split_model.compute_client_flops(lcut)
                    drone_compute_times[drone.drone_id] = drone.compute_time(client_flops)
                    client_frac = client_flops / cfg.TOTAL_MODEL_FLOPS
                    drone_compute_energies[drone.drone_id] = cfg.BATTERY_DRAIN_COMPUTE_PER_PASS * client_frac

                    smashed_size = self.splitfed.split_model.get_smashed_data_size(lcut)
                    smashed_size_mb = smashed_size / (1024 * 1024)

                    # Track total energy for each drone in chain
                    chain_drone_energy = {}  # drone_id -> total mAh drained
                    chain_drone_energy[drone.drone_id] = drone_compute_energies[drone.drone_id]

                    for hop_idx in range(len(chain) - 1):
                        hop_from = chain[hop_idx]
                        hop_to = chain[hop_idx + 1]

                        if hop_to == -1:
                            dist = np.linalg.norm(self.positions[hop_from] - cfg.BS_POSITION)
                        else:
                            dist = np.linalg.norm(self.positions[hop_from] - self.positions[hop_to])

                        jam_red = self.jamming.get_jam_sinr_reduction(hop_from)
                        sinr = self.channel.compute_sinr(ptx_dbm, dist) - jam_red

                        comm_t = self.channel.compute_transmission_time(smashed_size, sinr)

                        # Realistic energy: TX for sender, RX for receiver
                        tx_energy = cfg.BATTERY_DRAIN_TX_PER_MB * smashed_size_mb
                        rx_energy = cfg.BATTERY_DRAIN_RX_PER_MB * smashed_size_mb

                        comm_times[(hop_from, hop_to)] = comm_t
                        comm_energies[(hop_from, hop_to)] = tx_energy  # for result tracking

                        # Drain the SENDER for TX
                        if hop_from in chain_drone_energy:
                            chain_drone_energy[hop_from] += tx_energy
                        else:
                            chain_drone_energy[hop_from] = tx_energy

                        # Drain the RECEIVER for RX (only if it's a drone, not BS)
                        if hop_to != -1:
                            if hop_to in chain_drone_energy:
                                chain_drone_energy[hop_to] += rx_energy
                            else:
                                chain_drone_energy[hop_to] = rx_energy

                            # Intermediate drone also computes some layers
                            inter_flops = cfg.TOTAL_MODEL_FLOPS * 0.15
                            inter_compute_energy = cfg.BATTERY_DRAIN_COMPUTE_PER_PASS * 0.15
                            drone_compute_times[hop_to] = self.drones[hop_to].compute_time(inter_flops)
                            drone_compute_energies[hop_to] = inter_compute_energy
                            chain_drone_energy[hop_to] += inter_compute_energy

                    # Gradient reverse chain also costs TX/RX (smaller — ~30% of forward)
                    gradient_size_mb = smashed_size_mb * 0.3
                    for hop_idx in range(len(chain) - 1, 0, -1):
                        hop_from = chain[hop_idx]
                        hop_to = chain[hop_idx - 1]
                        if hop_from == -1:
                            # BS sending gradients — only receiver drone pays RX
                            if hop_to in chain_drone_energy:
                                chain_drone_energy[hop_to] += cfg.BATTERY_DRAIN_RX_PER_MB * gradient_size_mb
                            else:
                                chain_drone_energy[hop_to] = cfg.BATTERY_DRAIN_RX_PER_MB * gradient_size_mb
                        elif hop_to != -1:
                            # Drone-to-drone gradient relay
                            chain_drone_energy[hop_from] = chain_drone_energy.get(hop_from, 0) + cfg.BATTERY_DRAIN_TX_PER_MB * gradient_size_mb
                            chain_drone_energy[hop_to] = chain_drone_energy.get(hop_to, 0) + cfg.BATTERY_DRAIN_RX_PER_MB * gradient_size_mb

                    # Execute SplitFed round
                    result = self.splitfed.execute_splitfed_round(
                        drone.drone_id, batch, lcut, chain,
                        drone_compute_times, comm_times, comm_energies,
                        drone_compute_energies
                    )

                    # --- Drain battery for ALL drones in the chain ---
                    total_chain_energy = 0.0
                    for chain_drone_id, energy_mah in chain_drone_energy.items():
                        if chain_drone_id >= 0 and chain_drone_id < len(self.drones):
                            self.drones[chain_drone_id].drain_battery(energy_mah)
                            total_chain_energy += energy_mah

                    result.total_energy = total_chain_energy

                # --- Update source drone state ---
                drone.local_loss = result.loss
                drone.rounds_completed += 1

                if result.chain:
                    drone.current_target = result.chain[1] if len(result.chain) > 1 else result.chain[0]

                # System overhead: ALL active drones pay idle/hover cost every round
                # (applied once outside per-drone loop below)

                # --- Compute reward and store experience ---
                prev_target = self.agent.prev_targets.get(drone.drone_id)
                reward = self.agent.compute_reward(result, drone, prev_target)
                self.agent.prev_targets[drone.drone_id] = drone.current_target

                next_state = self.agent.build_state(
                    drone, self.topology, self.channel, cfg.BS_POSITION
                )

                done = (not drone.is_alive or
                        round_num == cfg.MAX_ROUNDS_PER_EPISODE - 1)

                # Encode action for replay buffer
                action_encoded = np.array([
                    ptx_dbm / cfg.DRONE_MAX_TX_POWER_DBM,
                    float(target_id) / max(len(alive_neighbors), 1),
                    float(lcut) / cfg.MAX_CUT_LAYER
                ], dtype=np.float32)

                self.agent.replay_buffer.push(
                    state, action_encoded, reward, next_state, float(done)
                )

                round_total_latency += result.total_latency
                round_total_energy += result.total_energy
                round_rewards.append(reward)
                round_losses.append(result.loss if result.loss < 100 else 5.0)

            # --- System overhead: ALL active drones pay hover/idle cost every round ---
            for d in active_drones:
                system_drain = cfg.BATTERY_DRAIN_SYSTEM_PER_ROUND + cfg.BATTERY_DRAIN_IDLE_PER_ROUND
                d.drain_battery(system_drain)
                round_total_energy += system_drain

            # --- Update SAC agent (only after warmup) ---
            if len(self.agent.replay_buffer) >= cfg.SAC_BATCH_SIZE and not warmup:
                sac_update_info = self.agent.update()

            round_latencies.append(round_total_latency / max(len(active_drones), 1))
            round_energies.append(round_total_energy)

            # --- Update CLF eta based on latency prediction error ---
            if round_num > 0:
                expected = round_latencies[-2] if len(round_latencies) > 1 else 0.1
                actual = round_latencies[-1]
                self.agent.clf.update_eta(expected, actual)

            # --- Check convergence ---
            if round_num > 10 and len(round_losses) > 20:
                recent_loss = np.mean(round_losses[-10:])
                prev_loss = np.mean(round_losses[-20:-10])
                if abs(recent_loss - prev_loss) < cfg.CONVERGENCE_THRESHOLD:
                    break

        # --- Aggregate weights ---
        participating = [d.drone_id for d in self.drones if d.is_alive and d.rounds_completed > 0]
        self.splitfed.aggregate_weights(participating)

        # --- Evaluate global model ---
        try:
            accuracy = self.splitfed.get_model_accuracy(self.test_loader)
        except Exception:
            accuracy = 0.0

        # --- Compile episode metrics ---
        ep_metrics.num_rounds = round_num + 1
        ep_metrics.avg_latency = np.mean(round_latencies) if round_latencies else 0
        ep_metrics.max_latency = np.max(round_latencies) if round_latencies else 0
        ep_metrics.total_latency = np.sum(round_latencies)
        ep_metrics.avg_comm_latency = np.mean([rl * 0.6 for rl in round_latencies])
        ep_metrics.avg_compute_latency = np.mean([rl * 0.4 for rl in round_latencies])
        ep_metrics.total_energy = np.sum(round_energies)
        ep_metrics.avg_energy = np.mean(round_energies) if round_energies else 0
        ep_metrics.avg_battery_remaining = np.mean([d.battery_fraction for d in self.drones])
        ep_metrics.drones_depleted = sum(1 for d in self.drones if not d.is_alive)
        ep_metrics.global_accuracy = accuracy
        ep_metrics.avg_local_loss = np.mean(round_losses) if round_losses else 0
        ep_metrics.clustering_coeff = self.topology.clustering_coeff
        ep_metrics.avg_path_length = self.topology.avg_path_length
        ep_metrics.vtop = self.topology.compute_vtop()
        ep_metrics.algebraic_connectivity = self.topology.algebraic_connectivity
        ep_metrics.num_jammed = sum(1 for d in self.drones if d.is_jammed)
        ep_metrics.num_dead = sum(1 for d in self.drones if not d.is_alive)
        ep_metrics.offloads_to_bs = offload_counts['bs']
        ep_metrics.offloads_to_neighbor = offload_counts['neighbor']
        ep_metrics.student_fallbacks = offload_counts['student']
        ep_metrics.avg_chain_length = np.mean(chain_lengths) if chain_lengths else 1
        ep_metrics.avg_reward = np.mean(round_rewards) if round_rewards else 0
        ep_metrics.critic_loss = sac_update_info.get('critic_loss', 0)
        ep_metrics.actor_loss = sac_update_info.get('actor_loss', 0)
        ep_metrics.alpha = sac_update_info.get('alpha', 0)

        return ep_metrics

    def run(self, num_episodes: int = cfg.NUM_EPISODES):
        """Run full simulation."""
        print(f"\n{'='*60}")
        print(f"Starting HSW-SF Simulation: {num_episodes} episodes")
        print(f"{'='*60}\n")

        start_time = time.time()

        for episode in range(num_episodes):
            ep_start = time.time()

            # Warmup: random exploration for first few episodes, no SAC updates
            warmup = episode < cfg.WARMUP_EPISODES
            explore = True  # always explore (SAC is stochastic by default)

            # Run episode
            ep_metrics = self.run_episode(episode, explore=explore, warmup=warmup)
            self.metrics.log_episode(ep_metrics)

            ep_time = time.time() - ep_start

            # Print progress
            mode = "WARMUP" if warmup else "TRAIN "
            print(f"[{mode}] Ep {episode:3d}/{num_episodes} | "
                  f"Rounds: {ep_metrics.num_rounds:2d} | "
                  f"Lat: {ep_metrics.avg_latency:.3f}s | "
                  f"Energy: {ep_metrics.total_energy:.0f}mAh | "
                  f"Acc: {ep_metrics.global_accuracy:.3f} | "
                  f"Batt: {ep_metrics.avg_battery_remaining:.1%} | "
                  f"Dead: {ep_metrics.drones_depleted} | "
                  f"Stud: {ep_metrics.student_fallbacks} | "
                  f"R: {ep_metrics.avg_reward:.3f} | "
                  f"{ep_time:.1f}s")

            # Save plots periodically
            if (episode + 1) % cfg.PLOT_EVERY == 0:
                self.metrics.plot_training_curves()
                self.metrics.save_json()

            # Save checkpoint
            if (episode + 1) % 20 == 0:
                os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
                self.agent.save(os.path.join(cfg.CHECKPOINT_DIR, f'sac_ep{episode}.pt'))

        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"Simulation complete! Total time: {total_time/3600:.1f} hours")
        print(f"{'='*60}")

        # Final plots
        self.metrics.plot_training_curves()
        self.metrics.save_json()

        return self.metrics


def main():
    """Entry point."""
    import argparse
    parser = argparse.ArgumentParser(description='HSW-SF Simulation')
    parser.add_argument('--episodes', type=int, default=cfg.NUM_EPISODES)
    parser.add_argument('--device', type=str, default=None, choices=['cpu', 'cuda', 'mps'],
                        help='Device (auto-detects if omitted)')
    parser.add_argument('--synthetic', action='store_true', help='Use synthetic data')
    args = parser.parse_args()

    sim = HSWSFSimulation(device=args.device, use_synthetic=args.synthetic)
    metrics = sim.run(num_episodes=args.episodes)

    print("\nFinal metrics:")
    final = metrics.history[-1]
    print(f"  Accuracy: {final.global_accuracy:.4f}")
    print(f"  Avg Latency: {final.avg_latency:.4f}s")
    print(f"  Total Energy: {final.total_energy:.1f}mAh")
    print(f"  Vtop: {final.vtop:.4f}")


if __name__ == '__main__':
    main()