"""
Metrics tracking and visualization for the HSW-SF simulation.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Dict, List, Optional
from dataclasses import dataclass, field
import json
import os


@dataclass
class EpisodeMetrics:
    """Metrics for one episode."""
    episode: int = 0
    num_rounds: int = 0

    # Latency
    avg_latency: float = 0.0
    max_latency: float = 0.0
    total_latency: float = 0.0
    avg_comm_latency: float = 0.0
    avg_compute_latency: float = 0.0

    # Energy
    avg_energy: float = 0.0
    total_energy: float = 0.0
    avg_battery_remaining: float = 0.0
    drones_depleted: int = 0

    # Accuracy
    global_accuracy: float = 0.0
    avg_local_loss: float = 0.0

    # Topology
    clustering_coeff: float = 0.0
    avg_path_length: float = 0.0
    vtop: float = 0.0
    algebraic_connectivity: float = 0.0
    num_jammed: int = 0
    num_dead: int = 0
    rewiring_events: int = 0

    # Offloading
    offloads_to_bs: int = 0
    offloads_to_neighbor: int = 0
    student_fallbacks: int = 0
    avg_chain_length: float = 0.0

    # SAC
    critic_loss: float = 0.0
    actor_loss: float = 0.0
    alpha: float = 0.0
    avg_reward: float = 0.0


class MetricsTracker:
    """Tracks metrics across all episodes and generates plots."""

    def __init__(self, log_dir: str = 'logs'):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.history: List[EpisodeMetrics] = []
        self.baseline_histories: Dict[str, List[EpisodeMetrics]] = {}

    def log_episode(self, metrics: EpisodeMetrics):
        self.history.append(metrics)

    def log_baseline_episode(self, baseline_name: str, metrics: EpisodeMetrics):
        if baseline_name not in self.baseline_histories:
            self.baseline_histories[baseline_name] = []
        self.baseline_histories[baseline_name].append(metrics)

    def save_json(self, filename: str = 'metrics.json'):
        """Save all metrics to JSON."""
        data = {
            'hsw_sf': [vars(m) for m in self.history],
        }
        for name, hist in self.baseline_histories.items():
            data[name] = [vars(m) for m in hist]

        path = os.path.join(self.log_dir, filename)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=str)

    def plot_training_curves(self, save_path: str = None):
        """Generate comprehensive training plots."""
        if not self.history:
            return

        fig, axes = plt.subplots(3, 3, figsize=(18, 14))
        fig.suptitle('HSW-SF Training Progress', fontsize=16, fontweight='bold')

        episodes = [m.episode for m in self.history]

        # 1. Average Latency
        ax = axes[0, 0]
        ax.plot(episodes, [m.avg_latency for m in self.history], 'b-', label='HSW-SF', linewidth=2)
        for name, hist in self.baseline_histories.items():
            ax.plot([m.episode for m in hist], [m.avg_latency for m in hist], '--', label=name)
        ax.set_ylabel('Avg Latency (s)')
        ax.set_title('Latency per Episode')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 2. Total Energy
        ax = axes[0, 1]
        ax.plot(episodes, [m.total_energy for m in self.history], 'r-', label='HSW-SF', linewidth=2)
        for name, hist in self.baseline_histories.items():
            ax.plot([m.episode for m in hist], [m.total_energy for m in hist], '--', label=name)
        ax.set_ylabel('Total Energy (mAh)')
        ax.set_title('Energy Consumption')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 3. Global Accuracy
        ax = axes[0, 2]
        ax.plot(episodes, [m.global_accuracy for m in self.history], 'g-', label='HSW-SF', linewidth=2)
        for name, hist in self.baseline_histories.items():
            ax.plot([m.episode for m in hist], [m.global_accuracy for m in hist], '--', label=name)
        ax.set_ylabel('Accuracy')
        ax.set_title('Global Model Accuracy')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 4. Vtop (Lyapunov stability)
        ax = axes[1, 0]
        ax.plot(episodes, [m.vtop for m in self.history], 'purple', linewidth=2)
        ax.axhline(y=cfg_CLF_VTOP_THRESHOLD, color='red', linestyle=':', label='Threshold')
        ax.set_ylabel('V_top')
        ax.set_title('Lyapunov Stability (V_top)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 5. Offloading distribution
        ax = axes[1, 1]
        bs_offloads = [m.offloads_to_bs for m in self.history]
        neigh_offloads = [m.offloads_to_neighbor for m in self.history]
        student_fbs = [m.student_fallbacks for m in self.history]
        ax.stackplot(episodes, bs_offloads, neigh_offloads, student_fbs,
                      labels=['To BS', 'To Neighbor', 'Student Fallback'],
                      colors=['#1f77b4', '#2ca02c', '#d62728'], alpha=0.7)
        ax.set_ylabel('Count')
        ax.set_title('Offloading Decisions')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 6. SAC losses
        ax = axes[1, 2]
        ax.plot(episodes, [m.critic_loss for m in self.history], 'b-', label='Critic')
        ax.plot(episodes, [m.actor_loss for m in self.history], 'r-', label='Actor')
        ax.set_ylabel('Loss')
        ax.set_title('SAC Training Losses')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 7. Topology metrics
        ax = axes[2, 0]
        ax.plot(episodes, [m.clustering_coeff for m in self.history], 'teal', label='Clustering')
        ax.axhline(y=0.45, color='teal', linestyle=':', alpha=0.5, label='Target C')
        ax2 = ax.twinx()
        ax2.plot(episodes, [m.avg_path_length for m in self.history], 'orange', label='Path Length')
        ax2.axhline(y=3.5, color='orange', linestyle=':', alpha=0.5, label='Target L')
        ax.set_ylabel('Clustering Coeff')
        ax2.set_ylabel('Avg Path Length')
        ax.set_title('Small-World Metrics')
        ax.legend(loc='upper left', fontsize=7)
        ax2.legend(loc='upper right', fontsize=7)
        ax.grid(True, alpha=0.3)

        # 8. Battery and failures
        ax = axes[2, 1]
        ax.plot(episodes, [m.avg_battery_remaining for m in self.history], 'green', label='Avg Battery %')
        ax2 = ax.twinx()
        ax2.plot(episodes, [m.num_jammed for m in self.history], 'r--', label='Jammed', alpha=0.7)
        ax2.plot(episodes, [m.drones_depleted for m in self.history], 'k--', label='Depleted', alpha=0.7)
        ax.set_ylabel('Battery %')
        ax2.set_ylabel('Count')
        ax.set_title('Battery & Failures')
        ax.legend(loc='upper left', fontsize=7)
        ax2.legend(loc='upper right', fontsize=7)
        ax.grid(True, alpha=0.3)

        # 9. Average reward
        ax = axes[2, 2]
        ax.plot(episodes, [m.avg_reward for m in self.history], 'darkblue', linewidth=2)
        ax.set_ylabel('Avg Reward')
        ax.set_xlabel('Episode')
        ax.set_title('SAC Average Reward')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path is None:
            save_path = os.path.join(self.log_dir, 'training_curves.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return save_path

    def plot_comparison(self, save_path: str = None):
        """Generate comparison plots: HSW-SF vs baselines."""
        if not self.history or not self.baseline_histories:
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('HSW-SF vs Baselines Comparison', fontsize=16, fontweight='bold')

        metrics_to_compare = [
            ('avg_latency', 'Average Latency (s)', axes[0, 0], True),
            ('total_energy', 'Total Energy (mAh)', axes[0, 1], True),
            ('global_accuracy', 'Global Accuracy', axes[1, 0], False),
            ('vtop', 'Lyapunov V_top', axes[1, 1], True),
        ]

        colors = {'HSW-SF': '#1f77b4', 'Centralized FL': '#ff7f0e',
                  'SAC (no CLF)': '#2ca02c', 'Random': '#d62728'}

        for attr, ylabel, ax, lower_better in metrics_to_compare:
            # HSW-SF
            episodes = [m.episode for m in self.history]
            values = [getattr(m, attr) for m in self.history]
            ax.plot(episodes, values, '-', color=colors.get('HSW-SF', 'blue'),
                    label='HSW-SF', linewidth=2.5)

            # Baselines
            for name, hist in self.baseline_histories.items():
                ep = [m.episode for m in hist]
                vals = [getattr(m, attr) for m in hist]
                ax.plot(ep, vals, '--', color=colors.get(name, 'gray'),
                        label=name, linewidth=1.5)

            ax.set_ylabel(ylabel)
            ax.set_xlabel('Episode')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)

            # Add arrow showing better direction
            direction = '↓ better' if lower_better else '↑ better'
            ax.text(0.98, 0.98, direction, transform=ax.transAxes,
                    ha='right', va='top', fontsize=9, color='gray',
                    style='italic')

        plt.tight_layout()

        if save_path is None:
            save_path = os.path.join(self.log_dir, 'comparison.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return save_path


# Avoid circular import — threshold value used in plotting
cfg_CLF_VTOP_THRESHOLD = 0.1
