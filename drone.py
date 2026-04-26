"""
Drone node with heterogeneous hardware, battery model, queue, and mobility.
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class DroneNode:
    """Single drone in the swarm."""
    drone_id: int
    drone_class: dict                     # from config.DRONE_CLASSES
    position: np.ndarray                  # [x, y] in meters
    cluster_id: int = 0                   # which small-world cluster

    # Hardware specs (derived from drone_class)
    compute_factor: float = 0.0
    battery_max: float = 0.0
    energy_per_flop: float = 0.0
    gpu_mem: int = 0

    # Dynamic state
    battery_current: float = 0.0
    queue_length: int = 0                 # pending offload tasks
    max_queue: int = 5
    is_jammed: bool = False
    jam_remaining_rounds: int = 0
    is_alive: bool = True

    # Offloading state
    current_target: Optional[int] = None  # last offload target (drone_id or -1 for BS)
    offload_chain: List[int] = field(default_factory=list)  # chain path for this round

    # Learning state
    local_loss: float = float('inf')
    student_loss: float = float('inf')
    rounds_completed: int = 0
    using_student: bool = False           # fallback mode

    # RTT tracking for dead node detection
    rtt_history: List[float] = field(default_factory=list)
    rtt_mean: float = 0.05               # initial 50ms
    rtt_std: float = 0.01

    # Velocity for mobility
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def __post_init__(self):
        self.compute_factor = self.drone_class["compute_factor"]
        self.battery_max = self.drone_class["battery"]
        self.battery_current = self.battery_max
        self.energy_per_flop = self.drone_class["energy_per_flop"]
        self.gpu_mem = self.drone_class["gpu_mem"]

    @property
    def battery_fraction(self) -> float:
        return self.battery_current / self.battery_max

    def drain_battery(self, amount_mah: float):
        """Drain battery, mark dead if depleted."""
        self.battery_current = max(0.0, self.battery_current - amount_mah)
        if self.battery_current <= 0:
            self.is_alive = False

    def compute_time(self, flops: float) -> float:
        """Time in seconds to compute given FLOPs."""
        # Base speed: 1 GFLOP/s, scaled by compute_factor
        base_speed = 1e9 * self.compute_factor
        return flops / base_speed

    def compute_energy(self, flops: float) -> float:
        """Energy in mAh to compute given FLOPs."""
        # energy_per_flop is in nJ, convert to mAh
        # 1 mAh at 3.7V = 13320 mJ = 13.32 J
        energy_joules = flops * self.energy_per_flop * 1e-9
        energy_mah = energy_joules / (3.7 * 3.6)  # 3.7V nominal, 3.6 J per mAh
        return energy_mah

    def update_rtt(self, rtt: float):
        """Update RTT statistics for dead node detection."""
        self.rtt_history.append(rtt)
        if len(self.rtt_history) > 20:
            self.rtt_history = self.rtt_history[-20:]
        self.rtt_mean = np.mean(self.rtt_history)
        self.rtt_std = np.std(self.rtt_history) + 1e-6

    def get_timeout_threshold(self, sigma_mult: float = 4.0) -> float:
        """Adaptive timeout: τ = μ_RTT + k·σ_RTT (Eq. 12)."""
        return self.rtt_mean + sigma_mult * self.rtt_std

    def can_accept_offload(self) -> bool:
        """Can this drone accept a task from another drone?"""
        return (self.is_alive and
                not self.is_jammed and
                self.queue_length < self.max_queue and
                self.battery_fraction > 0.15)

    def reset(self):
        """Reset dynamic state for new episode."""
        self.battery_current = self.battery_max
        self.queue_length = 0
        self.is_jammed = False
        self.jam_remaining_rounds = 0
        self.is_alive = True
        self.current_target = None
        self.offload_chain = []
        self.local_loss = float('inf')
        self.student_loss = float('inf')
        self.rounds_completed = 0
        self.using_student = False
        self.rtt_history = []
        self.rtt_mean = 0.05
        self.rtt_std = 0.01
