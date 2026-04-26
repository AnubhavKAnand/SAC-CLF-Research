"""
Physical layer models: channel, jamming, and mobility.
"""
import numpy as np
from typing import List, Tuple
import config as cfg


class ChannelModel:
    """Distance-based channel model with SINR computation."""

    def __init__(self):
        self.noise_power_w = 10 ** (cfg.NOISE_POWER_DBM / 10) * 1e-3

    def compute_path_loss_db(self, distance: float) -> float:
        """Free-space path loss with exponent."""
        if distance < 1.0:
            distance = 1.0
        # Simplified: PL = 20*log10(d) + 20*log10(f) + constant
        pl = 10 * cfg.PATH_LOSS_EXPONENT * np.log10(distance) + 20 * np.log10(cfg.CARRIER_FREQ_GHZ) + 32.4
        return pl

    def compute_sinr(self, tx_power_dbm: float, distance: float,
                     jamming_power_dbm: float = -200.0) -> float:
        """Compute SINR in dB."""
        path_loss = self.compute_path_loss_db(distance)
        rx_power_dbm = tx_power_dbm - path_loss

        # Convert to linear for addition
        rx_power_w = 10 ** (rx_power_dbm / 10) * 1e-3
        jam_power_w = 10 ** (jamming_power_dbm / 10) * 1e-3

        sinr_linear = rx_power_w / (self.noise_power_w + jam_power_w)
        sinr_db = 10 * np.log10(max(sinr_linear, 1e-10))
        return sinr_db

    def compute_data_rate_mbps(self, sinr_db: float, bandwidth_mhz: float = 20.0) -> float:
        """Shannon capacity in Mbps."""
        sinr_linear = 10 ** (sinr_db / 10)
        sinr_linear = max(sinr_linear, 0.001)
        rate = bandwidth_mhz * np.log2(1 + sinr_linear)
        return rate

    def compute_transmission_time(self, data_bytes: int, sinr_db: float) -> float:
        """Time in seconds to transmit data."""
        rate_mbps = self.compute_data_rate_mbps(sinr_db)
        rate_bytes_per_sec = rate_mbps * 1e6 / 8
        return data_bytes / max(rate_bytes_per_sec, 1.0)

    def compute_transmission_energy(self, tx_power_dbm: float,
                                    duration_sec: float) -> float:
        """Energy in mAh for transmission."""
        tx_power_w = 10 ** (tx_power_dbm / 10) * 1e-3
        energy_joules = tx_power_w * duration_sec
        energy_mah = energy_joules / (3.7 * 3.6)
        return energy_mah


class JammingModel:
    """Stochastic jamming model that affects random drones each round.
    Intensity varies per episode — some calm, some brutal."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.active_jams = {}  # drone_id -> remaining_rounds
        self.episode_intensity = 1.0  # multiplier, set per episode

    def set_episode_intensity(self):
        """Randomize jamming intensity for this episode."""
        self.episode_intensity = self.rng.uniform(
            cfg.JAMMING_EPISODE_INTENSITY_MIN,
            cfg.JAMMING_EPISODE_INTENSITY_MAX
        )

    def step(self, round_num: int, max_rounds: int, num_drones: int) -> List[int]:
        """
        Generate jamming events for this round.
        Probability ramps up over the episode, scaled by episode intensity.
        Returns list of newly jammed drone IDs.
        """
        # Ramp jamming probability, scaled by episode intensity
        progress = round_num / max(max_rounds, 1)
        base_prob = cfg.JAMMING_PROB_MIN + (cfg.JAMMING_PROB_MAX - cfg.JAMMING_PROB_MIN) * progress
        jam_prob = min(base_prob * self.episode_intensity, 0.5)  # cap at 50%

        newly_jammed = []

        # Check each drone
        for i in range(num_drones):
            if i not in self.active_jams and self.rng.random() < jam_prob:
                duration = self.rng.integers(
                    cfg.JAMMING_DURATION_ROUNDS[0],
                    cfg.JAMMING_DURATION_ROUNDS[1] + 1
                )
                self.active_jams[i] = duration
                newly_jammed.append(i)

        # Decrement existing jams
        expired = []
        for drone_id in self.active_jams:
            self.active_jams[drone_id] -= 1
            if self.active_jams[drone_id] <= 0:
                expired.append(drone_id)

        for drone_id in expired:
            del self.active_jams[drone_id]

        return newly_jammed

    def is_jammed(self, drone_id: int) -> bool:
        return drone_id in self.active_jams

    def get_jam_sinr_reduction(self, drone_id: int) -> float:
        """How much SINR is reduced for jammed drone."""
        if drone_id in self.active_jams:
            return cfg.JAMMING_SINR_REDUCTION_DB
        return 0.0

    def reset(self):
        self.active_jams = {}
        self.set_episode_intensity()


class MobilityModel:
    """
    Group mobility with individual random perturbation.
    Clusters drift together, drones jitter within clusters.
    """

    def __init__(self, positions: np.ndarray, cluster_assignments: np.ndarray,
                 rng: np.random.Generator):
        self.rng = rng
        self.N = len(positions)
        self.cluster_assignments = cluster_assignments
        self.num_clusters = len(np.unique(cluster_assignments))

        # Each cluster has a drift velocity
        self.cluster_velocities = self.rng.normal(0, cfg.MOBILITY_SPEED_MPS * 0.3,
                                                   size=(self.num_clusters, 2))

        # Individual velocities
        self.drone_velocities = np.zeros((self.N, 2))

    def step(self, positions: np.ndarray, dt: float = 1.0) -> np.ndarray:
        """
        Update positions for one time step.
        Returns new positions (clipped to area).
        """
        new_positions = positions.copy()

        # Slowly change cluster drift direction
        self.cluster_velocities += self.rng.normal(0, 0.5, size=self.cluster_velocities.shape)
        speed = np.linalg.norm(self.cluster_velocities, axis=1, keepdims=True)
        max_speed = cfg.MOBILITY_SPEED_MPS * 0.5
        self.cluster_velocities = np.where(
            speed > max_speed,
            self.cluster_velocities * max_speed / speed,
            self.cluster_velocities
        )

        for i in range(self.N):
            c = self.cluster_assignments[i]

            # Group component
            group_vel = self.cluster_velocities[c] * cfg.MOBILITY_GROUP_COHESION

            # Random component
            rand_vel = self.rng.normal(0, cfg.MOBILITY_SPEED_MPS * cfg.MOBILITY_RANDOM_COMPONENT, size=2)

            # Combined
            velocity = group_vel + rand_vel

            # Cluster cohesion: pull toward cluster centroid
            cluster_members = np.where(self.cluster_assignments == c)[0]
            centroid = positions[cluster_members].mean(axis=0)
            to_centroid = centroid - positions[i]
            dist_to_centroid = np.linalg.norm(to_centroid)

            if dist_to_centroid > 100:  # if too far from cluster
                velocity += 0.3 * to_centroid / max(dist_to_centroid, 1)

            new_positions[i] += velocity * dt

        # Clip to area
        new_positions = np.clip(new_positions, 0, cfg.AREA_SIZE)

        return new_positions

    def update_clusters(self, cluster_assignments: np.ndarray):
        """Update cluster assignments (called after graph re-clustering)."""
        self.cluster_assignments = cluster_assignments
        new_num = len(np.unique(cluster_assignments))
        if new_num != self.num_clusters:
            self.num_clusters = new_num
            self.cluster_velocities = self.rng.normal(0, cfg.MOBILITY_SPEED_MPS * 0.3,
                                                       size=(self.num_clusters, 2))