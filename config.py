"""
HSW-SF Simulation Configuration
All hyperparameters in one place for easy tuning.
"""
import numpy as np

# ─────────────────────────────────────────────
# Swarm & Topology
# ─────────────────────────────────────────────
NUM_DRONES = 100
NUM_CLUSTERS = 4                # small-world clusters
K_NEIGHBORS = 6                 # k-regular ring before rewiring
REWIRING_PROB = 0.15            # Watts-Strogatz rewiring probability
COMM_RANGE = 250.0              # meters — max drone-to-drone link
AREA_SIZE = 1000.0              # meters — square deployment area

# Target small-world properties
# FIXED: Targets now match realistic graph metrics for 100 nodes
# Clustering will naturally be ~0.5-0.65, path length ~4-6
TARGET_CLUSTERING = 0.55        # was 0.45 — unreachable
TARGET_PATH_LENGTH = 5.0        # was 3.5 — unreachable for 100 nodes

# ─────────────────────────────────────────────
# Drone Heterogeneity — 10 classes
# ─────────────────────────────────────────────
DRONE_CLASSES = [
    # Class 0-2: Lightweight micro-drones (weak compute, small battery)
    {"name": "Micro-A",  "compute_factor": 0.3, "battery": 2000,  "energy_per_flop": 8.0,  "gpu_mem": 256},
    {"name": "Micro-B",  "compute_factor": 0.35,"battery": 2200,  "energy_per_flop": 7.5,  "gpu_mem": 256},
    {"name": "Micro-C",  "compute_factor": 0.4, "battery": 2500,  "energy_per_flop": 7.0,  "gpu_mem": 384},
    # Class 3-5: Mid-tier drones
    {"name": "Mid-A",    "compute_factor": 0.6, "battery": 4000,  "energy_per_flop": 5.0,  "gpu_mem": 512},
    {"name": "Mid-B",    "compute_factor": 0.7, "battery": 4500,  "energy_per_flop": 4.5,  "gpu_mem": 512},
    {"name": "Mid-C",    "compute_factor": 0.75,"battery": 5000,  "energy_per_flop": 4.0,  "gpu_mem": 768},
    # Class 6-8: Heavy drones (strong compute, big battery)
    {"name": "Heavy-A",  "compute_factor": 1.0, "battery": 7000,  "energy_per_flop": 3.0,  "gpu_mem": 1024},
    {"name": "Heavy-B",  "compute_factor": 1.1, "battery": 7500,  "energy_per_flop": 2.8,  "gpu_mem": 1024},
    {"name": "Heavy-C",  "compute_factor": 1.2, "battery": 8000,  "energy_per_flop": 2.5,  "gpu_mem": 1536},
    # Class 9: Edge compute drone (rare, powerful)
    {"name": "Edge",     "compute_factor": 1.5, "battery": 10000, "energy_per_flop": 2.0,  "gpu_mem": 2048},
]

# Distribution of classes across 100 drones (sums to 100)
DRONE_CLASS_DISTRIBUTION = [12, 10, 8, 12, 10, 8, 12, 10, 8, 10]

# ─────────────────────────────────────────────
# Base Station
# ─────────────────────────────────────────────
BS_POSITION = np.array([500.0, 500.0])
BS_COMPUTE_FACTOR = 20.0
BS_BANDWIDTH_MBPS = 100.0
BS_MAX_CONCURRENT = 15
BS_TX_POWER_DBM = 40.0

# ─────────────────────────────────────────────
# Channel & Communication
# ─────────────────────────────────────────────
PATH_LOSS_EXPONENT = 2.5
NOISE_POWER_DBM = -100.0
CARRIER_FREQ_GHZ = 2.4
DRONE_MAX_TX_POWER_DBM = 23.0

# ─────────────────────────────────────────────
# Jamming Model (stochastic)
# FIXED: Now varies per episode — some calm, some brutal
# ─────────────────────────────────────────────
JAMMING_PROB_MIN = 0.02
JAMMING_PROB_MAX = 0.15
JAMMING_SINR_REDUCTION_DB = 20.0
JAMMING_DURATION_ROUNDS = (1, 5)
# Per-episode variability
JAMMING_EPISODE_INTENSITY_MIN = 0.3   # calm episode multiplier
JAMMING_EPISODE_INTENSITY_MAX = 2.0   # brutal episode multiplier

# ─────────────────────────────────────────────
# Mobility
# ─────────────────────────────────────────────
MOBILITY_SPEED_MPS = 5.0
MOBILITY_GROUP_COHESION = 0.7
MOBILITY_RANDOM_COMPONENT = 0.3
POSITION_UPDATE_INTERVAL = 1

# ─────────────────────────────────────────────
# SplitFed Learning
# ─────────────────────────────────────────────
MODEL_NAME = "mobilenetv2_050"
NUM_CLASSES = 10
IMAGE_SIZE = 64
TOTAL_LAYERS = 19
MIN_CUT_LAYER = 2
MAX_CUT_LAYER = 15
LOCAL_EPOCHS_PER_ROUND = 2
LOCAL_BATCH_SIZE = 16
LEARNING_RATE = 0.001

# Smashed data sizes (approximate bytes) per cut layer
SMASHED_DATA_SIZES = {
    2: 524288,    # 512KB
    4: 262144,    # 256KB
    6: 131072,    # 128KB
    8: 65536,     # 64KB
    10: 32768,    # 32KB
    12: 16384,    # 16KB
    15: 8192,     # 8KB
}

# Student model
STUDENT_HIDDEN_DIM = 128
STUDENT_NUM_LAYERS = 3
KD_TEMPERATURE = 4.0
KD_ALPHA = 0.7

# ─────────────────────────────────────────────
# SAC-CLF Agent
# ─────────────────────────────────────────────
SAC_LEARNING_RATE = 3e-4
SAC_GAMMA = 0.99
SAC_TAU = 0.005
SAC_ALPHA_INIT = 0.2
SAC_BUFFER_SIZE = 50000
SAC_BATCH_SIZE = 256
SAC_HIDDEN_DIM = 256
SAC_NUM_HIDDEN = 2

# Reward weights (Eq. 3)
# FIXED: Increased latency penalty so agent balances energy AND latency
REWARD_W_LATENCY = 0.55           # was 0.4
REWARD_W_ENERGY = 0.30            # was 0.4
REWARD_ALPHA_ENTROPY = 0.15       # was 0.2

# ─────────────────────────────────────────────
# Lyapunov CLF Constraints
# ─────────────────────────────────────────────
CLF_ETA_BASE = 0.5
CLF_ETA_SCALE = 2.0
# FIXED: Threshold scaled to match realistic Vtop range
CLF_VTOP_THRESHOLD = 1.0          # was 0.1 — now meaningful

# Dampening (Eq. 10)
DAMPENING_BETA = 0.3

# Rewiring utility (Eq. 11)
REWIRING_ALPHA = 0.4
REWIRING_BETA = 0.4
REWIRING_GAMMA = 0.2

# Dead node detection (Eq. 12)
RTT_TIMEOUT_SIGMA_MULT = 4.0

# ─────────────────────────────────────────────
# Training Schedule
# ─────────────────────────────────────────────
NUM_EPISODES = 80
MAX_ROUNDS_PER_EPISODE = 50
CONVERGENCE_THRESHOLD = 0.005
WARMUP_EPISODES = 5               # random exploration before SAC learns

# ─────────────────────────────────────────────
# Compute Cost Model (FLOPs approximation)
# ─────────────────────────────────────────────
TOTAL_MODEL_FLOPS = 97_000_000
FLOPS_PER_LAYER_FRACTION = {
    i: 0.05 + 0.02 * (i / TOTAL_LAYERS) for i in range(1, TOTAL_LAYERS + 1)
}
_total = sum(FLOPS_PER_LAYER_FRACTION.values())
FLOPS_PER_LAYER_FRACTION = {k: v / _total for k, v in FLOPS_PER_LAYER_FRACTION.items()}

# ─────────────────────────────────────────────
# Battery Drain Model
# FIXED: Realistic drone power model
# Real drone: hovering ~100-300W, compute board ~5-30W, radio ~1-5W
# System power (compute+radio, excluding motors): ~10-40W
# At 3.7V: 10W = 2.7A → drains 2000mAh in ~44 min
# ─────────────────────────────────────────────
# System overhead per round (hovering, sensors, circuits)
BATTERY_DRAIN_SYSTEM_PER_ROUND = 5.0    # mAh per round
# Compute drain per forward pass of full model
BATTERY_DRAIN_COMPUTE_PER_PASS = 2.0    # mAh
# TX drain per MB transmitted (includes radio circuit power)
BATTERY_DRAIN_TX_PER_MB = 1.5           # mAh per MB
# RX drain per MB received (receiving also costs energy!)
BATTERY_DRAIN_RX_PER_MB = 0.8           # mAh per MB
# Idle radio listen
BATTERY_DRAIN_IDLE_PER_ROUND = 1.0      # mAh — was 0.1

# Thresholds
BATTERY_CRITICAL_THRESHOLD = 0.15       # below 15%, force student fallback
BATTERY_LOW_THRESHOLD = 0.30            # below 30%, prefer closer targets

# ─────────────────────────────────────────────
# Logging & Seeds
# ─────────────────────────────────────────────
SEED = 42
LOG_DIR = "logs"
CHECKPOINT_DIR = "checkpoints"
PLOT_EVERY = 5