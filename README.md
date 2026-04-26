# HSW-SF: Hierarchical Small-World SplitFed Simulation

Robust Federated Deep Reinforcement Learning for Massive UAV Swarms via Hierarchical Small-World SplitFed Architecture.

## Architecture

```
main.py              — Simulation runner (episode loop, orchestration)
config.py            — All hyperparameters in one place
drone.py             — DroneNode class (heterogeneous specs, battery, queue)
topology.py          — SmallWorldGraph (NetworkX, clustering, rewiring, Vtop)
physical_models.py   — ChannelModel (SINR), JammingModel, MobilityModel
splitfed.py          — SplitFedManager (MobileNet split, student KD, chain routing)
sac_clf.py           — SACCLFAgent (hybrid actor, twin critics, CLF gatekeeper)
data_loader.py       — EuroSAT loader with non-IID Dirichlet partitioning
metrics.py           — MetricsTracker (per-episode logging, 9-panel plots)
```

## Quick Start

### Install dependencies
```bash
pip install torch torchvision gymnasium networkx matplotlib numpy scikit-learn
```

### Run with synthetic data (fast test)
```bash
python main.py --episodes 10 --synthetic --device cpu
```

### Run with EuroSAT (full simulation)
```bash
python main.py --episodes 80 --device cuda
```

### Key config knobs (edit config.py)
- `NUM_DRONES`: 100 (default), scale down for testing
- `NUM_CLUSTERS`: 4 small-world clusters
- `MAX_ROUNDS_PER_EPISODE`: 50 SplitFed rounds per episode
- `NUM_EPISODES`: 80-100 for full training

## Episode Flow

1. **Reset**: All drones get fresh battery, positions, graph topology
2. **Per round** (many rounds per episode):
   - Jamming events (stochastic, ramps over episode)
   - Mobility update (group drift + individual jitter)
   - Dead node rewiring (Lyapunov-constrained)
   - **For each drone**:
     - SAC agent observes state: [battery, queue, channel, Vtop, jammed, compute]
     - CLF gatekeeper masks unsafe targets
     - Agent selects: (Ptx, target, Lcut)
     - SplitFed executes: client forward → chain offload → server forward
     - Gradients reverse exact chain path
     - Knowledge distillation to student model
     - If jammed/depleted: fallback to student model
   - SAC updates from replay buffer
3. **Episode ends** at convergence or max rounds
4. Federated weight aggregation, evaluate global accuracy

## Offloading Chain

```
Drone A (layers 1→Lcut_A)
    ↓ smashed data
Drone B (layers Lcut_A→Lcut_B)    ← cascading, B has same 3 options
    ↓ smashed data
Base Station (layers Lcut_B→Output)
    ↓ gradients (reverse exact path)
Drone B ← gradient update
    ↓ gradients
Drone A ← gradient update + soft labels → student KD
```

## Output

- `logs/training_curves.png` — 9-panel training progress
- `logs/comparison.png` — HSW-SF vs baselines
- `logs/metrics.json` — Full metrics history
- `checkpoints/sac_epN.pt` — Agent checkpoints

## Hardware Requirements

- **GPU recommended**: RTX A4000 or better for 100 drones
- **CPU fallback**: Works but slow (~15-20s per episode at 10 drones)
- Full 100-drone, 80-episode run: ~1-2 days on RTX A4000

## What This Proves

The SAC-CLF agent with adaptive Lyapunov constraints + Small-World SplitFed:
1. **Reduces latency** — shortcut links reduce hop count
2. **Reduces energy** — dynamic Lcut adapts to channel conditions
3. **Maintains stability** — CLF gatekeeper prevents topology fragmentation
4. **Handles jamming** — adaptive η(t) tightens constraints under attack
5. **Graceful degradation** — student fallback eliminates communication when needed
