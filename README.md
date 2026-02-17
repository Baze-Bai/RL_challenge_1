# Deep RL Challenge: PPO on MiniGrid — Failure Mode Analysis & Mitigation

> **Task**: Train and evaluate a deep RL agent (PPO) in a stochastic, procedurally generated environment (MiniGrid). Identify a failure mode (**poor generalization**) and propose a mitigation strategy (**domain randomization**).

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Required Packages](#required-packages)
- [Project Structure](#project-structure)
- [Detailed Process Explanation](#detailed-process-explanation)
  - [Step 1: Environment Setup](#step-1-environment-setup-minigrid)
  - [Step 2: Training](#step-2-training-ppo-agents)
  - [Step 3: Evaluation](#step-3-evaluation--generalization-testing)
  - [Step 4: Failure Mode Analysis](#step-4-failure-mode-analysis)
  - [Step 5: Mitigation Strategy](#step-5-mitigation-strategy)
  - [Step 6: Visualization](#step-6-visualization)
- [Quick Start](#quick-start)
- [Full Execution Guide](#full-execution-guide)
- [Expected Results](#expected-results)
- [Failure Mode: Poor Generalization](#failure-mode-poor-generalization)
- [Mitigation: Domain Randomization](#mitigation-domain-randomization)
- [Configuration & Hyperparameters](#configuration--hyperparameters)

---

## Project Overview

This project demonstrates a complete deep reinforcement learning pipeline:

| Component | Choice |
|---|---|
| **Algorithm** | PPO (Proximal Policy Optimization) |
| **Environment** | MiniGrid (procedurally generated grid worlds) |
| **Failure Mode** | Poor Generalization (overfitting to fixed layouts) |
| **Mitigation** | Domain Randomization (diverse procedural seeds) |
| **Framework** | Stable-Baselines3 + Gymnasium |

### What This Project Does

1. **Trains two PPO agents** on MiniGrid-DoorKey-6x6:
   - **Baseline Agent**: Trained on a single fixed seed (memorizes one layout)
   - **Mitigated Agent**: Trained with domain randomization (sees diverse layouts)

2. **Evaluates both agents** across:
   - In-distribution environments (same as training)
   - Unseen procedural layouts (generalization test)
   - Harder environments (cross-environment transfer)
   - Out-of-distribution environments (completely different task)

3. **Analyzes the failure mode** with statistical comparisons and variance analysis

4. **Generates visualizations** including bar charts, line plots, violin plots, and radar charts

---

## Required Packages

| Package | Version | Purpose |
|---|---|---|
| `stable-baselines3` | ≥ 2.3.0 | PPO implementation, training utilities, vectorized environments |
| `gymnasium` | ≥ 0.29.0 | Standard RL environment interface (successor to OpenAI Gym) |
| `minigrid` | ≥ 2.3.1 | Procedurally generated grid-world environments |
| `torch` | ≥ 2.0.0 | PyTorch deep learning backend (neural network for policy/value) |
| `matplotlib` | ≥ 3.7.0 | Plotting training curves, bar charts, radar charts |
| `seaborn` | ≥ 0.13.0 | Statistical visualization (violin plots, heatmaps) |
| `numpy` | ≥ 1.24.0 | Numerical computation, array operations |
| `pandas` | ≥ 2.0.0 | Data analysis, CSV export |
| `tensorboard` | ≥ 2.14.0 | Real-time training metric logging |
| `tqdm` | ≥ 4.65.0 | Progress bars during training and evaluation |
| `shimmy` | ≥ 1.3.0 | Compatibility shim between Gymnasium versions |
| `Pillow` | ≥ 10.0.0 | Image processing for MiniGrid renderings |
| `imageio` | ≥ 2.31.0 | GIF generation for agent behavior visualization |

### Why Each Package?

- **stable-baselines3**: Provides a well-tested, high-quality PPO implementation. Handles vectorized environments, callbacks, logging, and model serialization out-of-the-box.
- **gymnasium**: The standard API for RL environments. MiniGrid uses this interface.
- **minigrid**: A suite of goal-oriented, partially observable, procedurally generated grid-world environments. Perfect for studying generalization because each seed produces a different layout.
- **torch**: The neural network backend. SB3 uses PyTorch to implement the policy (actor) and value (critic) networks.
- **matplotlib + seaborn**: For creating publication-quality comparison plots that clearly show the generalization gap.
- **tensorboard**: For monitoring training progress in real-time (loss, reward, entropy).

---

## Project Structure

```
RL_Challenge_1/
├── README.md                # This file
├── requirements.txt         # Python dependencies
├── config.py                # All hyperparameters & configuration
├── env_wrappers.py          # Custom MiniGrid environment wrappers
├── train.py                 # Training script (baseline + mitigated agents)
├── evaluate.py              # Evaluation across multiple environments
├── failure_analysis.py      # Failure mode analysis & report generation
├── visualize.py             # Plot generation
├── run_all.py               # Master orchestrator (runs everything)
├── models/                  # Saved model checkpoints (auto-created)
│   ├── baseline_fixed_seed/
│   └── mitigated_domain_rand/
├── results/                 # Evaluation results & reports (auto-created)
│   ├── evaluation_results.json
│   ├── evaluation_summary.csv
│   ├── failure_analysis_report.txt
│   └── failure_analysis_data.json
├── figures/                 # Generated plots (auto-created)
│   ├── generalization_gap.png
│   ├── per_seed_performance.png
│   ├── reward_distribution.png
│   ├── cross_environment.png
│   └── capability_radar.png
└── logs/                    # Training logs & TensorBoard (auto-created)
    └── tensorboard/
```

---

## Detailed Process Explanation

### Step 1: Environment Setup (MiniGrid)

**MiniGrid** is a family of lightweight, fast, procedurally generated 2D grid-world environments. We use `MiniGrid-DoorKey-6x6-v0`:

```
┌──────────────┐
│ . . . │ . G  │
│ . . . D . .  │
│ . . . │ . .  │
│ A . K │ . .  │
└──────────────┘
A = Agent, K = Key, D = Door, G = Goal
```

**Key properties:**
- **Procedural generation**: Each seed creates a different layout (key/door/goal positions change)
- **Partial observability**: Agent only sees a 7×7 tile window in front of it
- **Sparse reward**: +1 (minus time penalty) only when reaching the goal
- **Stochastic**: Different seeds = different challenges

**Environment wrappers** (`env_wrappers.py`):
1. `ImgObsWrapper` — Extracts the image observation from MiniGrid's dict obs
2. `FlatObsWrapper` — Flattens the 7×7×3 image into a 147-dimensional vector
3. `FixedSeedWrapper` — Forces the same seed every episode (for baseline overfitting)
4. `DomainRandomizationWrapper` — Randomizes seeds every episode (mitigation)
5. `RewardShapingWrapper` — Adds step penalties and pickup bonuses

### Step 2: Training PPO Agents

We train two agents using **Proximal Policy Optimization (PPO)**:

#### PPO Algorithm Overview
PPO is a policy-gradient method that:
1. Collects rollouts by running the current policy in the environment
2. Computes advantages using Generalized Advantage Estimation (GAE)
3. Updates the policy by maximizing a clipped surrogate objective
4. Clips the probability ratio to prevent destructively large updates

```
L^CLIP(θ) = E[ min(r_t(θ) · A_t, clip(r_t(θ), 1-ε, 1+ε) · A_t) ]
```

#### Agent Configurations

| Parameter | Baseline | Mitigated |
|---|---|---|
| Training Seeds | Fixed (42) | Random (new each episode) |
| Total Timesteps | 300,000 | 500,000 |
| Learning Rate | 3×10⁻⁴ | 2.5×10⁻⁴ |
| Entropy Coefficient | 0.01 | 0.05 |
| Clip Range | 0.2 | 0.15 |
| Parallel Envs | 8 | 8 |

**Why different hyperparameters?**
- Higher **entropy coefficient** (0.05) prevents the mitigated agent from converging too quickly to a narrow policy, encouraging exploration across diverse layouts.
- Lower **learning rate** (2.5e-4) ensures more stable learning across varied environments.
- Tighter **clip range** (0.15) prevents large policy updates that could be catastrophic when transitioning between very different layouts.
- More **timesteps** (500K) because learning from diverse environments takes longer.

### Step 3: Evaluation & Generalization Testing

Both agents are tested across four scenarios:

1. **In-Distribution**: The exact seed used during training (tests memorization)
2. **Generalization**: 20 unseen random seeds of the same environment (tests transfer)
3. **Cross-Environment**: `MiniGrid-DoorKey-8x8-v0` — harder version (tests scaling)
4. **Out-of-Distribution**: `MiniGrid-MultiRoom-N4-S5-v0` — completely different task

**Metrics collected:**
- Mean / std / min / max reward
- Success rate (% of episodes reaching the goal)
- Episode length (efficiency)
- Variance across seeds (consistency)

### Step 4: Failure Mode Analysis

The **failure mode** is **Poor Generalization**:

> The baseline agent achieves high performance on its training layout but fails on unseen layouts because it memorized spatial relationships specific to one seed rather than learning general navigation strategies.

**Evidence:**
- Large **generalization gap**: High in-distribution reward, low generalization reward
- High **reward variance** across seeds: Inconsistent behavior
- Many seeds with **0% success rate**: Complete failure on certain layouts
- Poor **cross-environment** performance: Cannot transfer to different grid sizes

**Root cause:**
- Training on a single fixed layout allows the policy network to encode position-specific features
- No incentive to learn generalizable representations like "find key → open door → reach goal"
- Equivalent to overfitting in supervised learning — the model memorizes rather than learns

### Step 5: Mitigation Strategy

**Domain Randomization** addresses poor generalization by:

1. **Randomizing the environment seed** on every episode reset
   - Each reset produces a different room layout
   - Agent cannot memorize any single configuration

2. **Increasing entropy coefficient** (0.01 → 0.05)
   - Maintains action diversity during training
   - Prevents premature convergence to a narrow strategy

3. **Extending training duration** (300K → 500K steps)
   - More samples needed to learn from diverse environments
   - Allows the policy to converge to a robust solution

4. **Adjusting learning dynamics**
   - Lower LR for stability across varied layouts
   - Tighter clipping for safer policy updates

**Why it works:**
- Acts as implicit regularization (like data augmentation in supervised learning)
- Forces the network to learn task-level features rather than layout-specific features
- The policy must learn: "navigate to objects" rather than "go left 3 steps then up 2"

### Step 6: Visualization

Five publication-quality plots are generated:

1. **Generalization Gap Bar Chart** — Side-by-side comparison of in-dist vs. generalization performance
2. **Per-Seed Performance Lines** — Reward/success for each evaluation seed
3. **Reward Distribution Violins** — Full distribution of episode rewards
4. **Cross-Environment Bars** — Performance across different MiniGrid environments
5. **Capability Radar Chart** — Multi-dimensional comparison of agent strengths

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline (training + evaluation + analysis + plots)
python run_all.py

# Or run in quick mode (fewer timesteps, for testing)
python run_all.py --quick
```

---

## Full Execution Guide

### Option A: Run Everything at Once

```bash
pip install -r requirements.txt
python run_all.py
```

This will:
- Train both agents (~10-30 min depending on hardware)
- Evaluate across all environments (~5 min)
- Generate the failure analysis report
- Create all visualization plots

### Option B: Run Steps Individually

```bash
# Step 1: Train baseline agent
python train.py --agent baseline

# Step 2: Train mitigated agent
python train.py --agent mitigated

# Step 3: Evaluate both
python evaluate.py --agent both

# Step 4: Generate failure analysis
python failure_analysis.py

# Step 5: Generate plots
python visualize.py
```

### Option C: Skip Training (Use Existing Models)

```bash
python run_all.py --skip-train
```

### Monitoring Training (TensorBoard)

```bash
tensorboard --logdir logs/tensorboard
```

Then open http://localhost:6006 in your browser.

---

## Expected Results

### Baseline Agent (Fixed Seed)
- **In-distribution**: High reward and success rate (~80-100%)
- **Generalization**: Significant drop in performance (~20-50% success)
- **Cross-environment**: Very poor performance (~0-20% success)
- **High variance**: Performance varies wildly across seeds

### Mitigated Agent (Domain Randomization)
- **In-distribution**: Moderate reward (lower peak than baseline)
- **Generalization**: Similar or better than in-distribution (~50-80% success)
- **Cross-environment**: Better transfer (~20-50% success)
- **Low variance**: Consistent performance across seeds

### Key Insight
The baseline may outperform the mitigated agent on its training seed, but the mitigated agent dramatically outperforms on unseen layouts — demonstrating the **generalization vs. specialization trade-off** in deep RL.

---

## Failure Mode: Poor Generalization

### Description
Poor generalization occurs when an RL agent learns a policy that is highly specific to the particular environment configurations seen during training, failing to transfer to novel configurations.

### Why It Matters
- **Safety-critical applications**: Self-driving cars must handle unseen road conditions
- **Robotics**: Manipulation policies must work with new objects
- **Game AI**: Agents should handle procedurally generated content
- **Real-world deployment**: Training ≠ deployment distribution

### How We Demonstrate It
1. Train on **one fixed seed** → agent memorizes the layout
2. Test on **unseen seeds** → agent fails because layout is different
3. Measure the **generalization gap** → quantifies the failure

---

## Mitigation: Domain Randomization

### Core Idea
Expose the agent to maximum environment diversity during training so it cannot rely on any single configuration.

### Implementation Details
- New random seed on every `env.reset()` call
- 8 parallel environments, each with independent randomization
- Higher entropy coefficient to maintain exploration
- Extended training for sufficient sample coverage

### Trade-offs
| Advantage | Disadvantage |
|---|---|
| Better generalization | Slower convergence |
| Lower variance | Lower peak performance |
| Robust to new layouts | More compute required |
| Learns transferable features | May underfit easy layouts |

### Alternative Approaches (Not Implemented)
- **Curriculum learning**: Gradually increase environment difficulty
- **Meta-learning** (MAML, RL²): Learn to adapt quickly to new environments
- **Regularization**: L2 weight decay, dropout in policy network
- **Test-time adaptation**: Fine-tune on new layouts during evaluation

---

## Configuration & Hyperparameters

All configuration is centralized in `config.py`. Key settings:

```python
# Environment
ENV_TRAIN = "MiniGrid-DoorKey-6x6-v0"    # Training environment
ENV_HARD  = "MiniGrid-DoorKey-8x8-v0"    # Harder test environment

# Training
TOTAL_TIMESTEPS_BASELINE = 300_000        # Baseline training steps
TOTAL_TIMESTEPS_MITIGATED = 500_000       # Mitigated training steps
N_ENVS = 8                                # Parallel environments

# PPO Hyperparameters
PPO_PARAMS = {
    "learning_rate": 3e-4,
    "n_steps": 128,
    "batch_size": 64,
    "n_epochs": 4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.01,
}

# Evaluation
EVAL_EPISODES = 50                        # Episodes per evaluation
N_EVAL_SEEDS = 20                         # Random seeds for generalization
```

To modify any setting, edit `config.py` before running the pipeline.

---

## License

This project is for educational and research purposes.

