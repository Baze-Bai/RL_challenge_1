#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
config.py — Centralized Configuration for the Deep RL Challenge Project
========================================================================

This module defines **all** tunable hyperparameters, file paths, and
environment identifiers used throughout the project.  By keeping every
constant in one place we ensure:

  * Reproducibility — a single file fully describes every experiment.
  * Convenience     — change one value here instead of hunting across files.
  * Clarity         — reviewers can quickly audit the experimental setup.

Sections
--------
1. Project Paths
2. Environment Settings (MiniGrid IDs)
3. Training Hyperparameters (PPO — baseline & mitigated)
4. Evaluation Settings
5. Wrapper Settings
6. Visualization Settings
"""

from __future__ import annotations

import os
from typing import Dict, List, Any

# ============================================================
# 1. Project Paths
# ============================================================
# All output directories are created automatically on import so that
# downstream scripts never need to worry about missing folders.

PROJECT_ROOT: str = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR: str = os.path.join(PROJECT_ROOT, "models")     # Saved model checkpoints
LOGS_DIR: str = os.path.join(PROJECT_ROOT, "logs")          # Training logs & TensorBoard
RESULTS_DIR: str = os.path.join(PROJECT_ROOT, "results")    # Evaluation JSON / CSV / reports
FIGURES_DIR: str = os.path.join(PROJECT_ROOT, "figures")    # Generated plot images

for _dir in [MODELS_DIR, LOGS_DIR, RESULTS_DIR, FIGURES_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ============================================================
# 2. Environment Settings
# ============================================================
# MiniGrid provides procedurally generated grid-world environments.
# Each random seed produces a unique room layout (key, door, goal
# positions all change), making it ideal for studying generalization.
#
# We use four environments of increasing difficulty:
#   ┌───────────────────────────────────┬────────────┬──────────────────────┐
#   │ Environment ID                    │ Difficulty │ Purpose              │
#   ├───────────────────────────────────┼────────────┼──────────────────────┤
#   │ MiniGrid-DoorKey-5x5-v0          │ Easy       │ Sanity check         │
#   │ MiniGrid-DoorKey-6x6-v0          │ Medium     │ Primary training     │
#   │ MiniGrid-DoorKey-8x8-v0          │ Hard       │ Cross-env transfer   │
#   │ MiniGrid-MultiRoom-N4-S5-v0      │ Different  │ Out-of-distribution  │
#   └───────────────────────────────────┴────────────┴──────────────────────┘

ENV_TRAIN: str = "MiniGrid-DoorKey-6x6-v0"       # Primary training environment
ENV_EASY: str = "MiniGrid-DoorKey-5x5-v0"        # Easy test (sanity check)
ENV_HARD: str = "MiniGrid-DoorKey-8x8-v0"        # Hard test (generalization)
ENV_OOD: str = "MiniGrid-MultiRoom-N4-S5-v0"     # Out-of-distribution test

# ============================================================
# 3. Training Hyperparameters (PPO)
# ============================================================
# We train two agents with deliberately different setups to isolate
# the effect of training-distribution diversity on generalization.

TOTAL_TIMESTEPS_BASELINE: int = 300_000    # Baseline: fewer steps, fixed seed
TOTAL_TIMESTEPS_MITIGATED: int = 500_000   # Mitigated: more steps, random seeds
N_ENVS: int = 8                            # Parallel sub-process environments

# --- Baseline PPO hyperparameters ---
# Standard settings; low entropy allows rapid convergence on one layout.
PPO_PARAMS: Dict[str, Any] = {
    "learning_rate": 3e-4,       # Adam optimizer learning rate
    "n_steps": 128,              # Rollout length per env before each update
    "batch_size": 64,            # Mini-batch size for SGD
    "n_epochs": 4,               # Epochs per PPO update
    "gamma": 0.99,               # Discount factor (long-horizon)
    "gae_lambda": 0.95,          # GAE λ — bias-variance trade-off
    "clip_range": 0.2,           # PPO clipping parameter ε
    "ent_coef": 0.01,            # Entropy bonus (low → exploit quickly)
    "vf_coef": 0.5,              # Value-function loss weight
    "max_grad_norm": 0.5,        # Gradient clipping threshold
    "verbose": 1,                # Print training progress
}

# --- Mitigated PPO hyperparameters ---
# Three key differences from baseline (marked with ★):
#   ★ ent_coef  0.01 → 0.05   — 5× more exploration to avoid narrow policies
#   ★ lr        3e-4 → 2.5e-4 — slightly lower for stability across layouts
#   ★ clip      0.2  → 0.15   — tighter clipping prevents catastrophic updates
PPO_PARAMS_MITIGATED: Dict[str, Any] = {
    **PPO_PARAMS,
    "ent_coef": 0.05,            # ★ Higher entropy = broader exploration
    "learning_rate": 2.5e-4,     # ★ Lower LR = more stable across diverse envs
    "clip_range": 0.15,          # ★ Tighter clip = safer policy updates
}

# ============================================================
# 4. Evaluation Settings
# ============================================================

EVAL_EPISODES: int = 50                              # Episodes per evaluation round
N_EVAL_SEEDS: int = 20                               # Distinct seeds for generalization test
FIXED_SEEDS: List[int] = [42, 123, 256, 512, 1024]  # Reproducible reference seeds

# ============================================================
# 5. Wrapper Settings
# ============================================================

MAX_EPISODE_STEPS: int = 256   # Hard cap per episode (prevents infinite loops)

# ============================================================
# 6. Visualization Settings
# ============================================================

PLOT_DPI: int = 150                          # Resolution for saved figures
PLOT_STYLE: str = "seaborn-v0_8-whitegrid"   # Matplotlib style sheet
FIG_SIZE: tuple = (12, 6)                    # Default figure size (inches)
