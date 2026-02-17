#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train.py — PPO Training Script
================================

Trains **two** PPO agents on MiniGrid to demonstrate and mitigate the
*poor generalization* failure mode in deep RL:

  ┌──────────────────────────────────────────────────────────────────┐
  │  Agent 1 — Baseline (Fixed Seed)                                │
  │    • Same room layout every episode (seed = 42)                 │
  │    • Expected to memorize the layout → fails on unseen seeds    │
  ├──────────────────────────────────────────────────────────────────┤
  │  Agent 2 — Mitigated (Domain Randomization)                     │
  │    • New random layout every episode                            │
  │    • Must learn general strategy → robust on unseen seeds       │
  └──────────────────────────────────────────────────────────────────┘

Usage
-----
::

    python train.py                       # Train both agents
    python train.py --agent baseline      # Train baseline only
    python train.py --agent mitigated     # Train mitigated only
    python train.py --timesteps 50000     # Override total timesteps
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from config import (
    ENV_TRAIN,
    FIXED_SEEDS,
    LOGS_DIR,
    MODELS_DIR,
    N_ENVS,
    PPO_PARAMS,
    PPO_PARAMS_MITIGATED,
    TOTAL_TIMESTEPS_BASELINE,
    TOTAL_TIMESTEPS_MITIGATED,
)
from env_wrappers import make_env


# ====================================================================
# Helper: vectorized environment constructor
# ====================================================================

def create_vec_env(
    env_id: str,
    n_envs: int,
    fixed_seed: Optional[int] = None,
    use_domain_randomization: bool = False,
) -> VecMonitor:
    """Build a vectorized environment with *n_envs* parallel workers.

    Each worker runs in its own sub-process (``SubprocVecEnv``), which
    exploits multi-core CPUs to collect rollout data in parallel.
    ``VecMonitor`` is layered on top to automatically log per-episode
    reward and length statistics.

    Parameters
    ----------
    env_id : str
        Gymnasium environment ID.
    n_envs : int
        Number of parallel environment instances.
    fixed_seed : int or None
        If set, every worker resets with this seed (overfitting mode).
    use_domain_randomization : bool
        If True, each worker randomizes its seed on every reset.

    Returns
    -------
    VecMonitor
        Monitored vectorized environment ready for training.
    """
    env_fns = [
        make_env(
            env_id,
            fixed_seed=fixed_seed,
            use_reward_shaping=True,
            use_domain_randomization=use_domain_randomization,
            rank=i,
        )
        for i in range(n_envs)
    ]
    vec_env = SubprocVecEnv(env_fns)
    vec_env = VecMonitor(vec_env)  # logs episode reward / length
    return vec_env


# ====================================================================
# Core training routine
# ====================================================================

def train_agent(
    agent_name: str,
    env_id: str,
    total_timesteps: int,
    ppo_params: Dict[str, Any],
    fixed_seed: Optional[int] = None,
    use_domain_randomization: bool = False,
) -> Tuple[PPO, Dict[str, Any]]:
    """Train a single PPO agent and persist the model + metadata.

    Parameters
    ----------
    agent_name : str
        Human-readable identifier (used for file names and logs).
    env_id : str
        MiniGrid environment ID.
    total_timesteps : int
        Total environment interactions for training.
    ppo_params : dict
        PPO hyperparameters forwarded to ``stable_baselines3.PPO``.
    fixed_seed : int or None
        Lock every episode to this seed (baseline / overfitting mode).
    use_domain_randomization : bool
        Randomize seed per episode (mitigation mode).

    Returns
    -------
    tuple[PPO, dict]
        The trained model and a metadata dictionary describing the run.
    """
    # ---- Banner ----
    print(f"\n{'=' * 60}")
    print(f"  Training: {agent_name}")
    print(f"  Environment: {env_id}")
    print(f"  Timesteps: {total_timesteps:,}")
    print(f"  Fixed Seed: {fixed_seed}")
    print(f"  Domain Randomization: {use_domain_randomization}")
    print(f"{'=' * 60}\n")

    # ---- Environments ----
    # Training env follows the requested seed strategy.
    train_env = create_vec_env(
        env_id,
        n_envs=N_ENVS,
        fixed_seed=fixed_seed,
        use_domain_randomization=use_domain_randomization,
    )
    # Evaluation env *always* uses domain randomization so that the
    # EvalCallback measures generalization performance fairly.
    eval_env = create_vec_env(env_id, n_envs=4, use_domain_randomization=True)

    # ---- Output directories ----
    model_save_path = os.path.join(MODELS_DIR, agent_name)
    log_path = os.path.join(LOGS_DIR, agent_name)
    os.makedirs(model_save_path, exist_ok=True)
    os.makedirs(log_path, exist_ok=True)

    # ---- Callbacks ----
    # EvalCallback: periodically evaluate on random seeds and save the
    # best model (by mean reward) to ``best_model.zip``.
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=model_save_path,
        log_path=log_path,
        eval_freq=max(total_timesteps // 20, 1000),  # ~20 evals total
        n_eval_episodes=10,
        deterministic=True,
        verbose=1,
    )
    # CheckpointCallback: save periodic snapshots for crash recovery.
    checkpoint_callback = CheckpointCallback(
        save_freq=max(total_timesteps // 5, 5000),  # ~5 checkpoints
        save_path=model_save_path,
        name_prefix=agent_name,
        verbose=0,
    )
    callbacks = CallbackList([eval_callback, checkpoint_callback])

    # ---- Model creation ----
    model = PPO(
        "MlpPolicy",                                        # 2-layer MLP (64, 64)
        train_env,
        tensorboard_log=os.path.join(LOGS_DIR, "tensorboard"),
        seed=42,                                             # RNG seed for reproducibility
        **ppo_params,
    )

    # ---- Training loop ----
    start_time = time.time()
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        tb_log_name=agent_name,
        progress_bar=True,
    )
    train_time = time.time() - start_time

    # ---- Save final model ----
    final_path = os.path.join(model_save_path, f"{agent_name}_final")
    model.save(final_path)
    print(f"\n  Model saved to: {final_path}")
    print(f"  Training time: {train_time:.1f}s")

    # ---- Persist metadata ----
    metadata: Dict[str, Any] = {
        "agent_name": agent_name,
        "env_id": env_id,
        "total_timesteps": total_timesteps,
        "ppo_params": {k: str(v) for k, v in ppo_params.items()},
        "fixed_seed": fixed_seed,
        "domain_randomization": use_domain_randomization,
        "train_time_seconds": round(train_time, 2),
        "model_path": final_path,
    }
    meta_path = os.path.join(model_save_path, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    # ---- Cleanup ----
    train_env.close()
    eval_env.close()

    return model, metadata


# ====================================================================
# CLI entry point
# ====================================================================

def main() -> None:
    """Parse arguments and launch training for the selected agent(s)."""
    parser = argparse.ArgumentParser(
        description="Train PPO agents on MiniGrid (baseline & mitigated).",
    )
    parser.add_argument(
        "--agent",
        choices=["baseline", "mitigated", "both"],
        default="both",
        help="Which agent(s) to train (default: both).",
    )
    parser.add_argument(
        "--env",
        type=str,
        default=ENV_TRAIN,
        help="MiniGrid environment ID (default: %(default)s).",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Override total training timesteps for both agents.",
    )
    args = parser.parse_args()

    results: Dict[str, Any] = {}

    # ── Agent 1: Baseline (fixed seed → prone to poor generalization) ──
    if args.agent in ("baseline", "both"):
        ts = args.timesteps or TOTAL_TIMESTEPS_BASELINE
        _, meta_bl = train_agent(
            agent_name="baseline_fixed_seed",
            env_id=args.env,
            total_timesteps=ts,
            ppo_params=PPO_PARAMS,
            fixed_seed=FIXED_SEEDS[0],       # always seed 42
            use_domain_randomization=False,
        )
        results["baseline"] = meta_bl

    # ── Agent 2: Mitigated (domain randomization → better generalization) ──
    if args.agent in ("mitigated", "both"):
        ts = args.timesteps or TOTAL_TIMESTEPS_MITIGATED
        _, meta_mt = train_agent(
            agent_name="mitigated_domain_rand",
            env_id=args.env,
            total_timesteps=ts,
            ppo_params=PPO_PARAMS_MITIGATED,
            fixed_seed=None,                 # random seeds every episode
            use_domain_randomization=True,
        )
        results["mitigated"] = meta_mt

    # ── Save combined summary ──
    summary_path = os.path.join(MODELS_DIR, "training_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(f"\n{'=' * 60}")
    print("  Training Complete!")
    print(f"  Summary saved to: {summary_path}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
