#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate.py — Multi-Scenario Evaluation of Trained PPO Agents
==============================================================

Evaluates both the **baseline** and **mitigated** agents across four
test scenarios of increasing difficulty:

  1. **In-Distribution** — the exact training seed (tests memorization).
  2. **Generalization**  — 20 unseen random seeds (core test).
  3. **Cross-Environment** — harder 8×8 DoorKey grid (transfer test).
  4. **Out-of-Distribution** — completely different MultiRoom task.

Outputs
-------
* ``results/evaluation_results.json`` — full per-episode data.
* ``results/evaluation_summary.csv``  — one-row-per-agent summary.

Usage
-----
::

    python evaluate.py                    # Evaluate both agents
    python evaluate.py --agent baseline   # Evaluate baseline only
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm
from stable_baselines3 import PPO

from config import (
    ENV_TRAIN,
    ENV_EASY,
    ENV_HARD,
    ENV_OOD,
    EVAL_EPISODES,
    FIXED_SEEDS,
    MAX_EPISODE_STEPS,
    MODELS_DIR,
    N_EVAL_SEEDS,
    RESULTS_DIR,
)
from env_wrappers import make_env


# ====================================================================
# Single-environment evaluation
# ====================================================================

def evaluate_agent(
    model: PPO,
    env_fn: Callable,
    n_episodes: int = 50,
    desc: str = "Evaluating",
) -> Dict[str, Any]:
    """Run *n_episodes* in a single environment and collect statistics.

    The agent acts **deterministically** (greedy w.r.t. the learned
    policy) so that results are reproducible.

    Parameters
    ----------
    model : PPO
        Trained Stable-Baselines3 model.
    env_fn : Callable[[], gym.Env]
        Zero-argument factory that creates a wrapped environment.
    n_episodes : int
        How many episodes to run.
    desc : str
        Label shown in the ``tqdm`` progress bar.

    Returns
    -------
    dict
        Episode-level statistics (mean/std reward, success rate, etc.).
    """
    env = env_fn()
    rewards = []
    lengths = []
    successes = []

    for _ in tqdm(range(n_episodes), desc=desc, leave=False):
        obs, info = env.reset()
        episode_reward = 0.0
        episode_length = 0
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            episode_length += 1
            done = terminated or truncated

        rewards.append(episode_reward)
        lengths.append(episode_length)
        # In MiniGrid, success = reaching the goal (positive reward at the end)
        # The base reward for reaching goal is > 0; step penalty makes this nuanced
        successes.append(1.0 if terminated and episode_reward > 0 else 0.0)

    env.close()

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "min_reward": float(np.min(rewards)),
        "max_reward": float(np.max(rewards)),
        "mean_length": float(np.mean(lengths)),
        "std_length": float(np.std(lengths)),
        "success_rate": float(np.mean(successes)),
        "n_episodes": n_episodes,
        "all_rewards": [float(r) for r in rewards],
        "all_lengths": [int(l) for l in lengths],
    }


def evaluate_generalization(
    model: PPO,
    env_id: str,
    seeds: List[int],
    n_episodes_per_seed: int = 5,
    desc: str = "",
) -> Dict[str, Any]:
    """Evaluate across *multiple* procedural seeds to test generalization.

    Each seed produces a different room layout.  An agent that memorized
    one layout will show high variance and low success on novel seeds.

    Returns per-seed breakdowns **and** aggregate statistics (mean reward,
    success rate, cross-seed variance).
    """
    all_results = []

    for seed in tqdm(seeds, desc=f"Generalization {desc}", leave=False):
        env_fn = make_env(env_id, fixed_seed=seed, use_reward_shaping=True)
        result = evaluate_agent(
            model, env_fn, n_episodes=n_episodes_per_seed,
            desc=f"Seed {seed}"
        )
        result["seed"] = seed
        all_results.append(result)

    # Aggregate
    all_rewards = [r["mean_reward"] for r in all_results]
    all_success = [r["success_rate"] for r in all_results]

    return {
        "per_seed_results": all_results,
        "overall_mean_reward": float(np.mean(all_rewards)),
        "overall_std_reward": float(np.std(all_rewards)),
        "overall_mean_success": float(np.mean(all_success)),
        "overall_std_success": float(np.std(all_success)),
        "reward_variance_across_seeds": float(np.var(all_rewards)),
        "n_seeds": len(seeds),
    }


def load_agent(agent_name: str) -> PPO:
    """Load a trained PPO agent from ``models/<agent_name>/``."""
    model_path = os.path.join(MODELS_DIR, agent_name, f"{agent_name}_final.zip")
    if not os.path.exists(model_path):
        # Try the best model from eval callback
        model_path = os.path.join(MODELS_DIR, agent_name, "best_model.zip")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No model found for '{agent_name}'. "
            f"Searched: {os.path.join(MODELS_DIR, agent_name)}"
        )
    print(f"  Loading model: {model_path}")
    return PPO.load(model_path)


def run_full_evaluation(agent_name: str, agent_label: str) -> Dict[str, Any]:
    """Run the complete four-scenario evaluation suite for one agent.

    Scenarios
    ---------
    1. In-distribution  — same fixed seed used in training.
    2. Generalization    — 20 unseen random seeds, same env type.
    3. Cross-environment — harder 8×8 DoorKey grid.
    4. Out-of-distribution — completely different MultiRoom task.
    """
    print(f"\n{'='*60}")
    print(f"  Evaluating: {agent_label} ({agent_name})")
    print(f"{'='*60}")

    model = load_agent(agent_name)
    results = {"agent_name": agent_name, "agent_label": agent_label}

    # ----- Test 1: In-Distribution (Training Seed) -----
    print("\n  [1/4] In-distribution (fixed training seed)...")
    env_fn = make_env(ENV_TRAIN, fixed_seed=FIXED_SEEDS[0], use_reward_shaping=True)
    results["in_distribution"] = evaluate_agent(
        model, env_fn, n_episodes=EVAL_EPISODES,
        desc="In-distribution"
    )
    print(f"    Mean Reward: {results['in_distribution']['mean_reward']:.3f}")
    print(f"    Success Rate: {results['in_distribution']['success_rate']:.1%}")

    # ----- Test 2: Generalization (Unseen Seeds) -----
    print("\n  [2/4] Generalization (unseen random seeds)...")
    gen_seeds = list(range(1000, 1000 + N_EVAL_SEEDS))
    results["generalization"] = evaluate_generalization(
        model, ENV_TRAIN, gen_seeds, n_episodes_per_seed=3,
        desc=agent_label
    )
    print(f"    Mean Reward: {results['generalization']['overall_mean_reward']:.3f}")
    print(f"    Success Rate: {results['generalization']['overall_mean_success']:.1%}")
    print(f"    Reward Variance: {results['generalization']['reward_variance_across_seeds']:.4f}")

    # ----- Test 3: Harder Environment -----
    print(f"\n  [3/4] Cross-environment ({ENV_HARD})...")
    env_fn_hard = make_env(ENV_HARD, use_reward_shaping=True, use_domain_randomization=True)
    results["cross_env_hard"] = evaluate_agent(
        model, env_fn_hard, n_episodes=EVAL_EPISODES,
        desc="Hard env"
    )
    print(f"    Mean Reward: {results['cross_env_hard']['mean_reward']:.3f}")
    print(f"    Success Rate: {results['cross_env_hard']['success_rate']:.1%}")

    # ----- Test 4: Out-of-Distribution Environment -----
    print(f"\n  [4/4] Out-of-distribution ({ENV_OOD})...")
    try:
        env_fn_ood = make_env(ENV_OOD, use_reward_shaping=True, use_domain_randomization=True)
        results["out_of_distribution"] = evaluate_agent(
            model, env_fn_ood, n_episodes=EVAL_EPISODES,
            desc="OOD env"
        )
        print(f"    Mean Reward: {results['out_of_distribution']['mean_reward']:.3f}")
        print(f"    Success Rate: {results['out_of_distribution']['success_rate']:.1%}")
    except Exception as e:
        print(f"    Skipped (incompatible obs space): {e}")
        results["out_of_distribution"] = {"error": str(e)}

    return results


def main() -> None:
    """CLI entry point: evaluate agents and save results."""
    parser = argparse.ArgumentParser(description="Evaluate trained PPO agents")
    parser.add_argument(
        "--agent",
        choices=["baseline", "mitigated", "both"],
        default="both",
        help="Which agent(s) to evaluate",
    )
    args = parser.parse_args()

    all_results = {}

    if args.agent in ("baseline", "both"):
        all_results["baseline"] = run_full_evaluation(
            "baseline_fixed_seed", "Baseline (Fixed Seed)"
        )

    if args.agent in ("mitigated", "both"):
        all_results["mitigated"] = run_full_evaluation(
            "mitigated_domain_rand", "Mitigated (Domain Randomization)"
        )

    # Save results
    results_path = os.path.join(RESULTS_DIR, "evaluation_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n  Results saved to: {results_path}")

    # Print comparison summary
    if len(all_results) == 2:
        print(f"\n{'='*70}")
        print("  COMPARISON SUMMARY")
        print(f"{'='*70}")
        print(f"{'Metric':<35} {'Baseline':>15} {'Mitigated':>15}")
        print(f"{'-'*70}")

        bl = all_results["baseline"]
        mt = all_results["mitigated"]

        for test_name, label in [
            ("in_distribution", "In-Distribution Reward"),
            ("generalization", "Generalization Reward"),
            ("cross_env_hard", "Cross-Env (Hard) Reward"),
        ]:
            bl_val = (
                bl[test_name].get("mean_reward", 0)
                if test_name != "generalization"
                else bl[test_name].get("overall_mean_reward", 0)
            )
            mt_val = (
                mt[test_name].get("mean_reward", 0)
                if test_name != "generalization"
                else mt[test_name].get("overall_mean_reward", 0)
            )
            print(f"  {label:<33} {bl_val:>+14.3f} {mt_val:>+14.3f}")

        for test_name, label in [
            ("in_distribution", "In-Distribution Success"),
            ("generalization", "Generalization Success"),
            ("cross_env_hard", "Cross-Env (Hard) Success"),
        ]:
            bl_val = (
                bl[test_name].get("success_rate", 0)
                if test_name != "generalization"
                else bl[test_name].get("overall_mean_success", 0)
            )
            mt_val = (
                mt[test_name].get("success_rate", 0)
                if test_name != "generalization"
                else mt[test_name].get("overall_mean_success", 0)
            )
            print(f"  {label:<33} {bl_val:>14.1%} {mt_val:>14.1%}")

        print(f"{'='*70}\n")

    # Create summary DataFrame
    summary_rows = []
    for agent_key, agent_data in all_results.items():
        row = {"agent": agent_key}
        for test in ["in_distribution", "generalization", "cross_env_hard"]:
            if test in agent_data and not isinstance(agent_data[test], str):
                if test == "generalization":
                    row[f"{test}_reward"] = agent_data[test].get("overall_mean_reward", None)
                    row[f"{test}_success"] = agent_data[test].get("overall_mean_success", None)
                else:
                    row[f"{test}_reward"] = agent_data[test].get("mean_reward", None)
                    row[f"{test}_success"] = agent_data[test].get("success_rate", None)
        summary_rows.append(row)

    df = pd.DataFrame(summary_rows)
    csv_path = os.path.join(RESULTS_DIR, "evaluation_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Summary CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()

