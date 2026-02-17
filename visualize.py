#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
visualize.py — Publication-Quality Visualization for RL Experiment Results
==========================================================================

Reads ``results/evaluation_results.json`` and generates five comparison
plots saved to ``figures/``:

  1. **generalization_gap.png**   — bar chart: in-dist vs. generalization.
  2. **per_seed_performance.png** — line chart per evaluation seed.
  3. **reward_distribution.png**  — violin plots of episode rewards.
  4. **cross_environment.png**    — grouped bars across env types.
  5. **capability_radar.png**     — 6-dimension radar chart.

Usage
-----
::

    python visualize.py
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — safe for servers & CI
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from config import FIGURES_DIR, FIG_SIZE, PLOT_DPI, RESULTS_DIR  # noqa: E402

# ====================================================================
# Visual constants
# ====================================================================

COLORS: Dict[str, str] = {
    "baseline": "#e74c3c",    # Red   — failure / baseline
    "mitigated": "#2ecc71",   # Green — success / mitigated
    "neutral": "#3498db",     # Blue  — neutral comparison
}

LABELS: Dict[str, str] = {
    "baseline": "Baseline (Fixed Seed)",
    "mitigated": "Mitigated (Domain Rand.)",
}


def load_results():
    """Load evaluation results."""
    path = os.path.join(RESULTS_DIR, "evaluation_results.json")
    with open(path, "r") as f:
        return json.load(f)


def plot_generalization_gap(results):
    """
    Bar chart comparing in-distribution vs. generalization performance.
    This is the KEY visualization showing the failure mode.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    agents = []
    in_dist_rewards = []
    gen_rewards = []
    in_dist_success = []
    gen_success = []

    for agent_key in ["baseline", "mitigated"]:
        if agent_key not in results:
            continue
        agents.append(LABELS[agent_key])
        r = results[agent_key]
        in_dist_rewards.append(r["in_distribution"]["mean_reward"])
        gen_rewards.append(r["generalization"]["overall_mean_reward"])
        in_dist_success.append(r["in_distribution"]["success_rate"])
        gen_success.append(r["generalization"]["overall_mean_success"])

    x = np.arange(len(agents))
    width = 0.35

    # Reward comparison
    ax = axes[0]
    bars1 = ax.bar(x - width / 2, in_dist_rewards, width, label="In-Distribution",
                   color=COLORS["neutral"], alpha=0.8, edgecolor="black", linewidth=0.5)
    bars2 = ax.bar(x + width / 2, gen_rewards, width, label="Generalization (Unseen)",
                   color=COLORS["neutral"], alpha=0.4, edgecolor="black", linewidth=0.5,
                   hatch="//")
    ax.set_ylabel("Mean Reward", fontsize=12)
    ax.set_title("Reward: In-Distribution vs. Generalization", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(agents, fontsize=10)
    ax.legend(fontsize=10)
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.grid(axis="y", alpha=0.3)

    # Add gap annotations
    for i, (id_r, gen_r) in enumerate(zip(in_dist_rewards, gen_rewards)):
        gap = id_r - gen_r
        ax.annotate(f"Gap: {gap:+.2f}", xy=(i, max(id_r, gen_r)),
                    xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=9, color="red", fontweight="bold")

    # Success rate comparison
    ax = axes[1]
    bars1 = ax.bar(x - width / 2, [s * 100 for s in in_dist_success], width,
                   label="In-Distribution", color=COLORS["neutral"], alpha=0.8,
                   edgecolor="black", linewidth=0.5)
    bars2 = ax.bar(x + width / 2, [s * 100 for s in gen_success], width,
                   label="Generalization (Unseen)", color=COLORS["neutral"], alpha=0.4,
                   edgecolor="black", linewidth=0.5, hatch="//")
    ax.set_ylabel("Success Rate (%)", fontsize=12)
    ax.set_title("Success Rate: In-Distribution vs. Generalization", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(agents, fontsize=10)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 110)
    ax.grid(axis="y", alpha=0.3)

    # Add gap annotations
    for i, (id_s, gen_s) in enumerate(zip(in_dist_success, gen_success)):
        gap = (id_s - gen_s) * 100
        ax.annotate(f"Gap: {gap:+.1f}%", xy=(i, max(id_s, gen_s) * 100),
                    xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=9, color="red", fontweight="bold")

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "generalization_gap.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_per_seed_performance(results):
    """
    Line plot showing reward/success for each evaluation seed.
    Demonstrates consistency (mitigated) vs. inconsistency (baseline).
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    for agent_key, color in [("baseline", COLORS["baseline"]),
                              ("mitigated", COLORS["mitigated"])]:
        if agent_key not in results:
            continue

        gen_data = results[agent_key]["generalization"]["per_seed_results"]
        seeds = [d["seed"] for d in gen_data]
        rewards = [d["mean_reward"] for d in gen_data]
        success = [d["success_rate"] for d in gen_data]

        # Reward per seed
        axes[0].plot(seeds, rewards, marker="o", label=LABELS[agent_key],
                     color=color, linewidth=2, markersize=6, alpha=0.8)
        axes[0].fill_between(seeds,
                             [r - d["std_reward"] for r, d in zip(rewards, gen_data)],
                             [r + d["std_reward"] for r, d in zip(rewards, gen_data)],
                             alpha=0.15, color=color)

        # Success per seed
        axes[1].plot(seeds, [s * 100 for s in success], marker="s",
                     label=LABELS[agent_key], color=color, linewidth=2,
                     markersize=6, alpha=0.8)

    axes[0].set_ylabel("Mean Reward", fontsize=12)
    axes[0].set_title("Per-Seed Reward Across Unseen Layouts", fontsize=13, fontweight="bold")
    axes[0].legend(fontsize=10)
    axes[0].grid(alpha=0.3)
    axes[0].axhline(y=0, color="gray", linestyle="--", alpha=0.5)

    axes[1].set_ylabel("Success Rate (%)", fontsize=12)
    axes[1].set_xlabel("Environment Seed", fontsize=12)
    axes[1].set_title("Per-Seed Success Rate Across Unseen Layouts", fontsize=13, fontweight="bold")
    axes[1].legend(fontsize=10)
    axes[1].grid(alpha=0.3)
    axes[1].set_ylim(-5, 105)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "per_seed_performance.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_reward_distribution(results):
    """
    Violin/box plots showing the reward distribution for each agent
    across all evaluation episodes and seeds.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Collect all rewards per agent per test type
    for idx, (test_key, test_label) in enumerate([
        ("in_distribution", "In-Distribution"),
        ("generalization", "Generalization (Unseen Seeds)")
    ]):
        data = []
        for agent_key in ["baseline", "mitigated"]:
            if agent_key not in results:
                continue
            if test_key == "generalization":
                # Flatten all per-seed rewards
                for seed_data in results[agent_key]["generalization"]["per_seed_results"]:
                    for r in seed_data["all_rewards"]:
                        data.append({"Agent": LABELS[agent_key], "Reward": r})
            else:
                for r in results[agent_key][test_key]["all_rewards"]:
                    data.append({"Agent": LABELS[agent_key], "Reward": r})

        if not data:
            continue

        df = pd.DataFrame(data)
        ax = axes[idx]

        palette = {LABELS["baseline"]: COLORS["baseline"],
                   LABELS["mitigated"]: COLORS["mitigated"]}

        sns.violinplot(data=df, x="Agent", y="Reward", hue="Agent", ax=ax,
                       palette=palette, inner="box", alpha=0.7, cut=0,
                       legend=False)
        ax.set_title(f"Reward Distribution — {test_label}", fontsize=13, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Episode Reward", fontsize=12)
        ax.grid(axis="y", alpha=0.3)
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "reward_distribution.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_cross_environment(results):
    """
    Grouped bar chart showing performance across different environments:
    same env (in-dist), same env (unseen seeds), harder env, OOD env.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    test_configs = [
        ("in_distribution", "In-Dist\n(Train Seed)", "mean_reward"),
        ("generalization", "Generalization\n(Unseen Seeds)", "overall_mean_reward"),
        ("cross_env_hard", "Cross-Env\n(8x8 DoorKey)", "mean_reward"),
    ]

    # Check if OOD results exist
    for agent_key in results:
        if "out_of_distribution" in results[agent_key]:
            ood = results[agent_key]["out_of_distribution"]
            if "error" not in ood:
                test_configs.append(
                    ("out_of_distribution", "Out-of-Dist\n(MultiRoom)", "mean_reward")
                )
                break

    x = np.arange(len(test_configs))
    width = 0.35

    for i, agent_key in enumerate(["baseline", "mitigated"]):
        if agent_key not in results:
            continue

        rewards = []
        for test_key, _, reward_key in test_configs:
            if test_key in results[agent_key]:
                data = results[agent_key][test_key]
                if isinstance(data, dict) and "error" not in data:
                    rewards.append(data.get(reward_key, 0))
                else:
                    rewards.append(0)
            else:
                rewards.append(0)

        offset = -width / 2 + i * width
        bars = ax.bar(x + offset, rewards, width, label=LABELS[agent_key],
                      color=COLORS[agent_key], alpha=0.8, edgecolor="black",
                      linewidth=0.5)

        # Add value labels
        for bar, val in zip(bars, rewards):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=8,
                    fontweight="bold")

    ax.set_ylabel("Mean Reward", fontsize=12)
    ax.set_title("Performance Across Environment Types", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label, _ in test_configs], fontsize=10)
    ax.legend(fontsize=11, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "cross_environment.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_summary_radar(results):
    """
    Radar/spider chart summarizing agent capabilities across dimensions.
    """
    if "baseline" not in results or "mitigated" not in results:
        return

    categories = [
        "In-Dist\nReward",
        "Generalization\nReward",
        "Cross-Env\nReward",
        "In-Dist\nSuccess",
        "Generalization\nSuccess",
        "Consistency\n(Low Variance)",
    ]

    bl = results["baseline"]
    mt = results["mitigated"]

    # Normalize values to [0, 1] range for radar chart
    def safe_normalize(val, min_val, max_val):
        if max_val == min_val:
            return 0.5
        return max(0, min(1, (val - min_val) / (max_val - min_val)))

    # Collect raw values
    bl_vals = [
        bl["in_distribution"]["mean_reward"],
        bl["generalization"]["overall_mean_reward"],
        bl.get("cross_env_hard", {}).get("mean_reward", 0),
        bl["in_distribution"]["success_rate"],
        bl["generalization"]["overall_mean_success"],
        0,  # Will compute below
    ]
    mt_vals = [
        mt["in_distribution"]["mean_reward"],
        mt["generalization"]["overall_mean_reward"],
        mt.get("cross_env_hard", {}).get("mean_reward", 0),
        mt["in_distribution"]["success_rate"],
        mt["generalization"]["overall_mean_success"],
        0,
    ]

    # Consistency = 1 / (1 + std_across_seeds)
    bl_std = bl["generalization"].get("overall_std_reward", 1)
    mt_std = mt["generalization"].get("overall_std_reward", 1)
    bl_vals[-1] = 1.0 / (1.0 + bl_std)
    mt_vals[-1] = 1.0 / (1.0 + mt_std)

    # Normalize together
    all_vals = list(zip(bl_vals, mt_vals))
    bl_norm = []
    mt_norm = []
    for bv, mv in all_vals:
        min_v = min(bv, mv, 0)
        max_v = max(bv, mv, 0.01)
        bl_norm.append(safe_normalize(bv, min_v, max_v))
        mt_norm.append(safe_normalize(mv, min_v, max_v))

    # Plot
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Close the polygon

    bl_norm += bl_norm[:1]
    mt_norm += mt_norm[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    ax.plot(angles, bl_norm, "o-", linewidth=2, color=COLORS["baseline"],
            label=LABELS["baseline"], markersize=8)
    ax.fill(angles, bl_norm, alpha=0.15, color=COLORS["baseline"])

    ax.plot(angles, mt_norm, "s-", linewidth=2, color=COLORS["mitigated"],
            label=LABELS["mitigated"], markersize=8)
    ax.fill(angles, mt_norm, alpha=0.15, color=COLORS["mitigated"])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.set_title("Agent Capability Comparison", fontsize=14, fontweight="bold",
                 pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=10)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "capability_radar.png")
    plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def main():
    print("\nGenerating visualizations...")
    print("=" * 50)

    results = load_results()

    plot_generalization_gap(results)
    plot_per_seed_performance(results)
    plot_reward_distribution(results)
    plot_cross_environment(results)
    plot_summary_radar(results)

    print(f"\n  All figures saved to: {FIGURES_DIR}")
    print("=" * 50)


if __name__ == "__main__":
    main()

