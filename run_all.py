#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_all.py — Master Orchestrator for the Deep RL Challenge Pipeline
====================================================================

Executes every stage of the experiment in sequence:

  1. **Train**    — baseline (fixed seed) & mitigated (domain rand.) agents.
  2. **Evaluate** — four-scenario evaluation suite.
  3. **Analyze**  — failure-mode report & statistical analysis.
  4. **Visualize** — five publication-quality comparison plots.

Usage
-----
::

    python run_all.py                  # Full pipeline
    python run_all.py --quick          # Quick mode (50 K steps, ~3 min)
    python run_all.py --skip-train     # Skip training, use saved models
    python run_all.py --train-only     # Train only, skip eval/analysis
    python run_all.py --eval-only      # Eval + analysis + viz only
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time


def run_step(step_name: str, command: str) -> bool:
    """Execute one pipeline step via ``subprocess`` and report status."""
    print(f"\n{'#'*70}")
    print(f"#  STEP: {step_name}")
    print(f"#  Command: {command}")
    print(f"{'#'*70}\n")

    start = time.time()
    result = subprocess.run(command, shell=True)
    elapsed = time.time() - start

    if result.returncode != 0:
        print(f"\n  ✗ FAILED: {step_name} (exit code {result.returncode})")
        print(f"  Elapsed: {elapsed:.1f}s")
        return False
    else:
        print(f"\n  ✓ COMPLETED: {step_name}")
        print(f"  Elapsed: {elapsed:.1f}s")
        return True


def main() -> None:
    """Parse CLI flags and run the selected pipeline stages."""
    parser = argparse.ArgumentParser(description="Run the complete RL Challenge pipeline")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip training, use existing models")
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode with fewer timesteps (for testing)")
    parser.add_argument("--train-only", action="store_true",
                        help="Only run training")
    parser.add_argument("--eval-only", action="store_true",
                        help="Only run evaluation + analysis + visualization")
    args = parser.parse_args()

    python = sys.executable  # Use the same Python interpreter
    total_start = time.time()

    print("=" * 70)
    print("  DEEP RL CHALLENGE — FULL PIPELINE")
    print("  PPO on MiniGrid | Failure Mode: Poor Generalization")
    print("  Mitigation: Domain Randomization")
    print("=" * 70)

    steps_ok = []

    # ─── Step 1: Training ───
    if not args.skip_train and not args.eval_only:
        timestep_flag = "--timesteps 50000" if args.quick else ""
        ok = run_step(
            "Train Baseline Agent (Fixed Seed)",
            f'{python} train.py --agent baseline {timestep_flag}'
        )
        steps_ok.append(("Train Baseline", ok))
        if not ok and not args.quick:
            print("  Baseline training failed. Aborting.")
            sys.exit(1)

        ok = run_step(
            "Train Mitigated Agent (Domain Randomization)",
            f'{python} train.py --agent mitigated {timestep_flag}'
        )
        steps_ok.append(("Train Mitigated", ok))
        if not ok and not args.quick:
            print("  Mitigated training failed. Aborting.")
            sys.exit(1)

    if args.train_only:
        print("\n  --train-only specified. Stopping after training.")
        sys.exit(0)

    # ─── Step 2: Evaluation ───
    ok = run_step(
        "Evaluate Both Agents",
        f'{python} evaluate.py --agent both'
    )
    steps_ok.append(("Evaluation", ok))

    # ─── Step 3: Failure Analysis ───
    if ok:
        ok = run_step(
            "Generate Failure Analysis Report",
            f'{python} failure_analysis.py'
        )
        steps_ok.append(("Failure Analysis", ok))

    # ─── Step 4: Visualization ───
    if ok:
        ok = run_step(
            "Generate Visualizations",
            f'{python} visualize.py'
        )
        steps_ok.append(("Visualization", ok))

    # ─── Summary ───
    total_time = time.time() - total_start
    print(f"\n{'='*70}")
    print("  PIPELINE SUMMARY")
    print(f"{'='*70}")
    for name, success in steps_ok:
        status = "✓" if success else "✗"
        print(f"  {status}  {name}")
    print(f"\n  Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"{'='*70}")

    print("\n  Output locations:")
    print("    Models:   ./models/")
    print("    Results:  ./results/")
    print("    Figures:  ./figures/")
    print("    Logs:     ./logs/")
    print()


if __name__ == "__main__":
    main()

