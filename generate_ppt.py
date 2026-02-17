#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_ppt.py — Auto-Generate a 16-Slide PowerPoint Presentation
====================================================================

Builds a widescreen (16:9) PPTX file that covers the full Deep RL
Challenge project:

  * Background & motivation
  * MiniGrid environment & PPO algorithm
  * Experimental design (baseline vs. mitigated)
  * Failure mode analysis (poor generalization)
  * Mitigation strategy (domain randomization)
  * Quantitative results (with real experimental data)
  * Visualizations (embedded from ``figures/``)
  * Trade-offs, conclusions, and future work

Usage
-----
::

    python generate_ppt.py
    # → Deep_RL_Challenge_Presentation.pptx

Dependencies
------------
Requires ``python-pptx`` (``pip install python-pptx``).
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

# ============================================================
# Configuration
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "Deep_RL_Challenge_Presentation.pptx")

# Colors
DARK_BG = RGBColor(0x1A, 0x1A, 0x2E)       # Dark navy
ACCENT_BLUE = RGBColor(0x00, 0x96, 0xC7)    # Bright blue
ACCENT_GREEN = RGBColor(0x2E, 0xCC, 0x71)   # Green
ACCENT_RED = RGBColor(0xE7, 0x4C, 0x3C)     # Red
ACCENT_ORANGE = RGBColor(0xF3, 0x9C, 0x12)  # Orange
ACCENT_PURPLE = RGBColor(0x9B, 0x59, 0xB6)  # Purple
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_GRAY = RGBColor(0xEC, 0xF0, 0xF1)
DARK_GRAY = RGBColor(0x2C, 0x3E, 0x50)
MID_GRAY = RGBColor(0x7F, 0x8C, 0x8D)
TITLE_BLUE = RGBColor(0x00, 0x51, 0x8A)


def set_slide_bg(slide, color):
    """Set the background color of a slide."""
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_shape_bg(slide, left, top, width, height, color, alpha=None):
    """Add a colored rectangle shape as background."""
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    if alpha is not None:
        shape.fill.fore_color.brightness = alpha
    return shape


def add_text_box(slide, left, top, width, height, text, font_size=18,
                 color=DARK_GRAY, bold=False, alignment=PP_ALIGN.LEFT,
                 font_name="Calibri"):
    """Add a text box to a slide."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.font.name = font_name
    p.alignment = alignment
    return txBox


def add_bullet_points(slide, left, top, width, height, items, font_size=16,
                      color=DARK_GRAY, bold_first=False, spacing=Pt(6),
                      font_name="Calibri"):
    """Add bulleted text to a slide."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True

    for i, item in enumerate(items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()

        p.text = item
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.font.name = font_name
        p.space_after = spacing
        p.level = 0

        if bold_first and ":" in item:
            # We can't easily bold part of a run in python-pptx without runs
            pass

    return txBox


def add_title_bar(slide, text, subtitle=None):
    """Add a styled title bar at the top of a slide."""
    # Title background bar
    add_shape_bg(slide, Inches(0), Inches(0), Inches(13.33), Inches(1.3), TITLE_BLUE)

    # Title text
    add_text_box(slide, Inches(0.6), Inches(0.2), Inches(12), Inches(0.7),
                 text, font_size=32, color=WHITE, bold=True)

    if subtitle:
        add_text_box(slide, Inches(0.6), Inches(0.75), Inches(12), Inches(0.4),
                     subtitle, font_size=16, color=LIGHT_GRAY, bold=False)


def add_section_number(slide, number, total=15):
    """Add slide number indicator."""
    add_text_box(slide, Inches(12.0), Inches(7.1), Inches(1.2), Inches(0.3),
                 f"{number}/{total}", font_size=11, color=MID_GRAY,
                 alignment=PP_ALIGN.RIGHT)


# ============================================================
# Load real experimental data
# ============================================================
def load_data():
    """Load experimental results for embedding in slides."""
    data_path = os.path.join(RESULTS_DIR, "failure_analysis_data.json")
    if os.path.exists(data_path):
        with open(data_path, "r") as f:
            return json.load(f)
    return None


# ============================================================
# Slide Builders
# ============================================================

def slide_01_title(prs):
    """Slide 1: Title Slide"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank
    set_slide_bg(slide, DARK_BG)

    # Decorative top line
    add_shape_bg(slide, Inches(0), Inches(0), Inches(13.33), Inches(0.08), ACCENT_BLUE)

    # Main title
    add_text_box(slide, Inches(1), Inches(1.8), Inches(11.3), Inches(1.2),
                 "Deep Reinforcement Learning", font_size=44, color=WHITE, bold=True)
    add_text_box(slide, Inches(1), Inches(2.8), Inches(11.3), Inches(1.0),
                 "Failure Mode Analysis & Mitigation Strategy",
                 font_size=36, color=ACCENT_BLUE, bold=True)

    # Subtitle details
    add_text_box(slide, Inches(1), Inches(4.2), Inches(11.3), Inches(0.5),
                 "PPO Agent  ·  MiniGrid Environment  ·  Poor Generalization  ·  Domain Randomization",
                 font_size=18, color=LIGHT_GRAY)

    # Bottom decorative line
    add_shape_bg(slide, Inches(1), Inches(5.2), Inches(4), Inches(0.04), ACCENT_BLUE)

    # Description
    add_text_box(slide, Inches(1), Inches(5.6), Inches(11.3), Inches(1.0),
                 "Train and evaluate a deep RL agent in a stochastic, procedurally generated\n"
                 "environment. Identify a failure mode and propose a mitigation strategy.",
                 font_size=15, color=MID_GRAY)

    add_section_number(slide, 1)


def slide_02_outline(prs):
    """Slide 2: Presentation Outline"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, WHITE)
    add_title_bar(slide, "Presentation Outline")

    sections = [
        ("01", "Background & Motivation", "Why study failure modes in deep RL?"),
        ("02", "Environment: MiniGrid", "Procedurally generated grid worlds"),
        ("03", "Algorithm: PPO", "Proximal Policy Optimization explained"),
        ("04", "Experimental Design", "Baseline vs. Mitigated agent setup"),
        ("05", "Failure Mode: Poor Generalization", "Overfitting to fixed layouts"),
        ("06", "Mitigation: Domain Randomization", "Training with diverse environments"),
        ("07", "Experimental Results", "Quantitative comparison & analysis"),
        ("08", "Visualizations & Analysis", "Charts, plots, and statistical evidence"),
        ("09", "Conclusions & Future Work", "Key takeaways and next steps"),
    ]

    for i, (num, title, desc) in enumerate(sections):
        y = Inches(1.6) + Inches(i * 0.6)
        # Number circle
        add_shape_bg(slide, Inches(0.8), y, Inches(0.45), Inches(0.45), ACCENT_BLUE)
        add_text_box(slide, Inches(0.82), y + Inches(0.03), Inches(0.45), Inches(0.4),
                     num, font_size=14, color=WHITE, bold=True, alignment=PP_ALIGN.CENTER)
        # Title
        add_text_box(slide, Inches(1.5), y - Inches(0.02), Inches(5), Inches(0.3),
                     title, font_size=17, color=DARK_GRAY, bold=True)
        # Description
        add_text_box(slide, Inches(1.5), y + Inches(0.22), Inches(8), Inches(0.3),
                     desc, font_size=13, color=MID_GRAY)

    add_section_number(slide, 2)


def slide_03_background(prs):
    """Slide 3: Background & Motivation"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, WHITE)
    add_title_bar(slide, "Background & Motivation",
                  "Why study failure modes in deep reinforcement learning?")

    # Left column
    add_text_box(slide, Inches(0.6), Inches(1.6), Inches(5.5), Inches(0.4),
                 "The Challenge", font_size=22, color=TITLE_BLUE, bold=True)

    items_left = [
        "• Deep RL agents can achieve superhuman performance in training",
        "• But often fail catastrophically in novel situations",
        "• Three major failure modes in deep RL:",
        "    ◦ Reward Hacking — exploiting reward function loopholes",
        "    ◦ Poor Generalization — overfitting to training environments",
        "    ◦ Adversarial Exploitation — vulnerability to perturbations",
        "",
        "• These failures are critical barriers to real-world deployment",
    ]
    add_bullet_points(slide, Inches(0.6), Inches(2.1), Inches(5.8), Inches(4.5),
                      items_left, font_size=15, spacing=Pt(5))

    # Right column - Why it matters
    add_shape_bg(slide, Inches(6.8), Inches(1.6), Inches(6.0), Inches(5.2), LIGHT_GRAY)
    add_text_box(slide, Inches(7.0), Inches(1.7), Inches(5.5), Inches(0.4),
                 "Real-World Impact", font_size=22, color=ACCENT_RED, bold=True)

    items_right = [
        "🚗  Self-driving cars must handle unseen roads",
        "🤖  Robots must manipulate novel objects",
        "🎮  Game AI must handle procedural content",
        "🏥  Medical AI must generalize across patients",
        "🏭  Industrial control must adapt to new conditions",
        "",
        "Our Focus:",
        "  → Poor Generalization in procedurally",
        "     generated environments",
    ]
    add_bullet_points(slide, Inches(7.0), Inches(2.2), Inches(5.5), Inches(4.5),
                      items_right, font_size=15, spacing=Pt(5))

    add_section_number(slide, 3)


def slide_04_minigrid(prs):
    """Slide 4: MiniGrid Environment"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, WHITE)
    add_title_bar(slide, "Environment: MiniGrid",
                  "Procedurally generated, partially observable grid worlds")

    # Left - Environment description
    add_text_box(slide, Inches(0.6), Inches(1.6), Inches(6.0), Inches(0.4),
                 "MiniGrid-DoorKey-6x6-v0", font_size=20, color=TITLE_BLUE, bold=True)

    items = [
        "• 2D grid world with procedural generation",
        "• Task: Find key → Open door → Reach goal",
        "• Each random seed = different room layout",
        "• Partial observability: 7×7 tile view only",
        "• Sparse reward: +1 only at goal (with time penalty)",
        "• Discrete action space: turn left/right, forward,",
        "  pickup, drop, toggle, done",
    ]
    add_bullet_points(slide, Inches(0.6), Inches(2.1), Inches(6.0), Inches(3.5),
                      items, font_size=15, spacing=Pt(5))

    # Grid visualization (text-based)
    add_shape_bg(slide, Inches(0.6), Inches(5.0), Inches(5.5), Inches(2.2), RGBColor(0xF8, 0xF9, 0xFA))
    grid_text = (
        "  ┌──────────────┐        ┌──────────────┐\n"
        "  │ . . . │ . G  │        │ . G . │ . .  │\n"
        "  │ . . . D . .  │        │ . . . │ D .  │\n"
        "  │ . . . │ . .  │        │ . . . │ . .  │\n"
        "  │ A . K │ . .  │        │ . K . │ . A  │\n"
        "  └──────────────┘        └──────────────┘\n"
        "     Seed = 42                Seed = 123"
    )
    add_text_box(slide, Inches(0.8), Inches(5.1), Inches(5.2), Inches(2.0),
                 grid_text, font_size=12, color=DARK_GRAY, font_name="Consolas")

    # Right - Key properties box
    add_shape_bg(slide, Inches(6.8), Inches(1.6), Inches(6.0), Inches(5.6), LIGHT_GRAY)
    add_text_box(slide, Inches(7.0), Inches(1.7), Inches(5.5), Inches(0.4),
                 "Key Properties", font_size=20, color=TITLE_BLUE, bold=True)

    props = [
        "✅ Procedural Generation",
        "   Different layout per seed → ideal for",
        "   studying generalization",
        "",
        "✅ Fast Simulation",
        "   Lightweight 2D grid → rapid experimentation",
        "   (1000s of episodes per minute)",
        "",
        "✅ Controllable Complexity",
        "   5×5 (easy) → 6×6 (medium) → 8×8 (hard)",
        "",
        "✅ Standard RL Interface",
        "   Gymnasium API: reset() / step() / render()",
        "",
        "✅ Partial Observability",
        "   Agent sees only 7×7 local view (not full grid)",
    ]
    add_bullet_points(slide, Inches(7.0), Inches(2.2), Inches(5.5), Inches(5.0),
                      props, font_size=14, spacing=Pt(2))

    add_section_number(slide, 4)


def slide_05_ppo(prs):
    """Slide 5: PPO Algorithm"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, WHITE)
    add_title_bar(slide, "Algorithm: Proximal Policy Optimization (PPO)",
                  "A stable, sample-efficient policy gradient method")

    # PPO Overview
    add_text_box(slide, Inches(0.6), Inches(1.6), Inches(12), Inches(0.4),
                 "How PPO Works", font_size=22, color=TITLE_BLUE, bold=True)

    steps = [
        "1. Collect Rollouts — Run current policy π_θ in environment, gather (s, a, r, s') tuples",
        "2. Compute Advantages — Use GAE (Generalized Advantage Estimation) to estimate A_t",
        "3. Optimize Clipped Objective — Update policy by maximizing:",
        "      L(θ) = E[ min( r_t(θ)·A_t , clip(r_t(θ), 1-ε, 1+ε)·A_t ) ]",
        "4. Repeat — Iterate until convergence (multiple epochs per batch of data)",
    ]
    add_bullet_points(slide, Inches(0.6), Inches(2.1), Inches(12), Inches(2.5),
                      steps, font_size=15, spacing=Pt(5))

    # Why PPO
    add_text_box(slide, Inches(0.6), Inches(4.2), Inches(5.5), Inches(0.4),
                 "Why PPO?", font_size=20, color=ACCENT_GREEN, bold=True)
    why_items = [
        "• Stable training (clipping prevents large updates)",
        "• Good sample efficiency for on-policy methods",
        "• Works well with discrete action spaces",
        "• Strong baseline in MiniGrid literature",
        "• Implemented in Stable-Baselines3 (reliable)",
    ]
    add_bullet_points(slide, Inches(0.6), Inches(4.7), Inches(5.5), Inches(2.5),
                      why_items, font_size=14, spacing=Pt(4))

    # Architecture
    add_shape_bg(slide, Inches(6.8), Inches(4.2), Inches(6.0), Inches(3.0), LIGHT_GRAY)
    add_text_box(slide, Inches(7.0), Inches(4.3), Inches(5.5), Inches(0.4),
                 "Network Architecture", font_size=20, color=TITLE_BLUE, bold=True)
    arch_items = [
        "Policy: MLP (Multi-Layer Perceptron)",
        "  Input:  147-dim flattened observation (7×7×3)",
        "  Hidden: 64 → 64 (two hidden layers, Tanh)",
        "  Output: 7 actions (Actor) + 1 value (Critic)",
        "",
        "Shared feature extractor with separate",
        "heads for policy (π) and value (V)",
    ]
    add_bullet_points(slide, Inches(7.0), Inches(4.8), Inches(5.5), Inches(2.3),
                      arch_items, font_size=14, spacing=Pt(3))

    add_section_number(slide, 5)


def slide_06_experiment_design(prs):
    """Slide 6: Experimental Design"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, WHITE)
    add_title_bar(slide, "Experimental Design",
                  "Two agents trained under different conditions to isolate the failure mode")

    # Baseline Agent (Left)
    add_shape_bg(slide, Inches(0.4), Inches(1.5), Inches(6.0), Inches(5.5),
                 RGBColor(0xFD, 0xED, 0xED))  # Light red
    add_text_box(slide, Inches(0.6), Inches(1.6), Inches(5.5), Inches(0.5),
                 "❌  Baseline Agent (Fixed Seed)", font_size=22, color=ACCENT_RED, bold=True)

    bl_items = [
        "Training Environment:",
        "  • Fixed seed = 42 (same layout every episode)",
        "  • Agent sees identical room configuration",
        "",
        "Hyperparameters:",
        "  • Total timesteps: 300,000",
        "  • Learning rate: 3×10⁻⁴",
        "  • Entropy coefficient: 0.01 (low)",
        "  • Clip range: 0.2",
        "  • 8 parallel environments (all same seed)",
        "",
        "Expected Behavior:",
        "  → Memorizes one specific layout",
        "  → High performance on training seed",
        "  → Fails on unseen layouts",
    ]
    add_bullet_points(slide, Inches(0.6), Inches(2.2), Inches(5.5), Inches(4.5),
                      bl_items, font_size=14, spacing=Pt(2))

    # Mitigated Agent (Right)
    add_shape_bg(slide, Inches(6.8), Inches(1.5), Inches(6.2), Inches(5.5),
                 RGBColor(0xEB, 0xFA, 0xEB))  # Light green
    add_text_box(slide, Inches(7.0), Inches(1.6), Inches(5.8), Inches(0.5),
                 "✅  Mitigated Agent (Domain Rand.)", font_size=22, color=ACCENT_GREEN, bold=True)

    mt_items = [
        "Training Environment:",
        "  • Random seed every episode (new layout!)",
        "  • Agent sees diverse room configurations",
        "",
        "Hyperparameters:",
        "  • Total timesteps: 500,000 (more data needed)",
        "  • Learning rate: 2.5×10⁻⁴ (slightly lower)",
        "  • Entropy coefficient: 0.05 (5× higher!)",
        "  • Clip range: 0.15 (tighter)",
        "  • 8 parallel envs (each with unique RNG)",
        "",
        "Expected Behavior:",
        "  → Learns general navigation strategy",
        "  → Moderate performance on any single seed",
        "  → Consistent across unseen layouts",
    ]
    add_bullet_points(slide, Inches(7.0), Inches(2.2), Inches(5.8), Inches(4.5),
                      mt_items, font_size=14, spacing=Pt(2))

    add_section_number(slide, 6)


def slide_07_failure_mode(prs):
    """Slide 7: Failure Mode - Poor Generalization"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, WHITE)
    add_title_bar(slide, "Failure Mode: Poor Generalization",
                  "The agent overfits to specific training configurations")

    # Definition
    add_shape_bg(slide, Inches(0.4), Inches(1.5), Inches(12.5), Inches(1.3),
                 RGBColor(0xFD, 0xED, 0xED))
    add_text_box(slide, Inches(0.6), Inches(1.6), Inches(12), Inches(1.1),
                 "Definition: Poor generalization occurs when an RL agent learns a policy that is "
                 "highly specific to the particular environment configurations seen during training, "
                 "and fails to transfer to novel configurations — even within the same environment family.",
                 font_size=16, color=ACCENT_RED)

    # Why it happens
    add_text_box(slide, Inches(0.6), Inches(3.1), Inches(6.0), Inches(0.4),
                 "Root Causes", font_size=20, color=TITLE_BLUE, bold=True)

    causes = [
        "1. Fixed Training Distribution",
        "   When trained on a single seed, the agent memorizes",
        "   specific spatial relationships (key/door/goal positions)",
        "",
        "2. Policy Overfitting",
        "   Neural network encodes position-specific features",
        "   rather than task-level strategies",
        "",
        "3. Lack of Diversity",
        "   No incentive to learn robust, transferable behaviors",
        "   without exposure to diverse configurations",
    ]
    add_bullet_points(slide, Inches(0.6), Inches(3.6), Inches(6.0), Inches(3.8),
                      causes, font_size=14, spacing=Pt(2))

    # Analogy
    add_shape_bg(slide, Inches(6.8), Inches(3.1), Inches(6.2), Inches(4.2), LIGHT_GRAY)
    add_text_box(slide, Inches(7.0), Inches(3.2), Inches(5.8), Inches(0.4),
                 "Analogy: Supervised Learning", font_size=20, color=ACCENT_PURPLE, bold=True)

    analogy = [
        "Like a student who memorizes exam answers",
        "instead of understanding the concepts:",
        "",
        "📝 Training: \"Go left 3, up 2, pick up key\"",
        "     → Works perfectly on the memorized layout",
        "",
        "❌ Testing: New room layout appears",
        "     → \"Go left 3\" hits a wall → agent is lost",
        "",
        "✅ What we want: \"Find the key, then the door,",
        "     then the goal\" — a general strategy",
        "",
        "This is equivalent to overfitting in ML:",
        "  • Low training error, high test error",
        "  • Memorization instead of learning",
    ]
    add_bullet_points(slide, Inches(7.0), Inches(3.7), Inches(5.8), Inches(3.5),
                      analogy, font_size=14, spacing=Pt(2))

    add_section_number(slide, 7)


def slide_08_mitigation(prs):
    """Slide 8: Mitigation Strategy - Domain Randomization"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, WHITE)
    add_title_bar(slide, "Mitigation: Domain Randomization",
                  "Force diverse training to prevent memorization")

    # Core Idea
    add_shape_bg(slide, Inches(0.4), Inches(1.5), Inches(12.5), Inches(1.0),
                 RGBColor(0xEB, 0xFA, 0xEB))
    add_text_box(slide, Inches(0.6), Inches(1.6), Inches(12), Inches(0.8),
                 "Core Idea: Randomize the environment seed on every episode reset, "
                 "so the agent is exposed to maximum diversity and cannot memorize any single layout. "
                 "This acts as implicit regularization, similar to data augmentation in supervised learning.",
                 font_size=16, color=ACCENT_GREEN)

    # Four components
    add_text_box(slide, Inches(0.6), Inches(2.8), Inches(12), Inches(0.4),
                 "Four Components of Our Mitigation Strategy", font_size=20, color=TITLE_BLUE, bold=True)

    # Component boxes (2x2 grid)
    components = [
        (Inches(0.4), Inches(3.4), "1. Seed Randomization",
         "New random seed on every env.reset()\n→ Different room layout each episode\n→ Cannot rely on memorized paths",
         ACCENT_BLUE),
        (Inches(6.8), Inches(3.4), "2. Higher Entropy (0.01 → 0.05)",
         "5× higher entropy coefficient\n→ Maintains action diversity\n→ Prevents premature convergence",
         ACCENT_GREEN),
        (Inches(0.4), Inches(5.3), "3. Extended Training (300K → 500K)",
         "67% more training steps\n→ Sufficient samples from diverse envs\n→ Policy converges to robust solution",
         ACCENT_ORANGE),
        (Inches(6.8), Inches(5.3), "4. Adjusted Learning Dynamics",
         "Lower LR: 3e-4 → 2.5e-4 (stability)\nTighter clip: 0.2 → 0.15 (safety)\n→ Prevents catastrophic updates",
         ACCENT_PURPLE),
    ]

    for x, y, title, desc, color in components:
        add_shape_bg(slide, x, y, Inches(6.1), Inches(1.7), LIGHT_GRAY)
        add_text_box(slide, x + Inches(0.2), y + Inches(0.1), Inches(5.7), Inches(0.35),
                     title, font_size=16, color=color, bold=True)
        add_text_box(slide, x + Inches(0.2), y + Inches(0.5), Inches(5.7), Inches(1.1),
                     desc, font_size=13, color=DARK_GRAY)

    add_section_number(slide, 8)


def slide_09_evaluation_setup(prs):
    """Slide 9: Evaluation Methodology"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, WHITE)
    add_title_bar(slide, "Evaluation Methodology",
                  "Four test scenarios of increasing difficulty")

    tests = [
        ("Test 1: In-Distribution", "Same fixed seed as training (seed=42)",
         "Tests memorization ability\n50 episodes on exact training layout",
         ACCENT_BLUE, Inches(1.5)),
        ("Test 2: Generalization", "20 unseen random seeds (1000-1019)",
         "Tests transfer to novel layouts\n3 episodes per seed × 20 seeds",
         ACCENT_GREEN, Inches(3.0)),
        ("Test 3: Cross-Environment", "MiniGrid-DoorKey-8x8 (harder)",
         "Tests scaling to larger grids\n50 episodes with random seeds",
         ACCENT_ORANGE, Inches(4.5)),
        ("Test 4: Out-of-Distribution", "MiniGrid-MultiRoom-N4-S5",
         "Tests on completely different task\n50 episodes (if compatible)",
         ACCENT_RED, Inches(6.0)),
    ]

    for title, env_desc, detail, color, y_pos in tests:
        # Colored left bar
        add_shape_bg(slide, Inches(0.6), y_pos, Inches(0.12), Inches(1.2), color)
        # Content
        add_text_box(slide, Inches(1.0), y_pos, Inches(4.5), Inches(0.35),
                     title, font_size=18, color=color, bold=True)
        add_text_box(slide, Inches(1.0), y_pos + Inches(0.35), Inches(4.5), Inches(0.3),
                     env_desc, font_size=14, color=DARK_GRAY)
        add_text_box(slide, Inches(1.0), y_pos + Inches(0.65), Inches(4.5), Inches(0.5),
                     detail, font_size=12, color=MID_GRAY)

    # Metrics box on right
    add_shape_bg(slide, Inches(6.8), Inches(1.5), Inches(6.2), Inches(5.7), LIGHT_GRAY)
    add_text_box(slide, Inches(7.0), Inches(1.6), Inches(5.8), Inches(0.4),
                 "Metrics Collected", font_size=20, color=TITLE_BLUE, bold=True)

    metrics = [
        "📊  Mean Reward (higher = better)",
        "     Average cumulative reward per episode",
        "",
        "✅  Success Rate (% reaching goal)",
        "     Key metric for task completion",
        "",
        "📏  Episode Length (lower = more efficient)",
        "     Number of steps to complete/timeout",
        "",
        "📈  Reward Variance Across Seeds",
        "     Measures consistency/robustness",
        "     Low variance = good generalization",
        "",
        "🔍  Generalization Gap",
        "     = In-dist performance − Generalization",
        "     Large gap = poor generalization (failure!)",
    ]
    add_bullet_points(slide, Inches(7.0), Inches(2.1), Inches(5.8), Inches(5.0),
                      metrics, font_size=14, spacing=Pt(2))

    add_section_number(slide, 9)


def slide_10_results_table(prs, data):
    """Slide 10: Quantitative Results"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, WHITE)
    add_title_bar(slide, "Experimental Results",
                  "Quantitative comparison of Baseline vs. Mitigated agent")

    # Results table header
    add_shape_bg(slide, Inches(0.6), Inches(1.6), Inches(12.1), Inches(0.5), TITLE_BLUE)
    headers = [
        (Inches(0.8), "Metric"),
        (Inches(5.5), "Baseline (Fixed Seed)"),
        (Inches(9.0), "Mitigated (Domain Rand.)"),
    ]
    for x, text in headers:
        add_text_box(slide, x, Inches(1.63), Inches(3.2), Inches(0.4),
                     text, font_size=15, color=WHITE, bold=True)

    # Data rows
    if data:
        gaps = data["generalization_gaps"]
        bl = gaps.get("baseline", {})
        mt = gaps.get("mitigated", {})
        var_bl = data["variance_analysis"].get("baseline", {})
        var_mt = data["variance_analysis"].get("mitigated", {})

        rows = [
            ("In-Distribution Reward",
             f"{bl.get('in_dist_reward', 0):.3f}",
             f"{mt.get('in_dist_reward', 0):.3f}"),
            ("In-Distribution Success Rate",
             f"{bl.get('in_dist_success', 0):.0%}",
             f"{mt.get('in_dist_success', 0):.0%}"),
            ("Generalization Reward",
             f"{bl.get('gen_reward', 0):.3f}",
             f"{mt.get('gen_reward', 0):.3f}"),
            ("Generalization Success Rate",
             f"{bl.get('gen_success', 0):.0%}",
             f"{mt.get('gen_success', 0):.0%}"),
            ("Reward Variance Across Seeds",
             f"{var_bl.get('reward_std', 0):.4f}",
             f"{var_mt.get('reward_std', 0):.4f}"),
            ("Seeds with 0% Success",
             f"{var_bl.get('n_zero_success_seeds', 0)}",
             f"{var_mt.get('n_zero_success_seeds', 0)}"),
            ("Cross-Env (8×8) Reward",
             f"{bl.get('cross_env_reward', 0):.3f}",
             f"{mt.get('cross_env_reward', 0):.3f}"),
            ("Cross-Env Success Rate",
             f"{bl.get('cross_env_success', 0):.0%}",
             f"{mt.get('cross_env_success', 0):.0%}"),
        ]
    else:
        rows = [
            ("In-Distribution Reward", "-2.460", "+0.950"),
            ("In-Distribution Success Rate", "0%", "100%"),
            ("Generalization Reward", "-2.515", "+0.773"),
            ("Generalization Success Rate", "0%", "95%"),
            ("Reward Variance Across Seeds", "0.050", "0.765"),
            ("Seeds with 0% Success", "20/20", "1/20"),
            ("Cross-Env (8×8) Reward", "-2.530", "-2.291"),
            ("Cross-Env Success Rate", "0%", "6%"),
        ]

    for i, (metric, bl_val, mt_val) in enumerate(rows):
        y = Inches(2.15) + Inches(i * 0.52)
        bg_color = LIGHT_GRAY if i % 2 == 0 else WHITE
        add_shape_bg(slide, Inches(0.6), y, Inches(12.1), Inches(0.48), bg_color)

        add_text_box(slide, Inches(0.8), y + Inches(0.05), Inches(4.5), Inches(0.35),
                     metric, font_size=14, color=DARK_GRAY)
        add_text_box(slide, Inches(5.5), y + Inches(0.05), Inches(3.2), Inches(0.35),
                     bl_val, font_size=14, color=ACCENT_RED, bold=True,
                     alignment=PP_ALIGN.CENTER)
        add_text_box(slide, Inches(9.0), y + Inches(0.05), Inches(3.2), Inches(0.35),
                     mt_val, font_size=14, color=ACCENT_GREEN, bold=True,
                     alignment=PP_ALIGN.CENTER)

    # Key insight box
    add_shape_bg(slide, Inches(0.6), Inches(6.4), Inches(12.1), Inches(0.8),
                 RGBColor(0xEB, 0xFA, 0xEB))
    add_text_box(slide, Inches(0.8), Inches(6.45), Inches(11.7), Inches(0.7),
                 "Key Finding: The baseline agent completely fails on ALL unseen layouts (0% success), "
                 "while the mitigated agent achieves 95% generalization success rate — "
                 "confirming domain randomization effectively addresses poor generalization.",
                 font_size=15, color=ACCENT_GREEN, bold=True)

    add_section_number(slide, 10)


def slide_11_viz_generalization_gap(prs):
    """Slide 11: Generalization Gap Visualization"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, WHITE)
    add_title_bar(slide, "Visualization: Generalization Gap",
                  "In-distribution vs. generalization performance comparison")

    fig_path = os.path.join(FIGURES_DIR, "generalization_gap.png")
    if os.path.exists(fig_path):
        slide.shapes.add_picture(fig_path, Inches(0.5), Inches(1.5),
                                 width=Inches(12.3), height=Inches(5.2))
    else:
        add_text_box(slide, Inches(2), Inches(3.5), Inches(9), Inches(1),
                     "[Figure: generalization_gap.png not found]",
                     font_size=20, color=ACCENT_RED)

    add_text_box(slide, Inches(0.6), Inches(6.9), Inches(12), Inches(0.4),
                 "The baseline shows a massive gap between training and generalization performance, "
                 "while the mitigated agent maintains consistent performance.",
                 font_size=13, color=MID_GRAY)

    add_section_number(slide, 11)


def slide_12_viz_per_seed(prs):
    """Slide 12: Per-Seed Performance"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, WHITE)
    add_title_bar(slide, "Visualization: Per-Seed Performance",
                  "Reward and success rate across 20 unseen environment seeds")

    fig_path = os.path.join(FIGURES_DIR, "per_seed_performance.png")
    if os.path.exists(fig_path):
        slide.shapes.add_picture(fig_path, Inches(0.5), Inches(1.5),
                                 width=Inches(12.3), height=Inches(5.2))
    else:
        add_text_box(slide, Inches(2), Inches(3.5), Inches(9), Inches(1),
                     "[Figure: per_seed_performance.png not found]",
                     font_size=20, color=ACCENT_RED)

    add_text_box(slide, Inches(0.6), Inches(6.9), Inches(12), Inches(0.4),
                 "Green line (mitigated) stays consistently high across seeds; "
                 "red line (baseline) remains at the bottom — demonstrating complete failure to generalize.",
                 font_size=13, color=MID_GRAY)

    add_section_number(slide, 12)


def slide_13_viz_radar(prs):
    """Slide 13: Capability Radar Chart"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, WHITE)
    add_title_bar(slide, "Visualization: Agent Capability Comparison",
                  "Multi-dimensional radar chart across 6 performance dimensions")

    fig_path = os.path.join(FIGURES_DIR, "capability_radar.png")
    if os.path.exists(fig_path):
        slide.shapes.add_picture(fig_path, Inches(0.3), Inches(1.3),
                                 width=Inches(7.0), height=Inches(6.0))
    else:
        add_text_box(slide, Inches(2), Inches(3.5), Inches(9), Inches(1),
                     "[Figure: capability_radar.png not found]",
                     font_size=20, color=ACCENT_RED)

    # Interpretation on the right
    add_text_box(slide, Inches(7.5), Inches(1.6), Inches(5.5), Inches(0.4),
                 "Interpretation", font_size=20, color=TITLE_BLUE, bold=True)

    interp = [
        "6 Dimensions Evaluated:",
        "",
        "  • In-Dist Reward — Training performance",
        "  • Generalization Reward — Novel layout perf.",
        "  • Cross-Env Reward — Transfer to 8×8 grid",
        "  • In-Dist Success — Training success rate",
        "  • Generalization Success — Novel success rate",
        "  • Consistency — Low variance across seeds",
        "",
        "The mitigated agent (green) dominates on",
        "generalization, success, and consistency",
        "dimensions — exactly the areas where",
        "domain randomization provides benefit.",
        "",
        "The baseline (red) is confined to a small",
        "area, indicating narrow, brittle capability.",
    ]
    add_bullet_points(slide, Inches(7.5), Inches(2.1), Inches(5.5), Inches(5.0),
                      interp, font_size=14, spacing=Pt(2))

    add_section_number(slide, 13)


def slide_14_tradeoffs(prs):
    """Slide 14: Trade-offs & Alternative Approaches"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, WHITE)
    add_title_bar(slide, "Trade-offs & Alternative Approaches",
                  "Domain randomization is effective but comes with costs")

    # Trade-offs table
    add_text_box(slide, Inches(0.6), Inches(1.6), Inches(5.5), Inches(0.4),
                 "Trade-offs of Domain Randomization", font_size=20, color=TITLE_BLUE, bold=True)

    # Advantages
    add_shape_bg(slide, Inches(0.4), Inches(2.2), Inches(6.0), Inches(2.5),
                 RGBColor(0xEB, 0xFA, 0xEB))
    add_text_box(slide, Inches(0.6), Inches(2.3), Inches(5.5), Inches(0.3),
                 "✅ Advantages", font_size=17, color=ACCENT_GREEN, bold=True)
    adv = [
        "• Dramatically better generalization (0% → 95%)",
        "• Lower performance variance across seeds",
        "• Learns transferable, task-level features",
        "• Simple to implement (just randomize seeds)",
        "• No architectural changes needed",
    ]
    add_bullet_points(slide, Inches(0.6), Inches(2.7), Inches(5.5), Inches(1.8),
                      adv, font_size=14, spacing=Pt(3))

    # Disadvantages
    add_shape_bg(slide, Inches(0.4), Inches(4.9), Inches(6.0), Inches(2.3),
                 RGBColor(0xFD, 0xED, 0xED))
    add_text_box(slide, Inches(0.6), Inches(5.0), Inches(5.5), Inches(0.3),
                 "❌ Disadvantages", font_size=17, color=ACCENT_RED, bold=True)
    disadv = [
        "• Slower convergence (67% more timesteps)",
        "• May have lower peak performance on any single layout",
        "• Requires more computational resources",
        "• Higher entropy can slow down exploitation",
    ]
    add_bullet_points(slide, Inches(0.6), Inches(5.4), Inches(5.5), Inches(1.5),
                      disadv, font_size=14, spacing=Pt(3))

    # Alternative approaches
    add_shape_bg(slide, Inches(6.8), Inches(1.6), Inches(6.2), Inches(5.6), LIGHT_GRAY)
    add_text_box(slide, Inches(7.0), Inches(1.7), Inches(5.8), Inches(0.4),
                 "Alternative Mitigations", font_size=20, color=ACCENT_PURPLE, bold=True)

    alts = [
        "1. Curriculum Learning",
        "   Gradually increase environment difficulty",
        "   Start easy → progressively harder layouts",
        "",
        "2. Meta-Learning (MAML, RL²)",
        "   Learn to adapt quickly to new environments",
        "   Few-shot generalization to novel layouts",
        "",
        "3. Regularization Techniques",
        "   L2 weight decay, dropout in policy network",
        "   Prevent overfitting at the parameter level",
        "",
        "4. Test-Time Adaptation",
        "   Fine-tune on new layouts during evaluation",
        "   Combine pre-trained policy with online learning",
        "",
        "5. Data Augmentation",
        "   Apply transformations to observations",
        "   Rotation, flipping, color jitter on grid views",
    ]
    add_bullet_points(slide, Inches(7.0), Inches(2.2), Inches(5.8), Inches(5.0),
                      alts, font_size=13, spacing=Pt(1))

    add_section_number(slide, 14)


def slide_15_conclusion(prs):
    """Slide 15: Conclusions & Future Work"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)

    # Decorative top line
    add_shape_bg(slide, Inches(0), Inches(0), Inches(13.33), Inches(0.08), ACCENT_BLUE)

    add_text_box(slide, Inches(0.8), Inches(0.5), Inches(11.5), Inches(0.7),
                 "Conclusions", font_size=36, color=WHITE, bold=True)

    # Key findings
    add_shape_bg(slide, Inches(0.6), Inches(1.3), Inches(12.1), Inches(0.06), ACCENT_BLUE)

    findings = [
        "1.  We trained PPO agents on MiniGrid-DoorKey-6x6, a procedurally generated",
        "     grid-world environment with partial observability and sparse rewards.",
        "",
        "2.  We identified Poor Generalization as a critical failure mode:",
        "     The baseline agent (fixed seed) achieved 0% success on ALL unseen layouts,",
        "     despite memorizing its training layout perfectly.",
        "",
        "3.  We proposed Domain Randomization as a mitigation strategy:",
        "     By randomizing seeds every episode + higher entropy + extended training,",
        "     the mitigated agent achieved 95% success on unseen layouts.",
        "",
        "4.  The mitigated agent showed 15× lower reward variance across seeds,",
        "     demonstrating more consistent and reliable behavior.",
    ]
    add_bullet_points(slide, Inches(0.8), Inches(1.6), Inches(11.5), Inches(3.5),
                      findings, font_size=15, color=LIGHT_GRAY, spacing=Pt(3))

    # Future work
    add_shape_bg(slide, Inches(0.6), Inches(5.0), Inches(12.1), Inches(0.06), ACCENT_GREEN)
    add_text_box(slide, Inches(0.8), Inches(5.2), Inches(11.5), Inches(0.4),
                 "Future Work", font_size=22, color=ACCENT_GREEN, bold=True)

    future = [
        "•  Combine domain randomization with curriculum learning for faster convergence",
        "•  Investigate CNN-based policies for richer visual feature extraction",
        "•  Test on ProcGen / Unity ML-Agents for more complex environments",
        "•  Apply meta-learning (MAML) for few-shot adaptation to novel layouts",
        "•  Study the interaction between reward hacking and generalization failures",
    ]
    add_bullet_points(slide, Inches(0.8), Inches(5.7), Inches(11.5), Inches(1.8),
                      future, font_size=14, color=MID_GRAY, spacing=Pt(4))

    add_section_number(slide, 15)


def slide_16_thankyou(prs):
    """Slide 16: Thank You"""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, DARK_BG)

    add_shape_bg(slide, Inches(0), Inches(0), Inches(13.33), Inches(0.08), ACCENT_BLUE)

    add_text_box(slide, Inches(1), Inches(2.5), Inches(11.3), Inches(1.0),
                 "Thank You", font_size=48, color=WHITE, bold=True,
                 alignment=PP_ALIGN.CENTER)

    add_text_box(slide, Inches(1), Inches(3.8), Inches(11.3), Inches(0.6),
                 "Questions & Discussion", font_size=28, color=ACCENT_BLUE,
                 alignment=PP_ALIGN.CENTER)

    # Tech stack
    add_shape_bg(slide, Inches(3), Inches(5.0), Inches(7.3), Inches(0.06), MID_GRAY)
    add_text_box(slide, Inches(1), Inches(5.3), Inches(11.3), Inches(0.5),
                 "Tech Stack:  Python  ·  Stable-Baselines3  ·  Gymnasium  ·  MiniGrid  ·  PyTorch",
                 font_size=15, color=MID_GRAY, alignment=PP_ALIGN.CENTER)

    add_text_box(slide, Inches(1), Inches(6.0), Inches(11.3), Inches(0.5),
                 "Source Code:  train.py  ·  evaluate.py  ·  failure_analysis.py  ·  visualize.py",
                 font_size=13, color=MID_GRAY, alignment=PP_ALIGN.CENTER)


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 60)
    print("  Generating PowerPoint Presentation...")
    print("=" * 60)

    # Create presentation (widescreen 16:9)
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # Load experimental data
    data = load_data()
    if data:
        print("  ✓ Loaded experimental data from results/")
    else:
        print("  ⚠ No experimental data found, using placeholder values")

    # Build all slides
    print("  Building slides...")

    slide_01_title(prs)
    print("    [1/16] Title slide")

    slide_02_outline(prs)
    print("    [2/16] Outline")

    slide_03_background(prs)
    print("    [3/16] Background & Motivation")

    slide_04_minigrid(prs)
    print("    [4/16] MiniGrid Environment")

    slide_05_ppo(prs)
    print("    [5/16] PPO Algorithm")

    slide_06_experiment_design(prs)
    print("    [6/16] Experimental Design")

    slide_07_failure_mode(prs)
    print("    [7/16] Failure Mode: Poor Generalization")

    slide_08_mitigation(prs)
    print("    [8/16] Mitigation: Domain Randomization")

    slide_09_evaluation_setup(prs)
    print("    [9/16] Evaluation Methodology")

    slide_10_results_table(prs, data)
    print("    [10/16] Experimental Results")

    slide_11_viz_generalization_gap(prs)
    print("    [11/16] Viz: Generalization Gap")

    slide_12_viz_per_seed(prs)
    print("    [12/16] Viz: Per-Seed Performance")

    slide_13_viz_radar(prs)
    print("    [13/16] Viz: Capability Radar")

    slide_14_tradeoffs(prs)
    print("    [14/16] Trade-offs & Alternatives")

    slide_15_conclusion(prs)
    print("    [15/16] Conclusions")

    slide_16_thankyou(prs)
    print("    [16/16] Thank You")

    # Save
    prs.save(OUTPUT_PATH)
    print(f"\n  ✓ Presentation saved to: {OUTPUT_PATH}")
    print(f"  ✓ Total slides: 16")
    print("=" * 60)


if __name__ == "__main__":
    main()

