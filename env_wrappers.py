#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
env_wrappers.py — Custom Gymnasium Wrappers for MiniGrid
=========================================================

MiniGrid returns observations as dictionaries with an ``'image'`` key
holding a partially observable **7 × 7 × 3** grid encoding.  Raw dict
observations are incompatible with Stable-Baselines3's MLP policy, so
we apply a chain of wrappers to transform them:

    gym.make()
      → ImgObsWrapper       (dict → 7×7×3 ndarray)
      → FixedSeedWrapper    OR  DomainRandomizationWrapper
      → RewardShapingWrapper
      → FlatObsWrapper      (7×7×3 → 147-dim float32 vector)

Each wrapper serves a specific experimental purpose:

* **FlatObsWrapper** — flatten for MLP compatibility.
* **FixedSeedWrapper** — lock the seed to demonstrate *overfitting*.
* **RewardShapingWrapper** — add dense signals to sparse MiniGrid rewards.
* **DomainRandomizationWrapper** — randomize seeds as *mitigation*.
* **make_env()** — factory that assembles the full wrapper stack.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from minigrid.wrappers import ImgObsWrapper

from config import MAX_EPISODE_STEPS


# ====================================================================
# Wrapper 1: Observation Flattening
# ====================================================================

class FlatObsWrapper(gym.ObservationWrapper):
    """Flatten the MiniGrid image observation into a 1-D float vector.

    MiniGrid's ``ImgObsWrapper`` yields a ``(7, 7, 3)`` uint8 array.
    SB3's ``MlpPolicy`` expects a flat ``Box`` space, so we reshape
    ``7 × 7 × 3 = 147`` elements into ``(147,)`` float32.

    Parameters
    ----------
    env : gym.Env
        A MiniGrid environment already wrapped with ``ImgObsWrapper``.
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        img_space = env.observation_space
        flat_size = int(np.prod(img_space.shape))  # 7 * 7 * 3 = 147
        self.observation_space = spaces.Box(
            low=0.0, high=255.0, shape=(flat_size,), dtype=np.float32,
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        """Flatten and cast to float32."""
        return obs.flatten().astype(np.float32)


# ====================================================================
# Wrapper 2: Fixed-Seed Control (for demonstrating overfitting)
# ====================================================================

class FixedSeedWrapper(gym.Wrapper):
    """Force the environment to reset with the **same** seed every episode.

    This wrapper is the mechanism behind the *baseline* agent's poor
    generalization: by seeing an identical room layout on every reset,
    the policy can memorize a position-specific trajectory rather than
    learning a general navigation strategy.

    Parameters
    ----------
    env : gym.Env
        Wrapped MiniGrid environment.
    seed : int
        The seed that will be injected into every ``reset()`` call.
    """

    def __init__(self, env: gym.Env, seed: int = 42) -> None:
        super().__init__(env)
        self._fixed_seed: int = seed

    def reset(self, **kwargs: Any) -> tuple:
        """Override reset to always use the stored fixed seed."""
        kwargs["seed"] = self._fixed_seed
        return self.env.reset(**kwargs)


# ====================================================================
# Wrapper 3: Reward Shaping (dense signals for sparse MiniGrid)
# ====================================================================

class RewardShapingWrapper(gym.Wrapper):
    """Add auxiliary reward signals to accelerate learning.

    MiniGrid's default reward is *sparse*: the agent receives a positive
    reward **only** upon reaching the goal, and zero otherwise.  Sparse
    rewards make credit assignment extremely difficult for PPO.

    This wrapper injects two dense signals:

    1. **Step penalty** (``-0.01`` per step) — encourages the agent to
       reach the goal quickly instead of wandering.
    2. **Key-pickup bonus** (``+0.1``, once) — rewards the critical
       sub-goal of picking up the key, guiding exploration.

    Parameters
    ----------
    env : gym.Env
        Wrapped MiniGrid environment.
    step_penalty : float
        Negative reward added on every step (default ``-0.01``).
    pickup_bonus : float
        One-time bonus when the agent first picks up the key (default ``0.1``).
    """

    def __init__(
        self,
        env: gym.Env,
        step_penalty: float = -0.01,
        pickup_bonus: float = 0.1,
    ) -> None:
        super().__init__(env)
        self._step_penalty: float = step_penalty
        self._pickup_bonus: float = pickup_bonus
        self._carrying: bool = False  # tracks whether key has been picked up

    def reset(self, **kwargs: Any) -> tuple:
        obs, info = self.env.reset(**kwargs)
        self._carrying = False  # reset tracking flag for new episode
        return obs, info

    def step(self, action: int) -> tuple:
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Dense signal 1: small penalty every step → encourages efficiency
        shaped_reward: float = reward + self._step_penalty

        # Dense signal 2: one-time bonus for picking up the key
        if (
            hasattr(self.unwrapped, "carrying")
            and self.unwrapped.carrying
            and not self._carrying
        ):
            shaped_reward += self._pickup_bonus
            self._carrying = True  # only award once per episode

        return obs, shaped_reward, terminated, truncated, info


# ====================================================================
# Wrapper 4: Domain Randomization (mitigation strategy)
# ====================================================================

class DomainRandomizationWrapper(gym.Wrapper):
    """Randomize the environment seed on every ``reset()``.

    This is the **core mitigation** against poor generalization.  By
    generating a fresh random seed each episode, the agent is exposed to
    a vast diversity of procedural layouts and *cannot* memorize any
    single one.  It must instead learn general-purpose strategies such as
    "find key → open door → reach goal".

    Parameters
    ----------
    env : gym.Env
        Wrapped MiniGrid environment.
    rng : numpy.random.Generator or None
        Random number generator.  Each parallel worker should receive a
        generator seeded with a unique value (via ``rank``) to ensure
        independent randomness across sub-processes.
    """

    def __init__(
        self,
        env: gym.Env,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__(env)
        self._rng: np.random.Generator = rng or np.random.default_rng()

    def reset(self, **kwargs: Any) -> tuple:
        """Inject a fresh random seed before delegating to the inner env."""
        kwargs["seed"] = int(self._rng.integers(0, 2**31))
        return self.env.reset(**kwargs)


# ====================================================================
# Factory Function
# ====================================================================

def make_env(
    env_id: str,
    fixed_seed: Optional[int] = None,
    use_reward_shaping: bool = True,
    use_domain_randomization: bool = False,
    rank: int = 0,
) -> Callable[[], gym.Env]:
    """Create a fully wrapped MiniGrid environment (lazy factory).

    Returns a **callable** (closure) that, when invoked, builds and
    returns the environment.  This deferred construction is required by
    ``SubprocVecEnv``, which spawns each env inside a child process.

    Wrapper application order
    -------------------------
    1. ``gym.make()``            — raw MiniGrid env
    2. ``ImgObsWrapper``         — dict obs → image-only obs
    3. Seed control wrapper      — ``FixedSeed`` *or* ``DomainRandomization``
    4. ``RewardShapingWrapper``  — dense reward signals
    5. ``FlatObsWrapper``        — 3-D image → 1-D vector  (must be last)

    Parameters
    ----------
    env_id : str
        Gymnasium environment ID (e.g. ``"MiniGrid-DoorKey-6x6-v0"``).
    fixed_seed : int or None
        If provided, every episode resets with this seed (overfitting mode).
    use_reward_shaping : bool
        Whether to add step penalties and pickup bonuses.
    use_domain_randomization : bool
        Whether to randomize the seed on every reset (mitigation mode).
    rank : int
        Sub-process index; used to seed the RNG uniquely per worker.

    Returns
    -------
    Callable[[], gym.Env]
        A zero-argument callable that constructs the wrapped environment.
    """

    def _init() -> gym.Env:
        # Step 1: Create the base MiniGrid environment
        env = gym.make(env_id, max_episode_steps=MAX_EPISODE_STEPS)

        # Step 2: Extract image observation from the dict observation
        env = ImgObsWrapper(env)

        # Step 3: Apply seed-control strategy (mutually exclusive)
        if fixed_seed is not None:
            env = FixedSeedWrapper(env, seed=fixed_seed)
        elif use_domain_randomization:
            env = DomainRandomizationWrapper(
                env, rng=np.random.default_rng(seed=rank * 1000),
            )

        # Step 4: (Optional) reward shaping for faster learning
        if use_reward_shaping:
            env = RewardShapingWrapper(env)

        # Step 5: Flatten observation for MLP policy (must be outermost)
        env = FlatObsWrapper(env)

        return env

    return _init
