from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Iterable

import gymnasium as gym
import numpy as np

from tfb_rl.config import EnvironmentConfig

State = tuple[int, int]


def ensure_text_flappy_bird_importable() -> None:
    try:
        import text_flappy_bird_gym  # noqa: F401
    except ImportError as exc:
        vendor_root = Path(__file__).resolve().parents[2] / ".tmp-text-flappy-bird-gym"
        if not vendor_root.exists():
            raise RuntimeError(
                "text_flappy_bird_gym is not importable and the local "
                "'.tmp-text-flappy-bird-gym' fallback is missing."
            ) from exc
        vendor_root_str = str(vendor_root)
        if vendor_root_str not in sys.path:
            sys.path.insert(0, vendor_root_str)
        import text_flappy_bird_gym  # noqa: F401


def make_env(config: EnvironmentConfig) -> gym.Env:
    ensure_text_flappy_bird_importable()
    return gym.make(config.env_id, **config.gym_kwargs())


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def state_from_observation(observation: Iterable[int]) -> State:
    x_dist, y_dist = observation
    return int(x_dist), int(y_dist)


def state_axes(config: EnvironmentConfig) -> tuple[list[int], list[int]]:
    player_x = int(config.width * 0.3)
    x_values = list(range(0, config.width - player_x))
    y_extent = config.height - (config.pipe_gap // 2) - 2
    y_values = list(range(-y_extent, y_extent + 1))
    return x_values, y_values


def enumerate_states(config: EnvironmentConfig) -> list[State]:
    x_values, y_values = state_axes(config)
    return [(x_value, y_value) for x_value in x_values for y_value in y_values]
