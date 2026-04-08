from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EnvironmentConfig:
    env_id: str = "TextFlappyBird-v0"
    height: int = 15
    width: int = 20
    pipe_gap: int = 4

    def gym_kwargs(self) -> dict[str, int]:
        return {
            "height": self.height,
            "width": self.width,
            "pipe_gap": self.pipe_gap,
        }

    def label(self) -> str:
        return f"{self.env_id} (h={self.height}, w={self.width}, gap={self.pipe_gap})"


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    num_episodes: int = 2000
    max_steps_per_episode: int = 1000
    evaluation_episodes: int = 50
    seed: int = 7

