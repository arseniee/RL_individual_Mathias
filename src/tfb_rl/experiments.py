from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

from tfb_rl.agents import EpisodeStats, TabularControlAgent
from tfb_rl.config import EnvironmentConfig, TrainingConfig
from tfb_rl.env import make_env, set_global_seed, state_from_observation


@dataclass(slots=True)
class EvaluationSummary:
    episodes: int
    mean_return: float
    std_return: float
    mean_score: float
    std_score: float


@dataclass(slots=True)
class TrainingRun:
    agent_name: str
    environment: EnvironmentConfig
    training: TrainingConfig
    history: list[EpisodeStats]
    evaluation: EvaluationSummary

    def to_dict(self) -> dict:
        return {
            "agent_name": self.agent_name,
            "environment": asdict(self.environment),
            "training": asdict(self.training),
            "history": [asdict(item) for item in self.history],
            "evaluation": asdict(self.evaluation),
        }


@dataclass(slots=True)
class SweepResult:
    parameter_name: str
    records: list[dict[str, float]]

    def to_dict(self) -> dict:
        return {
            "parameter_name": self.parameter_name,
            "records": self.records,
        }


def evaluate_agent(
    agent: TabularControlAgent,
    environment: EnvironmentConfig,
    *,
    episodes: int,
    max_steps: int,
    seed: int,
) -> EvaluationSummary:
    env = make_env(environment)
    returns: list[float] = []
    scores: list[int] = []
    try:
        for episode in range(episodes):
            episode_seed = seed + 50_000 + episode
            set_global_seed(episode_seed)
            observation, _ = env.reset(seed=episode_seed)
            state = state_from_observation(observation)
            total_reward = 0.0
            final_score = 0

            for _ in range(max_steps):
                action = agent.select_action(state, explore=False)
                next_observation, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                final_score = int(info.get("score", 0))
                state = state_from_observation(next_observation)
                if terminated or truncated:
                    break

            returns.append(total_reward)
            scores.append(final_score)
    finally:
        env.close()

    return EvaluationSummary(
        episodes=episodes,
        mean_return=float(np.mean(returns)),
        std_return=float(np.std(returns)),
        mean_score=float(np.mean(scores)),
        std_score=float(np.std(scores)),
    )


def run_training(
    agent: TabularControlAgent,
    environment: EnvironmentConfig,
    training: TrainingConfig,
) -> TrainingRun:
    env = make_env(environment)
    history: list[EpisodeStats] = []
    try:
        for episode in range(training.num_episodes):
            history.append(
                agent.train_episode(
                    env,
                    episode=episode,
                    max_steps=training.max_steps_per_episode,
                )
            )
    finally:
        env.close()

    evaluation = evaluate_agent(
        agent,
        environment,
        episodes=training.evaluation_episodes,
        max_steps=training.max_steps_per_episode,
        seed=training.seed,
    )
    return TrainingRun(
        agent_name=agent.name,
        environment=environment,
        training=training,
        history=history,
        evaluation=evaluation,
    )


def run_parameter_sweep(
    builder: Callable[[float, int], TabularControlAgent],
    *,
    parameter_name: str,
    values: list[float],
    environment: EnvironmentConfig,
    training: TrainingConfig,
    base_seed: int,
) -> SweepResult:
    records: list[dict[str, float]] = []
    for index, value in enumerate(values):
        agent = builder(value, base_seed + (index * 1_000))
        run = run_training(agent, environment, training)
        records.append(
            {
                parameter_name: float(value),
                "mean_return": run.evaluation.mean_return,
                "mean_score": run.evaluation.mean_score,
            }
        )
    return SweepResult(parameter_name=parameter_name, records=records)


def evaluate_on_levels(
    agent: TabularControlAgent,
    environments: list[EnvironmentConfig],
    *,
    episodes: int,
    max_steps: int,
    seed: int,
) -> list[dict[str, float | str]]:
    records: list[dict[str, float | str]] = []
    for index, environment in enumerate(environments):
        summary = evaluate_agent(
            agent,
            environment,
            episodes=episodes,
            max_steps=max_steps,
            seed=seed + (index * 1_000),
        )
        records.append(
            {
                "environment": environment.label(),
                "mean_return": summary.mean_return,
                "std_return": summary.std_return,
                "mean_score": summary.mean_score,
                "std_score": summary.std_score,
            }
        )
    return records
