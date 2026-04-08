from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import DefaultDict

import numpy as np

from tfb_rl.env import State, set_global_seed, state_from_observation


@dataclass(slots=True)
class EpisodeStats:
    episode: int
    episode_return: float
    score: int
    steps: int
    epsilon: float


class TabularControlAgent:
    name = "tabular_control"

    def __init__(
        self,
        *,
        n_actions: int = 2,
        gamma: float = 0.99,
        epsilon: float = 0.1,
        epsilon_decay: float = 0.999,
        epsilon_min: float = 0.01,
        seed: int = 0,
    ) -> None:
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.q: DefaultDict[State, np.ndarray] = defaultdict(self._new_action_values)

    def _new_action_values(self) -> np.ndarray:
        return np.zeros(self.n_actions, dtype=float)

    def _episode_seed(self, episode: int, seed_offset: int = 0) -> int:
        return self.seed + seed_offset + episode

    def greedy_action(self, state: State) -> int:
        values = self.q[state]
        best_value = np.max(values)
        best_actions = np.flatnonzero(np.isclose(values, best_value))
        return int(self.rng.choice(best_actions))

    def select_action(self, state: State, *, explore: bool) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.greedy_action(state)

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def state_value(self, state: State) -> float:
        return float(np.max(self.q[state]))


class MonteCarloControlAgent(TabularControlAgent):
    name = "monte_carlo_control"

    def __init__(
        self,
        *,
        gamma: float = 0.99,
        epsilon: float = 0.2,
        epsilon_decay: float = 0.9995,
        epsilon_min: float = 0.02,
        seed: int = 0,
    ) -> None:
        super().__init__(
            gamma=gamma,
            epsilon=epsilon,
            epsilon_decay=epsilon_decay,
            epsilon_min=epsilon_min,
            seed=seed,
        )
        self.visit_counts: DefaultDict[State, np.ndarray] = defaultdict(self._new_action_values)

    def _update_from_episode(self, trajectory: list[tuple[State, int, float]]) -> None:
        if not trajectory:
            return

        returns = np.zeros(len(trajectory), dtype=float)
        cumulative_return = 0.0
        for index in range(len(trajectory) - 1, -1, -1):
            _, _, reward = trajectory[index]
            cumulative_return = reward + self.gamma * cumulative_return
            returns[index] = cumulative_return

        visited_pairs: set[tuple[State, int]] = set()
        for (state, action, _), episode_return in zip(trajectory, returns, strict=True):
            state_action = (state, action)
            if state_action in visited_pairs:
                continue
            visited_pairs.add(state_action)
            self.visit_counts[state][action] += 1.0
            step_size = 1.0 / self.visit_counts[state][action]
            self.q[state][action] += step_size * (episode_return - self.q[state][action])

    def train_episode(self, env, *, episode: int, max_steps: int) -> EpisodeStats:
        episode_seed = self._episode_seed(episode)
        set_global_seed(episode_seed)
        observation, _ = env.reset(seed=episode_seed)
        state = state_from_observation(observation)
        trajectory: list[tuple[State, int, float]] = []
        total_reward = 0.0
        final_score = 0

        for step in range(1, max_steps + 1):
            action = self.select_action(state, explore=True)
            next_observation, reward, terminated, truncated, info = env.step(action)
            trajectory.append((state, action, float(reward)))
            total_reward += float(reward)
            final_score = int(info.get("score", 0))
            state = state_from_observation(next_observation)
            if terminated or truncated:
                self._update_from_episode(trajectory)
                self.decay_epsilon()
                return EpisodeStats(
                    episode=episode,
                    episode_return=total_reward,
                    score=final_score,
                    steps=step,
                    epsilon=self.epsilon,
                )

        self._update_from_episode(trajectory)
        self.decay_epsilon()
        return EpisodeStats(
            episode=episode,
            episode_return=total_reward,
            score=final_score,
            steps=max_steps,
            epsilon=self.epsilon,
        )


class SarsaLambdaAgent(TabularControlAgent):
    name = "sarsa_lambda"

    def __init__(
        self,
        *,
        alpha: float = 0.15,
        gamma: float = 0.99,
        lambda_value: float = 0.9,
        epsilon: float = 0.15,
        epsilon_decay: float = 0.9995,
        epsilon_min: float = 0.02,
        seed: int = 0,
    ) -> None:
        super().__init__(
            gamma=gamma,
            epsilon=epsilon,
            epsilon_decay=epsilon_decay,
            epsilon_min=epsilon_min,
            seed=seed,
        )
        self.alpha = alpha
        self.lambda_value = lambda_value

    def train_episode(self, env, *, episode: int, max_steps: int) -> EpisodeStats:
        episode_seed = self._episode_seed(episode, seed_offset=10_000)
        set_global_seed(episode_seed)
        observation, _ = env.reset(seed=episode_seed)
        state = state_from_observation(observation)
        action = self.select_action(state, explore=True)
        traces: DefaultDict[State, np.ndarray] = defaultdict(self._new_action_values)
        total_reward = 0.0
        final_score = 0

        for step in range(1, max_steps + 1):
            next_observation, reward, terminated, truncated, info = env.step(action)
            next_state = state_from_observation(next_observation)
            total_reward += float(reward)
            final_score = int(info.get("score", 0))
            done = terminated or truncated

            td_target = float(reward)
            if not done:
                next_action = self.select_action(next_state, explore=True)
                td_target += self.gamma * self.q[next_state][next_action]
            else:
                next_action = 0

            td_error = td_target - self.q[state][action]
            traces[state][action] = 1.0

            for traced_state in list(traces.keys()):
                self.q[traced_state] += self.alpha * td_error * traces[traced_state]
                if done:
                    del traces[traced_state]
                    continue
                traces[traced_state] *= self.gamma * self.lambda_value
                if np.all(np.abs(traces[traced_state]) < 1e-8):
                    del traces[traced_state]

            if done:
                self.decay_epsilon()
                return EpisodeStats(
                    episode=episode,
                    episode_return=total_reward,
                    score=final_score,
                    steps=step,
                    epsilon=self.epsilon,
                )

            state = next_state
            action = next_action

        self.decay_epsilon()
        return EpisodeStats(
            episode=episode,
            episode_return=total_reward,
            score=final_score,
            steps=max_steps,
            epsilon=self.epsilon,
        )

