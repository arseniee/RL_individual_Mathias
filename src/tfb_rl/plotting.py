from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from tfb_rl.agents import TabularControlAgent
from tfb_rl.config import EnvironmentConfig
from tfb_rl.env import state_axes
from tfb_rl.experiments import SweepResult, TrainingRun


def moving_average(values: list[float], window: int) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if len(array) == 0:
        return array
    if window <= 1:
        return array
    window = min(window, len(array))
    cumulative = np.cumsum(array, dtype=float)
    result = np.empty_like(array)
    for index in range(len(array)):
        start = max(0, index - window + 1)
        count = index - start + 1
        window_sum = cumulative[index] - (cumulative[start - 1] if start > 0 else 0.0)
        result[index] = window_sum / count
    return result


def plot_training_histories(
    runs: list[TrainingRun],
    *,
    metric: str = "score",
    smoothing_window: int = 100,
) -> tuple[plt.Figure, plt.Axes]:
    figure, axis = plt.subplots(figsize=(10, 5))
    for run in runs:
        episodes = [item.episode for item in run.history]
        values = [float(getattr(item, metric)) for item in run.history]
        axis.plot(episodes, moving_average(values, smoothing_window), label=run.agent_name)
    axis.set_title(f"Training curves ({metric})")
    axis.set_xlabel("Episode")
    axis.set_ylabel(metric.replace("_", " ").title())
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    return figure, axis


def value_matrix(
    agent: TabularControlAgent,
    environment: EnvironmentConfig,
    *,
    action: int | None = None,
) -> tuple[np.ndarray, list[int], list[int]]:
    x_values, y_values = state_axes(environment)
    matrix = np.full((len(y_values), len(x_values)), np.nan, dtype=float)
    for x_index, x_value in enumerate(x_values):
        for y_index, y_value in enumerate(y_values):
            q_values = agent.q[(x_value, y_value)]
            value = np.max(q_values) if action is None else q_values[action]
            matrix[len(y_values) - 1 - y_index, x_index] = float(value)
    return matrix, x_values, y_values


def plot_value_function(
    agent: TabularControlAgent,
    environment: EnvironmentConfig,
    *,
    action: int | None = None,
    title: str | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    matrix, x_values, y_values = value_matrix(agent, environment, action=action)
    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, aspect="auto", cmap="viridis")
    axis.set_title(title or "State-value function")
    axis.set_xlabel("dx")
    axis.set_ylabel("dy")
    axis.set_xticks(range(len(x_values)))
    axis.set_xticklabels(x_values)
    axis.set_yticks(range(len(y_values)))
    axis.set_yticklabels(list(reversed(y_values)))
    figure.colorbar(image, ax=axis, label="Value")
    figure.tight_layout()
    return figure, axis


def plot_policy(
    agent: TabularControlAgent,
    environment: EnvironmentConfig,
    *,
    title: str = "Greedy policy",
) -> tuple[plt.Figure, plt.Axes]:
    x_values, y_values = state_axes(environment)
    matrix = np.zeros((len(y_values), len(x_values)), dtype=float)
    for x_index, x_value in enumerate(x_values):
        for y_index, y_value in enumerate(y_values):
            matrix[len(y_values) - 1 - y_index, x_index] = agent.greedy_action((x_value, y_value))

    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, aspect="auto", cmap="coolwarm", vmin=0, vmax=1)
    axis.set_title(title)
    axis.set_xlabel("dx")
    axis.set_ylabel("dy")
    axis.set_xticks(range(len(x_values)))
    axis.set_xticklabels(x_values)
    axis.set_yticks(range(len(y_values)))
    axis.set_yticklabels(list(reversed(y_values)))
    colorbar = figure.colorbar(image, ax=axis, ticks=[0, 1])
    colorbar.ax.set_yticklabels(["Idle", "Flap"])
    figure.tight_layout()
    return figure, axis


def plot_parameter_sweep(
    sweep: SweepResult,
    *,
    metric: str = "mean_score",
) -> tuple[plt.Figure, plt.Axes]:
    figure, axis = plt.subplots(figsize=(8, 5))
    x_values = [record[sweep.parameter_name] for record in sweep.records]
    y_values = [record[metric] for record in sweep.records]
    axis.plot(x_values, y_values, marker="o")
    axis.set_title(f"Parameter sweep: {sweep.parameter_name}")
    axis.set_xlabel(sweep.parameter_name)
    axis.set_ylabel(metric.replace("_", " ").title())
    axis.grid(alpha=0.3)
    figure.tight_layout()
    return figure, axis
