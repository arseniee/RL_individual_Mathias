from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from tfb_rl.agents import MonteCarloControlAgent, SarsaLambdaAgent
from tfb_rl.config import EnvironmentConfig, TrainingConfig
from tfb_rl.experiments import evaluate_on_levels, run_parameter_sweep, run_training
from tfb_rl.plotting import (
    plot_parameter_sweep,
    plot_policy,
    plot_training_histories,
    plot_value_function,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Text Flappy Bird RL experiments.")
    parser.add_argument("--episodes", type=int, default=1500, help="Training episodes per main agent.")
    parser.add_argument("--evaluation-episodes", type=int, default=50, help="Greedy evaluation episodes.")
    parser.add_argument("--max-steps", type=int, default=1000, help="Maximum steps per episode.")
    parser.add_argument("--seed", type=int, default=7, help="Base random seed.")
    parser.add_argument("--height", type=int, default=15, help="Environment height.")
    parser.add_argument("--width", type=int, default=20, help="Environment width.")
    parser.add_argument("--pipe-gap", type=int, default=4, help="Pipe-gap size.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory where summaries and figures are written.",
    )
    parser.add_argument(
        "--sweep-episodes",
        type=int,
        default=600,
        help="Episodes per parameter-sweep configuration.",
    )
    return parser.parse_args()


def save_json(path: Path, payload: dict | list) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    environment = EnvironmentConfig(height=args.height, width=args.width, pipe_gap=args.pipe_gap)
    training = TrainingConfig(
        num_episodes=args.episodes,
        max_steps_per_episode=args.max_steps,
        evaluation_episodes=args.evaluation_episodes,
        seed=args.seed,
    )
    sweep_training = TrainingConfig(
        num_episodes=args.sweep_episodes,
        max_steps_per_episode=args.max_steps,
        evaluation_episodes=max(20, args.evaluation_episodes // 2),
        seed=args.seed,
    )

    monte_carlo = MonteCarloControlAgent(seed=args.seed)
    sarsa_lambda = SarsaLambdaAgent(seed=args.seed + 1)

    monte_carlo_run = run_training(monte_carlo, environment, training)
    sarsa_lambda_run = run_training(sarsa_lambda, environment, training)

    epsilon_sweep = run_parameter_sweep(
        lambda value, seed: MonteCarloControlAgent(epsilon=value, seed=seed),
        parameter_name="epsilon",
        values=[0.05, 0.10, 0.20, 0.30],
        environment=environment,
        training=sweep_training,
        base_seed=args.seed + 100,
    )
    lambda_sweep = run_parameter_sweep(
        lambda value, seed: SarsaLambdaAgent(lambda_value=value, seed=seed),
        parameter_name="lambda",
        values=[0.40, 0.60, 0.80, 0.95],
        environment=environment,
        training=sweep_training,
        base_seed=args.seed + 200,
    )

    transfer_levels = [
        environment,
        EnvironmentConfig(height=args.height, width=args.width + 4, pipe_gap=args.pipe_gap),
        EnvironmentConfig(height=args.height + 2, width=args.width, pipe_gap=max(2, args.pipe_gap - 1)),
    ]
    transfer_results = {
        "monte_carlo_control": evaluate_on_levels(
            monte_carlo,
            transfer_levels,
            episodes=args.evaluation_episodes,
            max_steps=args.max_steps,
            seed=args.seed + 300,
        ),
        "sarsa_lambda": evaluate_on_levels(
            sarsa_lambda,
            transfer_levels,
            episodes=args.evaluation_episodes,
            max_steps=args.max_steps,
            seed=args.seed + 400,
        ),
    }

    save_json(output_dir / "monte_carlo_run.json", monte_carlo_run.to_dict())
    save_json(output_dir / "sarsa_lambda_run.json", sarsa_lambda_run.to_dict())
    save_json(output_dir / "epsilon_sweep.json", epsilon_sweep.to_dict())
    save_json(output_dir / "lambda_sweep.json", lambda_sweep.to_dict())
    save_json(output_dir / "transfer_results.json", transfer_results)
    save_json(
        output_dir / "experiment_manifest.json",
        {
            "environment": asdict(environment),
            "training": asdict(training),
            "sweep_training": asdict(sweep_training),
        },
    )

    figure, _ = plot_training_histories([monte_carlo_run, sarsa_lambda_run], metric="score")
    figure.savefig(output_dir / "training_scores.png", dpi=160)
    figure.clf()

    figure, _ = plot_training_histories([monte_carlo_run, sarsa_lambda_run], metric="episode_return")
    figure.savefig(output_dir / "training_returns.png", dpi=160)
    figure.clf()

    figure, _ = plot_value_function(monte_carlo, environment, title="Monte Carlo state values")
    figure.savefig(output_dir / "monte_carlo_values.png", dpi=160)
    figure.clf()

    figure, _ = plot_value_function(sarsa_lambda, environment, title="Sarsa(lambda) state values")
    figure.savefig(output_dir / "sarsa_lambda_values.png", dpi=160)
    figure.clf()

    figure, _ = plot_policy(monte_carlo, environment, title="Monte Carlo greedy policy")
    figure.savefig(output_dir / "monte_carlo_policy.png", dpi=160)
    figure.clf()

    figure, _ = plot_policy(sarsa_lambda, environment, title="Sarsa(lambda) greedy policy")
    figure.savefig(output_dir / "sarsa_lambda_policy.png", dpi=160)
    figure.clf()

    figure, _ = plot_parameter_sweep(epsilon_sweep)
    figure.savefig(output_dir / "epsilon_sweep.png", dpi=160)
    figure.clf()

    figure, _ = plot_parameter_sweep(lambda_sweep)
    figure.savefig(output_dir / "lambda_sweep.png", dpi=160)
    figure.clf()


if __name__ == "__main__":
    main()
