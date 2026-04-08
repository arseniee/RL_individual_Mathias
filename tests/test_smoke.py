from __future__ import annotations

import unittest

from tfb_rl.agents import MonteCarloControlAgent, SarsaLambdaAgent
from tfb_rl.config import EnvironmentConfig, TrainingConfig
from tfb_rl.experiments import evaluate_agent, run_training


class SmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.environment = EnvironmentConfig()
        self.training = TrainingConfig(
            num_episodes=3,
            max_steps_per_episode=30,
            evaluation_episodes=2,
            seed=11,
        )

    def test_monte_carlo_training_smoke(self) -> None:
        run = run_training(MonteCarloControlAgent(seed=11), self.environment, self.training)
        self.assertEqual(len(run.history), self.training.num_episodes)
        self.assertGreaterEqual(run.evaluation.mean_return, 0.0)

    def test_sarsa_lambda_training_smoke(self) -> None:
        run = run_training(SarsaLambdaAgent(seed=17), self.environment, self.training)
        self.assertEqual(len(run.history), self.training.num_episodes)
        self.assertGreaterEqual(run.evaluation.mean_return, 0.0)

    def test_evaluation_smoke(self) -> None:
        agent = MonteCarloControlAgent(seed=5)
        run_training(agent, self.environment, self.training)
        summary = evaluate_agent(
            agent,
            self.environment,
            episodes=2,
            max_steps=20,
            seed=19,
        )
        self.assertEqual(summary.episodes, 2)


if __name__ == "__main__":
    unittest.main()

