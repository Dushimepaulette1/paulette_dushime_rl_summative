"""
Shared utilities for all training scripts: a common evaluator and a
callback that logs SB3 training metrics (loss, entropy, value loss) to
CSV so the report figures can be drawn with matplotlib.
"""

import csv
import os

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from environment.custom_env import IgisoroEnv

EVAL_EPISODES = 200


def evaluate(predict_fn, episodes=EVAL_EPISODES, seed=123):
    """
    Evaluate a policy given predict_fn(obs) -> action.

    Returns win/loss/draw rates against the random opponent, the number
    of illegal move attempts, and mean episode reward. Uses a fixed seed
    so all algorithms are compared on the same evaluation conditions.
    """
    env = IgisoroEnv()
    env.reset(seed=seed)
    wins = losses = draws = illegals = 0
    rewards = []
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        total = 0.0
        while not done:
            action = predict_fn(obs)
            obs, reward, done, _, info = env.step(action)
            total += reward
            if info.get("illegal"):
                illegals += 1
        rewards.append(total)
        if env.game.winner == 0:
            wins += 1
        elif env.game.winner == 1:
            losses += 1
        else:
            draws += 1
    return {
        "win_rate": wins / episodes,
        "loss_rate": losses / episodes,
        "draw_rate": draws / episodes,
        "illegal_attempts": illegals,
        "mean_reward": float(np.mean(rewards)),
    }


def sb3_predict_fn(model):
    def predict(obs):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)
    return predict


def append_results_row(csv_path, run, params, timesteps, minutes, results):
    """Append one experiment's results to the algorithm's results CSV."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(
                ["run"] + list(params.keys())
                + ["timesteps", "train_minutes"] + list(results.keys())
            )
        writer.writerow(
            [run] + list(params.values())
            + [timesteps, round(minutes, 1)]
            + [round(v, 4) if isinstance(v, float) else v
               for v in results.values()]
        )


class MetricsCallback(BaseCallback):
    """
    Logs SB3 internal training metrics to CSV after every update so we
    can plot DQN loss curves and PPO/A2C entropy curves for the report.
    """

    KEYS = [
        "train/loss",
        "train/entropy_loss",
        "train/value_loss",
        "train/policy_gradient_loss",
        "train/policy_loss",
    ]

    def __init__(self, csv_path):
        super().__init__()
        self.csv_path = csv_path
        self._header_written = False

    def _log_row(self):
        values = self.model.logger.name_to_value
        row = {"timesteps": self.num_timesteps}
        found = False
        for key in self.KEYS:
            if key in values:
                row[key.split("/")[1]] = float(values[key])
                found = True
        if not found:
            return
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        write_header = not os.path.exists(self.csv_path)
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["timesteps"]
                + [k.split("/")[1] for k in self.KEYS],
            )
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def _on_rollout_end(self):
        self._log_row()

    def _on_step(self):
        # For DQN (no rollout phases), log every 1000 steps.
        if self.num_timesteps % 1000 == 0:
            self._log_row()
        return True
