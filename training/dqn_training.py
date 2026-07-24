"""
DQN training for the Igisoro environment.

Ten predefined hyperparameter experiments, run one at a time:

    uv run python -m training.dqn_training --run 1
    uv run python -m training.dqn_training --run 2
    ...

Run 1 is the baseline. Every other run changes exactly one setting
against the baseline so the effect of each hyperparameter can be
attributed cleanly in the report:

    2, 3   learning rate up / down
    4, 5   gamma down / up
    6, 7   replay buffer smaller / larger
    8      batch size larger
    9      longer exploration, higher final epsilon
    10     slower target network updates

Each run saves its model to models/dqn/, appends a row to
logs/dqn/results.csv (the report table), writes a Monitor CSV for the
reward curves, and a metrics CSV with the training loss curve.
"""

import argparse
import os
import time

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from environment.custom_env import IgisoroEnv
from training.common import (
    MetricsCallback,
    append_results_row,
    evaluate,
    sb3_predict_fn,
)

TIMESTEPS = 150_000

EXPERIMENTS = {
    1:  dict(learning_rate=1e-4, gamma=0.99,  buffer_size=50_000,  batch_size=64,  exploration_fraction=0.3, exploration_final_eps=0.05, target_update_interval=1_000),
    2:  dict(learning_rate=1e-3, gamma=0.99,  buffer_size=50_000,  batch_size=64,  exploration_fraction=0.3, exploration_final_eps=0.05, target_update_interval=1_000),
    3:  dict(learning_rate=1e-5, gamma=0.99,  buffer_size=50_000,  batch_size=64,  exploration_fraction=0.3, exploration_final_eps=0.05, target_update_interval=1_000),
    4:  dict(learning_rate=1e-4, gamma=0.90,  buffer_size=50_000,  batch_size=64,  exploration_fraction=0.3, exploration_final_eps=0.05, target_update_interval=1_000),
    5:  dict(learning_rate=1e-4, gamma=0.999, buffer_size=50_000,  batch_size=64,  exploration_fraction=0.3, exploration_final_eps=0.05, target_update_interval=1_000),
    6:  dict(learning_rate=1e-4, gamma=0.99,  buffer_size=5_000,   batch_size=64,  exploration_fraction=0.3, exploration_final_eps=0.05, target_update_interval=1_000),
    7:  dict(learning_rate=1e-4, gamma=0.99,  buffer_size=200_000, batch_size=64,  exploration_fraction=0.3, exploration_final_eps=0.05, target_update_interval=1_000),
    8:  dict(learning_rate=1e-4, gamma=0.99,  buffer_size=50_000,  batch_size=256, exploration_fraction=0.3, exploration_final_eps=0.05, target_update_interval=1_000),
    9:  dict(learning_rate=1e-4, gamma=0.99,  buffer_size=50_000,  batch_size=64,  exploration_fraction=0.6, exploration_final_eps=0.10, target_update_interval=1_000),
    10: dict(learning_rate=1e-4, gamma=0.99,  buffer_size=50_000,  batch_size=64,  exploration_fraction=0.3, exploration_final_eps=0.05, target_update_interval=10_000),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=int, required=True,
                        choices=EXPERIMENTS.keys())
    parser.add_argument("--timesteps", type=int, default=TIMESTEPS)
    args = parser.parse_args()

    params = EXPERIMENTS[args.run]
    run_name = f"dqn_run_{args.run}"
    os.makedirs("models/dqn", exist_ok=True)
    os.makedirs("logs/dqn", exist_ok=True)

    env = Monitor(IgisoroEnv(), filename=f"logs/dqn/{run_name}_monitor")

    model = DQN(
        "MlpPolicy",
        env,
        seed=args.run,
        verbose=1,
        **params,
    )

    start = time.time()
    model.learn(
        total_timesteps=args.timesteps,
        callback=MetricsCallback(f"logs/dqn/{run_name}_metrics.csv"),
    )
    minutes = (time.time() - start) / 60

    model.save(f"models/dqn/{run_name}")
    results = evaluate(sb3_predict_fn(model))
    append_results_row(
        "logs/dqn/results.csv", args.run, params, args.timesteps, minutes,
        results,
    )

    print(f"\n{run_name} finished in {minutes:.1f} minutes")
    for k, v in results.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
