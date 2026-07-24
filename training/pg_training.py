"""
Policy gradient training for the Igisoro environment.

Covers three algorithms with 10 hyperparameter experiments each:

    uv run python -m training.pg_training --algo ppo --run 1
    uv run python -m training.pg_training --algo a2c --run 1
    uv run python -m training.pg_training --algo reinforce --run 1

PPO and A2C come from Stable Baselines3. REINFORCE is not included in
SB3, so it is implemented from scratch below with PyTorch (Monte Carlo
returns, optional baseline-free normalization, entropy bonus), logging
per-update entropy so the report's entropy curves can be plotted.

Experiment design mirrors the DQN script: run 1 is the baseline, each
other run varies one setting so effects are attributable.
"""

import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import A2C, PPO
from stable_baselines3.common.monitor import Monitor

from environment.custom_env import IgisoroEnv
from training.common import (
    MetricsCallback,
    append_results_row,
    evaluate,
    sb3_predict_fn,
)

TIMESTEPS = 150_000

PPO_EXPERIMENTS = {
    1:  dict(learning_rate=3e-4, gamma=0.99,  n_steps=2048, batch_size=64,  ent_coef=0.0,  clip_range=0.2, gae_lambda=0.95),
    2:  dict(learning_rate=1e-3, gamma=0.99,  n_steps=2048, batch_size=64,  ent_coef=0.0,  clip_range=0.2, gae_lambda=0.95),
    3:  dict(learning_rate=1e-5, gamma=0.99,  n_steps=2048, batch_size=64,  ent_coef=0.0,  clip_range=0.2, gae_lambda=0.95),
    4:  dict(learning_rate=3e-4, gamma=0.90,  n_steps=2048, batch_size=64,  ent_coef=0.0,  clip_range=0.2, gae_lambda=0.95),
    5:  dict(learning_rate=3e-4, gamma=0.99,  n_steps=2048, batch_size=64,  ent_coef=0.01, clip_range=0.2, gae_lambda=0.95),
    6:  dict(learning_rate=3e-4, gamma=0.99,  n_steps=2048, batch_size=64,  ent_coef=0.1,  clip_range=0.2, gae_lambda=0.95),
    7:  dict(learning_rate=3e-4, gamma=0.99,  n_steps=512,  batch_size=64,  ent_coef=0.0,  clip_range=0.2, gae_lambda=0.95),
    8:  dict(learning_rate=3e-4, gamma=0.99,  n_steps=8192, batch_size=64,  ent_coef=0.0,  clip_range=0.2, gae_lambda=0.95),
    9:  dict(learning_rate=3e-4, gamma=0.99,  n_steps=2048, batch_size=64,  ent_coef=0.0,  clip_range=0.1, gae_lambda=0.95),
    10: dict(learning_rate=3e-4, gamma=0.99,  n_steps=2048, batch_size=64,  ent_coef=0.0,  clip_range=0.2, gae_lambda=0.8),
}

A2C_EXPERIMENTS = {
    1:  dict(learning_rate=7e-4, gamma=0.99,  n_steps=5,   ent_coef=0.0,  vf_coef=0.5,  gae_lambda=1.0),
    2:  dict(learning_rate=3e-3, gamma=0.99,  n_steps=5,   ent_coef=0.0,  vf_coef=0.5,  gae_lambda=1.0),
    3:  dict(learning_rate=1e-4, gamma=0.99,  n_steps=5,   ent_coef=0.0,  vf_coef=0.5,  gae_lambda=1.0),
    4:  dict(learning_rate=7e-4, gamma=0.90,  n_steps=5,   ent_coef=0.0,  vf_coef=0.5,  gae_lambda=1.0),
    5:  dict(learning_rate=7e-4, gamma=0.999, n_steps=5,   ent_coef=0.0,  vf_coef=0.5,  gae_lambda=1.0),
    6:  dict(learning_rate=7e-4, gamma=0.99,  n_steps=20,  ent_coef=0.0,  vf_coef=0.5,  gae_lambda=1.0),
    7:  dict(learning_rate=7e-4, gamma=0.99,  n_steps=100, ent_coef=0.0,  vf_coef=0.5,  gae_lambda=1.0),
    8:  dict(learning_rate=7e-4, gamma=0.99,  n_steps=5,   ent_coef=0.01, vf_coef=0.5,  gae_lambda=1.0),
    9:  dict(learning_rate=7e-4, gamma=0.99,  n_steps=5,   ent_coef=0.0,  vf_coef=0.25, gae_lambda=1.0),
    10: dict(learning_rate=7e-4, gamma=0.99,  n_steps=5,   ent_coef=0.0,  vf_coef=0.5,  gae_lambda=0.9),
}

REINFORCE_EXPERIMENTS = {
    1:  dict(learning_rate=1e-3, gamma=0.99,  hidden=128, ent_coef=0.0,  normalize_returns=True),
    2:  dict(learning_rate=5e-3, gamma=0.99,  hidden=128, ent_coef=0.0,  normalize_returns=True),
    3:  dict(learning_rate=1e-4, gamma=0.99,  hidden=128, ent_coef=0.0,  normalize_returns=True),
    4:  dict(learning_rate=1e-3, gamma=0.90,  hidden=128, ent_coef=0.0,  normalize_returns=True),
    5:  dict(learning_rate=1e-3, gamma=0.999, hidden=128, ent_coef=0.0,  normalize_returns=True),
    6:  dict(learning_rate=1e-3, gamma=0.99,  hidden=32,  ent_coef=0.0,  normalize_returns=True),
    7:  dict(learning_rate=1e-3, gamma=0.99,  hidden=512, ent_coef=0.0,  normalize_returns=True),
    8:  dict(learning_rate=1e-3, gamma=0.99,  hidden=128, ent_coef=0.01, normalize_returns=True),
    9:  dict(learning_rate=1e-3, gamma=0.99,  hidden=128, ent_coef=0.1,  normalize_returns=True),
    10: dict(learning_rate=1e-3, gamma=0.99,  hidden=128, ent_coef=0.0,  normalize_returns=False),
}


# ----------------------------------------------------------------------
# REINFORCE from scratch
# ----------------------------------------------------------------------
class PolicyNet(nn.Module):
    def __init__(self, obs_dim=32, n_actions=16, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


def train_reinforce(run, params, timesteps, run_name):
    """
    Classic episodic REINFORCE: play one full episode with the current
    stochastic policy, compute discounted Monte Carlo returns G_t, and
    ascend log pi(a_t|s_t) * G_t, plus an optional entropy bonus.
    """
    torch.manual_seed(run)
    np.random.seed(run)

    env = IgisoroEnv()
    env.reset(seed=run)
    policy = PolicyNet(hidden=params["hidden"])
    optimizer = torch.optim.Adam(policy.parameters(),
                                 lr=params["learning_rate"])
    gamma = params["gamma"]

    metrics_path = f"logs/reinforce/{run_name}_metrics.csv"
    monitor_path = f"logs/reinforce/{run_name}_monitor.csv"
    os.makedirs("logs/reinforce", exist_ok=True)
    for path in (metrics_path, monitor_path):
        if os.path.exists(path):
            os.remove(path)

    steps_done = 0
    episode = 0
    while steps_done < timesteps:
        obs, _ = env.reset()
        log_probs, entropies, rewards = [], [], []
        done = False
        while not done:
            logits = policy(torch.as_tensor(obs, dtype=torch.float32))
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_probs.append(dist.log_prob(action))
            entropies.append(dist.entropy())
            obs, reward, done, _, _ = env.step(int(action.item()))
            rewards.append(reward)
            steps_done += 1

        # Discounted returns G_t computed backwards.
        returns = []
        g = 0.0
        for r in reversed(rewards):
            g = r + gamma * g
            returns.append(g)
        returns.reverse()
        returns_t = torch.tensor(returns, dtype=torch.float32)
        if params["normalize_returns"] and len(returns_t) > 1:
            returns_t = (returns_t - returns_t.mean()) / (
                returns_t.std() + 1e-8
            )

        log_probs_t = torch.stack(log_probs)
        entropy_t = torch.stack(entropies).mean()
        loss = -(log_probs_t * returns_t).mean() \
            - params["ent_coef"] * entropy_t

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        episode += 1
        with open(metrics_path, "a", newline="") as f:
            writer = csv.writer(f)
            if episode == 1:
                writer.writerow(["timesteps", "episode", "loss", "entropy"])
            writer.writerow([
                steps_done, episode,
                round(float(loss.item()), 5),
                round(float(entropy_t.item()), 5),
            ])
        with open(monitor_path, "a", newline="") as f:
            writer = csv.writer(f)
            if episode == 1:
                writer.writerow(["r", "l"])
            writer.writerow([round(float(sum(rewards)), 4), len(rewards)])

        if episode % 100 == 0:
            print(f"episode {episode} | steps {steps_done} | "
                  f"ep_reward {sum(rewards):.3f} | "
                  f"entropy {entropy_t.item():.3f}")

    os.makedirs("models/pg", exist_ok=True)
    torch.save(policy.state_dict(), f"models/pg/{run_name}.pt")

    def predict(obs):
        with torch.no_grad():
            logits = policy(torch.as_tensor(obs, dtype=torch.float32))
        return int(torch.argmax(logits).item())

    return predict


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", required=True,
                        choices=["ppo", "a2c", "reinforce"])
    parser.add_argument("--run", type=int, required=True,
                        choices=range(1, 11))
    parser.add_argument("--timesteps", type=int, default=TIMESTEPS)
    args = parser.parse_args()

    run_name = f"{args.algo}_run_{args.run}"
    os.makedirs("models/pg", exist_ok=True)
    os.makedirs(f"logs/{args.algo}", exist_ok=True)

    start = time.time()

    if args.algo == "reinforce":
        params = REINFORCE_EXPERIMENTS[args.run]
        predict_fn = train_reinforce(args.run, params, args.timesteps,
                                     run_name)
    else:
        params = (PPO_EXPERIMENTS if args.algo == "ppo"
                  else A2C_EXPERIMENTS)[args.run]
        algo_cls = PPO if args.algo == "ppo" else A2C
        env = Monitor(IgisoroEnv(),
                      filename=f"logs/{args.algo}/{run_name}_monitor")
        model = algo_cls("MlpPolicy", env, seed=args.run, verbose=1,
                         **params)
        model.learn(
            total_timesteps=args.timesteps,
            callback=MetricsCallback(
                f"logs/{args.algo}/{run_name}_metrics.csv"),
        )
        model.save(f"models/pg/{run_name}")
        predict_fn = sb3_predict_fn(model)

    minutes = (time.time() - start) / 60
    results = evaluate(predict_fn)
    append_results_row(
        f"logs/{args.algo}/results.csv", args.run, params, args.timesteps,
        minutes, results,
    )

    print(f"\n{run_name} finished in {minutes:.1f} minutes")
    for k, v in results.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
