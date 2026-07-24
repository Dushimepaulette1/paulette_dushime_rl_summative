"""
Generate all report figures from the training logs:

    uv run python -m training.plots

Produces in assets/:
    reward_curves.png       cumulative reward curves, one subplot per
                            algorithm, all completed runs overlaid
    dqn_loss.png            DQN objective (TD loss) curves
    entropy_curves.png      policy entropy curves for PPO, A2C, REINFORCE
    convergence.png         best run of each algorithm on one plot
    results_summary.png     final win rates of every run as a bar chart

Skips gracefully anything not trained yet, so it can be run at any
point during the experiment campaign.
"""

import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ALGOS = ["dqn", "ppo", "a2c", "reinforce"]
COLORS = {"dqn": "tab:blue", "ppo": "tab:green", "a2c": "tab:orange",
          "reinforce": "tab:red"}
WINDOW = 100  # episodes for the moving average

os.makedirs("assets", exist_ok=True)


def load_monitor(path):
    """Load an SB3 Monitor csv (skip json header) or REINFORCE monitor."""
    try:
        with open(path) as f:
            first = f.readline()
        skip = 1 if first.startswith("#") else 0
        df = pd.read_csv(path, skiprows=skip)
        return df if "r" in df.columns else None
    except Exception:
        return None


def smooth(series, window=WINDOW):
    return series.rolling(window, min_periods=1).mean()


def monitor_files(algo):
    return sorted(glob.glob(f"logs/{algo}/*_monitor*csv"))


# ----------------------------------------------------------------------
# 1. Reward curves, one subplot per algorithm
# ----------------------------------------------------------------------
def plot_reward_curves():
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=False)
    for ax, algo in zip(axes.flat, ALGOS):
        files = monitor_files(algo)
        for path in files:
            df = load_monitor(path)
            if df is None or len(df) < 2:
                continue
            run = os.path.basename(path).split("_monitor")[0]
            steps = df["l"].cumsum()
            ax.plot(steps, smooth(df["r"]), alpha=0.7, linewidth=1.2,
                    label=run.replace(f"{algo}_", ""))
        ax.set_title(algo.upper())
        ax.set_xlabel("environment steps")
        ax.set_ylabel(f"episode reward ({WINDOW}-ep moving avg)")
        if files:
            ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3)
    fig.suptitle("Cumulative reward curves per algorithm, all runs")
    fig.tight_layout()
    fig.savefig("assets/reward_curves.png", dpi=150)
    plt.close(fig)
    print("wrote assets/reward_curves.png")


# ----------------------------------------------------------------------
# 2. DQN objective (loss) curves
# ----------------------------------------------------------------------
def plot_dqn_loss():
    files = sorted(glob.glob("logs/dqn/*_metrics.csv"))
    if not files:
        print("no DQN metrics yet, skipping dqn_loss.png")
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    for path in files:
        df = pd.read_csv(path)
        if "loss" not in df.columns:
            continue
        run = os.path.basename(path).split("_metrics")[0]
        ax.plot(df["timesteps"], smooth(df["loss"], 20), alpha=0.8,
                label=run.replace("dqn_", ""))
    ax.set_xlabel("environment steps")
    ax.set_ylabel("TD loss (smoothed)")
    ax.set_title("DQN objective curves across hyperparameter runs")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("assets/dqn_loss.png", dpi=150)
    plt.close(fig)
    print("wrote assets/dqn_loss.png")


# ----------------------------------------------------------------------
# 3. Entropy curves for policy gradient methods
# ----------------------------------------------------------------------
def plot_entropy():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    specs = [
        ("ppo", "entropy_loss", -1.0),        # SB3 logs entropy LOSS (negative entropy)
        ("a2c", "entropy_loss", -1.0),
        ("reinforce", "entropy", 1.0),        # our script logs raw entropy
    ]
    any_data = False
    for ax, (algo, col, sign) in zip(axes, specs):
        for path in sorted(glob.glob(f"logs/{algo}/*_metrics.csv")):
            df = pd.read_csv(path)
            if col not in df.columns:
                continue
            run = os.path.basename(path).split("_metrics")[0]
            ax.plot(df["timesteps"], smooth(sign * df[col], 20), alpha=0.8,
                    label=run.replace(f"{algo}_", ""))
            any_data = True
        ax.set_title(f"{algo.upper()} policy entropy")
        ax.set_xlabel("environment steps")
        ax.set_ylabel("entropy")
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3)
    if not any_data:
        print("no PG metrics yet, skipping entropy_curves.png")
        plt.close(fig)
        return
    fig.tight_layout()
    fig.savefig("assets/entropy_curves.png", dpi=150)
    plt.close(fig)
    print("wrote assets/entropy_curves.png")


# ----------------------------------------------------------------------
# 4. Convergence comparison: best run of each algorithm
# ----------------------------------------------------------------------
def best_run(algo):
    path = f"logs/{algo}/results.csv"
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if "win_rate" not in df.columns or df.empty:
        return None
    return int(df.loc[df["win_rate"].idxmax(), "run"])


def plot_convergence():
    fig, ax = plt.subplots(figsize=(10, 6))
    plotted = False
    for algo in ALGOS:
        run = best_run(algo)
        if run is None:
            continue
        matches = glob.glob(f"logs/{algo}/{algo}_run_{run}_monitor*csv")
        if not matches:
            continue
        df = load_monitor(matches[0])
        if df is None:
            continue
        steps = df["l"].cumsum()
        ax.plot(steps, smooth(df["r"]), color=COLORS[algo], linewidth=1.6,
                label=f"{algo.upper()} best (run {run})")
        plotted = True
    if not plotted:
        print("no completed runs yet, skipping convergence.png")
        plt.close(fig)
        return
    ax.set_xlabel("environment steps")
    ax.set_ylabel(f"episode reward ({WINDOW}-ep moving avg)")
    ax.set_title("Convergence of the best run per algorithm")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("assets/convergence.png", dpi=150)
    plt.close(fig)
    print("wrote assets/convergence.png")


# ----------------------------------------------------------------------
# 5. Final win rates of all runs
# ----------------------------------------------------------------------
def plot_summary():
    fig, ax = plt.subplots(figsize=(12, 6))
    width = 0.2
    plotted = False
    for i, algo in enumerate(ALGOS):
        path = f"logs/{algo}/results.csv"
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path).sort_values("run")
        ax.bar(df["run"] + (i - 1.5) * width, df["win_rate"], width,
               color=COLORS[algo], label=algo.upper())
        plotted = True
    if not plotted:
        print("no results yet, skipping results_summary.png")
        plt.close(fig)
        return
    ax.set_xlabel("experiment run")
    ax.set_ylabel("win rate vs random opponent (200 games)")
    ax.set_title("Final evaluation win rate of every hyperparameter run")
    ax.set_xticks(range(1, 11))
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig("assets/results_summary.png", dpi=150)
    plt.close(fig)
    print("wrote assets/results_summary.png")


if __name__ == "__main__":
    plot_reward_curves()
    plot_dqn_loss()
    plot_entropy()
    plot_convergence()
    plot_summary()
