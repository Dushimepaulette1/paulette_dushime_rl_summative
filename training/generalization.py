"""
Generalization test: evaluate a trained agent against opponent
strategies it never saw during training.

All agents trained against a RANDOM opponent. If they only learned to
exploit randomness, performance should collapse against smarter
opponents. If they learned real Igisoro strategy, some skill should
transfer. Opponents:

    random     the training opponent (baseline)
    greedy     simulates each legal move and picks the one capturing
               the most seeds right now
    defensive  prefers moves that minimize the seeds it exposes to
               capture on the agent's reply

Usage:
    uv run python -m training.generalization --model models/dqn/dqn_run_8.zip
    uv run python -m training.generalization --model models/pg/ppo_run_2.zip --episodes 300

Appends results to logs/generalization.csv.
"""

import argparse
import csv
import os
import random

import numpy as np

from environment.igisoro_game import (
    COLS,
    IgisoroGame,
    inner_index_for_col,
    opposite_col,
    outer_index_for_col,
)
from main import load_predict_fn

EPISODES = 200


# ----------------------------------------------------------------------
# Opponent policies (all play as player 1)
# ----------------------------------------------------------------------
def random_opponent(game, rng):
    return rng.choice(game.legal_moves(1))

def greedy_opponent(game, rng):
    """Pick the legal move that captures the most seeds immediately."""
    best_moves, best_gain = [], -1
    for move in game.legal_moves(1):
        sim = game.copy()
        result = sim.step(move)
        gain = result.seeds_captured
        if gain > best_gain:
            best_gain, best_moves = gain, [move]
        elif gain == best_gain:
            best_moves.append(move)
    return rng.choice(best_moves)

def defensive_opponent(game, rng):
    """
    Pick the legal move that leaves the fewest of its own seeds exposed,
    where "exposed" means a column with seeds in BOTH of its pits (the
    capture precondition for the agent).
    """
    def exposure(g):
        exposed = 0
        for col in range(COLS):
            inner = g.pits[1][inner_index_for_col(col)]
            outer = g.pits[1][outer_index_for_col(col)]
            if inner > 0 and outer > 0:
                exposed += inner + outer
        return exposed

    best_moves, best_exp = [], None
    for move in game.legal_moves(1):
        sim = game.copy()
        sim.step(move)
        e = exposure(sim)
        if best_exp is None or e < best_exp:
            best_exp, best_moves = e, [move]
        elif e == best_exp:
            best_moves.append(move)
    return rng.choice(best_moves)


OPPONENTS = {
    "random": random_opponent,
    "greedy": greedy_opponent,
    "defensive": defensive_opponent,
}


# ----------------------------------------------------------------------
# Evaluation loop (mirrors IgisoroEnv semantics, pluggable opponent)
# ----------------------------------------------------------------------
def obs_of(game):
    agent = np.array(game.pits[0], dtype=np.float32)
    opp = np.array(game.pits[1], dtype=np.float32)
    return np.concatenate([agent, opp]) / 64.0


def play_match(predict_fn, opponent_fn, episodes, seed=123):
    rng = random.Random(seed)
    wins = losses = draws = 0
    for _ in range(episodes):
        game = IgisoroGame()
        while not game.done:
            if game.current_player == 0:
                action = predict_fn(obs_of(game))
                legal = game.legal_moves(0)
                if action not in legal:
                    action = rng.choice(legal)   # same substitution rule
                game.step(action)
            else:
                game.step(opponent_fn(game, rng))
        if game.winner == 0:
            wins += 1
        elif game.winner == 1:
            losses += 1
        else:
            draws += 1
    return wins / episodes, losses / episodes, draws / episodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    args = parser.parse_args()

    predict_fn, label = load_predict_fn(args.model)
    model_name = os.path.basename(args.model)
    print(f"Generalization test: {label} ({model_name}), "
          f"{args.episodes} games per opponent\n")

    os.makedirs("logs", exist_ok=True)
    csv_path = "logs/generalization.csv"
    write_header = not os.path.exists(csv_path)

    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["model", "opponent", "episodes",
                             "win_rate", "loss_rate", "draw_rate"])
        for name, fn in OPPONENTS.items():
            w, l, d = play_match(predict_fn, fn, args.episodes)
            writer.writerow([model_name, name, args.episodes,
                             round(w, 4), round(l, 4), round(d, 4)])
            print(f"  vs {name:<10} win {w:5.1%}  loss {l:5.1%}  "
                  f"draw {d:5.1%}")


if __name__ == "__main__":
    main()
