"""
Generalization test on UNSEEN INITIAL STATES, as literally requested by
the report template. Every training episode starts from the same
canonical board (4 seeds in every outer pit). This script instead plays
a few random opening moves first (alternating players) to reach a
shuffled mid-game position the agent never saw as a starting point,
then hands control to the trained agent for the rest of the game
against a random opponent.

Usage:
    uv run python -m training.generalization_states --model models/dqn/dqn_run_8.zip
    uv run python -m training.generalization_states --model models/dqn/dqn_run_8.zip --shuffle 8

Appends results to logs/generalization_states.csv.
"""
import argparse
import csv
import os
import random

from environment.igisoro_game import IgisoroGame
from main import load_predict_fn
from training.generalization import obs_of, random_opponent

EPISODES = 200
SHUFFLE_MOVES = 4  # random plies before the agent takes over


def play_from_shuffled_state(predict_fn, shuffle_moves, rng):
    game = IgisoroGame()
    # Random opening: alternating legal moves for both players.
    for _ in range(shuffle_moves):
        if game.done:
            break
        game.step(rng.choice(game.legal_moves(game.current_player)))

    while not game.done:
        if game.current_player == 0:
            action = predict_fn(obs_of(game))
            legal = game.legal_moves(0)
            if action not in legal:
                action = rng.choice(legal)
            game.step(action)
        else:
            game.step(random_opponent(game, rng))
    return game.winner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--shuffle", type=int, default=SHUFFLE_MOVES)
    args = parser.parse_args()

    predict_fn, label = load_predict_fn(args.model)
    model_name = os.path.basename(args.model)
    rng = random.Random(123)

    wins = losses = draws = 0
    for _ in range(args.episodes):
        winner = play_from_shuffled_state(predict_fn, args.shuffle, rng)
        if winner == 0:
            wins += 1
        elif winner == 1:
            losses += 1
        else:
            draws += 1

    w, l, d = wins / args.episodes, losses / args.episodes, draws / args.episodes
    print(f"Unseen initial states ({args.shuffle} random opening plies), "
          f"{label} ({model_name}), {args.episodes} games")
    print(f"  win {w:.1%}  loss {l:.1%}  draw {d:.1%}")

    os.makedirs("logs", exist_ok=True)
    path = "logs/generalization_states.csv"
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["model", "shuffle_moves", "episodes",
                             "win_rate", "loss_rate", "draw_rate"])
        writer.writerow([model_name, args.shuffle, args.episodes,
                         round(w, 4), round(l, 4), round(d, 4)])


if __name__ == "__main__":
    main()
