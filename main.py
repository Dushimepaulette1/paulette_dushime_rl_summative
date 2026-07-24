"""
Igisoro RL demo. Runs a trained agent against the random opponent with
the pygame GUI and verbose terminal output, as required for the video.

Usage:

    uv run main.py --model models/dqn/dqn_run_1.zip
    uv run main.py --model models/pg/ppo_run_3.zip
    uv run main.py --model models/pg/reinforce_run_1.pt
    uv run main.py --episodes 3 --fps 3 --model models/dqn/dqn_run_1.zip

The algorithm is inferred from the filename (dqn/ppo/a2c/reinforce).
Add --json-demo to also print each state as the JSON payload a web or
mobile frontend would receive, demonstrating API readiness.
"""

import argparse
import json
import os
import time

from environment.custom_env import IgisoroEnv
from environment.igisoro_game import cycle_to_row_col


def load_predict_fn(model_path):
    name = os.path.basename(model_path).lower()
    if "reinforce" in name:
        import torch
        from training.pg_training import PolicyNet, REINFORCE_EXPERIMENTS

        run = int(name.split("_run_")[1].split(".")[0])
        hidden = REINFORCE_EXPERIMENTS[run]["hidden"]
        policy = PolicyNet(hidden=hidden)
        policy.load_state_dict(torch.load(model_path, weights_only=True))
        policy.eval()

        def predict(obs):
            with torch.no_grad():
                logits = policy(torch.as_tensor(obs, dtype=torch.float32))
            return int(torch.argmax(logits).item())
        return predict, "REINFORCE"

    if "dqn" in name:
        from stable_baselines3 import DQN as Algo
        label = "DQN"
    elif "ppo" in name:
        from stable_baselines3 import PPO as Algo
        label = "PPO"
    elif "a2c" in name:
        from stable_baselines3 import A2C as Algo
        label = "A2C"
    else:
        raise ValueError(
            "Cannot infer algorithm from filename, expected dqn/ppo/a2c/"
            "reinforce in the name."
        )
    model = Algo.load(model_path)

    def predict(obs):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)
    return predict, label


def state_json(game):
    """The JSON payload a FastAPI backend would send to a frontend."""
    return json.dumps({
        "board": game.board_view(),
        "to_move": game.current_player,
        "move_count": game.move_count,
        "seeds": [game.seeds_of(0), game.seeds_of(1)],
        "done": game.done,
        "winner": game.winner,
    })


def describe_move(action):
    row, col = cycle_to_row_col(action)
    return f"pit {action} ({row} row, column {col})"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--fps", type=int, default=2)
    parser.add_argument("--json-demo", action="store_true")
    parser.add_argument("--no-gui", action="store_true",
                        help="terminal only (for quick checks)")
    args = parser.parse_args()

    predict_fn, label = load_predict_fn(args.model)
    print(f"Loaded {label} model from {args.model}")

    renderer = None
    if not args.no_gui:
        from environment.rendering import IgisoroRenderer
        renderer = IgisoroRenderer(title=f"Igisoro - {label} agent")

    env = IgisoroEnv()
    wins = losses = draws = 0

    for episode in range(1, args.episodes + 1):
        obs, _ = env.reset(seed=int(time.time()) + episode)
        done = False
        total_reward = 0.0
        print(f"\n=== Episode {episode} | {label} agent (green, bottom) "
              f"vs random opponent (red, top) ===")
        print(env.game.render_text())

        while not done:
            if renderer and not renderer.pump():
                print("Window closed, stopping.")
                renderer.close()
                return

            action = predict_fn(obs)
            legal = action in env.game.legal_moves(0)
            obs, reward, done, _, info = env.step(action)
            total_reward += reward

            print(f"\nagent plays {describe_move(action)}"
                  + ("" if legal else "  [illegal, substituted]"))
            print(f"reward this step: {reward:+.3f} | "
                  f"seeds agent={info['seeds_agent']} "
                  f"opponent={info['seeds_opponent']}")
            print(env.game.render_text())
            if args.json_demo:
                print("JSON state for frontend:", state_json(env.game))

            if renderer:
                renderer.draw(
                    env.game,
                    last_move=action,
                    status=f"Episode {episode} | move "
                           f"{info['move_count']} | reward "
                           f"{total_reward:+.2f}",
                )
                renderer.tick(args.fps)

        outcome = ("WIN" if env.game.winner == 0
                   else "LOSS" if env.game.winner == 1 else "DRAW")
        if outcome == "WIN":
            wins += 1
        elif outcome == "LOSS":
            losses += 1
        else:
            draws += 1
        print(f"\nEpisode {episode} result: {outcome} | "
              f"total reward {total_reward:+.2f} | "
              f"final seeds {env.game.seeds_of(0)} vs "
              f"{env.game.seeds_of(1)}")
        if renderer:
            renderer.draw(env.game, status=f"Episode {episode}: {outcome}")
            time.sleep(2)

    print(f"\nSummary over {args.episodes} episodes: "
          f"{wins} wins, {losses} losses, {draws} draws")
    if renderer:
        renderer.close()


if __name__ == "__main__":
    main()
