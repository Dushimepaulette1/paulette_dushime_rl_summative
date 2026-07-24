# Igisoro Reinforcement Learning

Training RL agents to play Igisoro, Rwanda's traditional mancala board
game, as a step toward preserving the game digitally. The full game is
implemented as a custom Gymnasium environment, and four algorithms
(DQN, REINFORCE, PPO, A2C) are trained and compared on it.

The agent plays as player 0 against an opponent embedded inside the
environment. Rules follow the documented Igisoro/Omweso rule set (4x8
board, 64 seeds, relay sowing, paired captures with re-sowing), with
two stated simplifications: captures are automatic, and games are
capped at 300 plies and then scored by seed count.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Then:

```
uv sync
```

## Run the tests

```
uv run pytest tests/ -v
```

## Train

Each algorithm has 10 predefined hyperparameter experiments. Run 1 is
the baseline; every other run changes one setting.

```
uv run python -m training.dqn_training --run 1
uv run python -m training.pg_training --algo ppo --run 1
uv run python -m training.pg_training --algo a2c --run 1
uv run python -m training.pg_training --algo reinforce --run 1
```

Results append to `logs/<algo>/results.csv` (the report tables), models
save to `models/`, and per-run reward and metrics CSVs land in `logs/`.

## Generate report figures

```
uv run python -m training.plots
```

Writes reward curves, DQN loss curves, entropy curves, convergence
comparison, and a win rate summary into `assets/`.

## Demo the trained agent (GUI + verbose terminal)

```
uv run main.py --model models/dqn/dqn_run_1.zip
```

Options: `--episodes N`, `--fps N`, `--json-demo` (prints each state as
the JSON payload a web/mobile frontend would consume), `--no-gui`.

## Project structure

```
environment/igisoro_game.py   game rules engine (no RL dependencies)
environment/custom_env.py     Gymnasium environment (IgisoroEnv)
environment/rendering.py      pygame board renderer
training/dqn_training.py      DQN experiments
training/pg_training.py       PPO + A2C (SB3) and REINFORCE (from scratch)
training/plots.py             report figure generation
training/common.py            shared evaluation and metric logging
main.py                       agent demo for the video
tests/test_game.py            15 unit tests for the rules engine
```
