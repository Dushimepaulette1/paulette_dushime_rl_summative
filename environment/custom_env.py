"""
Gymnasium environment wrapping the Igisoro rules engine.

The learning agent is always player 0. The opponent (player 1) lives
inside the environment and plays a random legal move during step().
This turns the two player game into a standard single agent environment
that DQN, PPO, A2C, and REINFORCE can all train against identically.

Observation: 32 floats in [0, 1]. The agent's 16 pits in sowing order,
then the opponent's 16 pits, each divided by 64 (total seeds in play).

Action: Discrete(16), the cycle index of the pit to sow from.

Reward:
    -0.1  for attempting an illegal move (a random legal move is
          substituted so the game continues; ending the episode on
          illegal moves was tested and prevented all learning)
    +0.05 per seed captured by the agent this turn
    -0.05 per seed the agent loses to the opponent's reply
    -0.005 per step (stalling penalty)
    +1.0 on winning, -1.0 on losing, 0 on a draw
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from environment.igisoro_game import IgisoroGame, NUM_PITS

TOTAL_SEEDS = 64.0

REWARD_ILLEGAL = -0.1
REWARD_WIN = 1.0
REWARD_LOSE = -1.0
REWARD_PER_SEED = 0.05
REWARD_STEP = -0.005


class IgisoroEnv(gym.Env):
    """Single agent Igisoro environment with an internal opponent."""

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(2 * NUM_PITS,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(NUM_PITS)
        self.game = IgisoroGame()

    def _get_obs(self):
        agent = np.array(self.game.pits[0], dtype=np.float32)
        opponent = np.array(self.game.pits[1], dtype=np.float32)
        return np.concatenate([agent, opponent]) / TOTAL_SEEDS

    def action_masks(self):
        """Boolean mask of legal actions, usable by MaskablePPO."""
        legal = self.game.legal_moves(0)
        mask = np.zeros(NUM_PITS, dtype=bool)
        mask[legal] = True
        return mask

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.game = IgisoroGame()
        return self._get_obs(), {}

    def step(self, action):
        action = int(action)
        reward = 0.0
        info = {}

        legal = self.game.legal_moves(0)
        if action not in legal:
            reward += REWARD_ILLEGAL
            action = int(self.np_random.choice(legal))
            info["illegal"] = True

        result = self.game.step(action)
        reward += REWARD_PER_SEED * result.seeds_captured + REWARD_STEP

        seeds_before = self.game.seeds_of(0)
        if not self.game.done:
            opponent_moves = self.game.legal_moves(1)
            opponent_action = int(self.np_random.choice(opponent_moves))
            self.game.step(opponent_action)
        seeds_lost = seeds_before - self.game.seeds_of(0)
        reward -= REWARD_PER_SEED * seeds_lost

        if self.game.done:
            if self.game.winner == 0:
                reward += REWARD_WIN
            elif self.game.winner == 1:
                reward += REWARD_LOSE

        info.update(
            seeds_agent=self.game.seeds_of(0),
            seeds_opponent=self.game.seeds_of(1),
            move_count=self.game.move_count,
        )
        return self._get_obs(), reward, self.game.done, False, info

    def render(self):
        if self.render_mode == "ansi":
            return self.game.render_text()

    def close(self):
        pass
