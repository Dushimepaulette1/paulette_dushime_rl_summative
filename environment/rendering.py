"""
Pygame renderer for Igisoro.

Draws the 4x8 board as a carved wooden board with seeds drawn
individually inside each pit (up to a cap, then a count is shown),
highlights the last move and any capture, and shows a status bar.

Used by main.py for the demo video. Kept independent of the RL
libraries so it can later be reused by a web or mobile frontend
through the JSON state in IgisoroGame.board_view().
"""

import pygame

from environment.igisoro_game import (
    COLS,
    IgisoroGame,
    cycle_to_row_col,
)

# Layout
PIT_R = 42
GAP = 18
MARGIN_X = 60
MARGIN_Y = 90
ROW_GAP_MID = 44          # extra space between the two players' territories
WIDTH = MARGIN_X * 2 + COLS * (2 * PIT_R) + (COLS - 1) * GAP
HEIGHT = MARGIN_Y * 2 + 4 * (2 * PIT_R) + 2 * GAP + ROW_GAP_MID + 60

# Colors
BOARD_DARK = (94, 62, 34)
BOARD_LIGHT = (128, 88, 50)
PIT_COLOR = (66, 42, 22)
PIT_RIM = (48, 30, 15)
SEED_COLOR = (222, 200, 160)
SEED_EDGE = (120, 100, 70)
TEXT = (245, 238, 225)
AGENT_TINT = (70, 130, 90)
OPP_TINT = (140, 80, 70)
HIGHLIGHT = (240, 210, 90)
CAPTURE_FLASH = (220, 90, 70)

MAX_DRAWN_SEEDS = 12

# Seed positions inside a pit, as offsets scaled by pit radius.
SEED_SPOTS = [
    (0.0, 0.0), (-0.45, -0.3), (0.45, -0.3), (-0.45, 0.35), (0.45, 0.35),
    (0.0, -0.5), (0.0, 0.5), (-0.6, 0.0), (0.6, 0.0), (-0.25, -0.15),
    (0.25, 0.15), (0.0, 0.25),
]


def pit_center(player: int, cycle_idx: int):
    """Screen center of a pit. Player 1 on top (mirrored), player 0 below."""
    row_kind, col = cycle_to_row_col(cycle_idx)
    if player == 1:
        draw_col = COLS - 1 - col           # mirror so facing columns align
        row = 0 if row_kind == "outer" else 1
    else:
        draw_col = col
        row = 2 if row_kind == "inner" else 3
    x = MARGIN_X + PIT_R + draw_col * (2 * PIT_R + GAP)
    y = MARGIN_Y + PIT_R + row * (2 * PIT_R + GAP)
    if row >= 2:
        y += ROW_GAP_MID
    return x, y


class IgisoroRenderer:
    def __init__(self, title="Igisoro RL Agent"):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption(title)
        self.font = pygame.font.SysFont("arial", 22, bold=True)
        self.small = pygame.font.SysFont("arial", 16)
        self.big = pygame.font.SysFont("arial", 28, bold=True)
        self.clock = pygame.time.Clock()

    def draw(self, game: IgisoroGame, last_move=None, last_result=None,
             status=""):
        s = self.screen
        s.fill(BOARD_DARK)
        pygame.draw.rect(
            s, BOARD_LIGHT,
            (MARGIN_X - 30, MARGIN_Y - 40, WIDTH - 2 * MARGIN_X + 60,
             HEIGHT - 2 * MARGIN_Y + 60),
            border_radius=24,
        )

        # Territory labels
        s.blit(self.font.render("Opponent (random policy)", True, OPP_TINT),
               (MARGIN_X - 20, 18))
        s.blit(self.font.render("RL Agent", True, AGENT_TINT),
               (MARGIN_X - 20, HEIGHT - 44))

        for player in range(2):
            for idx in range(len(game.pits[player])):
                cx, cy = pit_center(player, idx)
                seeds = game.pits[player][idx]

                # Highlight the pit the agent just played from.
                if last_move is not None and player == 0 and idx == last_move:
                    pygame.draw.circle(s, HIGHLIGHT, (cx, cy), PIT_R + 6)

                pygame.draw.circle(s, PIT_RIM, (cx, cy), PIT_R + 2)
                pygame.draw.circle(s, PIT_COLOR, (cx, cy), PIT_R)

                # Seeds
                for i in range(min(seeds, MAX_DRAWN_SEEDS)):
                    ox, oy = SEED_SPOTS[i]
                    sx = int(cx + ox * PIT_R * 0.75)
                    sy = int(cy + oy * PIT_R * 0.75)
                    pygame.draw.circle(s, SEED_COLOR, (sx, sy), 7)
                    pygame.draw.circle(s, SEED_EDGE, (sx, sy), 7, 1)
                if seeds > 0:
                    label = self.small.render(str(seeds), True, TEXT)
                    s.blit(label, (cx - label.get_width() // 2, cy + PIT_R + 4))

        # Capture flash text
        if last_result is not None and last_result.seeds_captured > 0:
            msg = self.big.render(
                f"CAPTURE! +{last_result.seeds_captured} seeds", True,
                CAPTURE_FLASH,
            )
            s.blit(msg, (WIDTH // 2 - msg.get_width() // 2, HEIGHT // 2 - 18))

        # Status bar
        bar = self.font.render(status, True, TEXT)
        s.blit(bar, (WIDTH // 2 - bar.get_width() // 2, HEIGHT - 76))

        pygame.display.flip()

    def pump(self):
        """Process window events; returns False if the window was closed."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
        return True

    def tick(self, fps=2):
        self.clock.tick(fps)

    def close(self):
        pygame.quit()
