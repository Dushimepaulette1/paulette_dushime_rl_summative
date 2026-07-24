"""
Igisoro game engine.

Igisoro is the traditional Rwandan mancala game, closely related to
Omweso (Uganda). This module implements the game rules only. It has no
dependency on Gymnasium or any RL library, so the rules can be unit
tested in isolation.

Rule set implemented (documented variant, with two stated simplifications):

Board and setup
    - 4 rows x 8 columns, 64 seeds total.
    - Each player owns the two rows closest to them (16 pits).
    - Start: 4 seeds in each of the 8 pits of the player's OUTER (back)
      row, 32 seeds per player.

Sowing
    - A player picks one of their own pits holding at least 2 seeds and
      sows counterclockwise around their own 16 pits only, one seed per
      pit.
    - Relay: if the last seed lands in a pit that already held seeds,
      the player picks up all seeds in that pit and continues sowing
      from the next pit.

Capture
    - If the last seed lands in an occupied pit of the player's INNER
      row, and BOTH opposite opponent pits in that column (their inner
      and outer pit) hold seeds, the player captures all seeds in those
      two pits.
    - Captured seeds re-enter play: they are sown along the same path as
      the original move, starting from the pit after the original
      starting pit. Relay and capture rules keep applying.
    - Simplification 1: capture is automatic when the condition is met.
      (In live play a player may decline by saying "ndahise".)

Termination
    - A player who has no pit with at least 2 seeds at the start of
      their turn cannot move and loses.
    - Simplification 2: a game reaching MAX_MOVES plies is scored by
      total seeds on each side (more seeds wins, equal is a draw), so
      training episodes always terminate.

Internal representation
    Each player's 16 pits are stored as a flat list in sowing order
    (cycle index 0..15). Cycle order: outer row columns 0..7 (indices
    0..7), then inner row columns 7..0 (indices 8..15). Sowing moves
    from index i to (i + 1) % 16.

    Mapping between cycle index and (row, column) on the physical board,
    plus the capture geometry, is handled by helper functions below.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

NUM_PITS = 16          # pits per player
COLS = 8               # columns on the board
SEEDS_PER_PIT = 4      # starting seeds per outer-row pit
MAX_MOVES = 300        # ply cap so episodes always terminate
MAX_RELAY_SOWS = 2000  # safety valve against pathological relay loops

# Cycle indices 0..7  -> outer row, columns 0..7
# Cycle indices 8..15 -> inner row, columns 7..0
OUTER_START, INNER_START = 0, 8


def cycle_to_row_col(idx: int) -> Tuple[str, int]:
    """Map a cycle index (0..15) to ('outer'|'inner', column)."""
    if idx < INNER_START:
        return "outer", idx
    return "inner", COLS - 1 - (idx - INNER_START)


def inner_index_for_col(col: int) -> int:
    """Cycle index of a player's inner-row pit at a given column."""
    return INNER_START + (COLS - 1 - col)


def outer_index_for_col(col: int) -> int:
    """Cycle index of a player's outer-row pit at a given column."""
    return col


def opposite_col(col: int) -> int:
    """
    Column of the opponent's pits facing this column.

    The two players sit on opposite sides of the board, so column j on
    one side faces column (COLS - 1 - j) on the other side in each
    player's own left-to-right numbering.
    """
    return COLS - 1 - col


@dataclass
class MoveResult:
    """Everything that happened during one move, for rewards and logging."""
    seeds_captured: int = 0
    captures: int = 0            # number of capture events
    sows: int = 0                # total seeds dropped
    relays: int = 0              # number of relay pickups
    relay_truncated: bool = False


@dataclass
class IgisoroGame:
    """Full game state and rules."""

    pits: List[List[int]] = field(default_factory=list)  # [player][cycle_idx]
    current_player: int = 0
    move_count: int = 0
    winner: Optional[int] = None   # 0, 1, or None; None + done -> draw
    done: bool = False

    def __post_init__(self) -> None:
        if not self.pits:
            self.reset()

    # ------------------------------------------------------------------
    # Setup and queries
    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.pits = [[0] * NUM_PITS for _ in range(2)]
        for player in range(2):
            for col in range(COLS):
                self.pits[player][outer_index_for_col(col)] = SEEDS_PER_PIT
        self.current_player = 0
        self.move_count = 0
        self.winner = None
        self.done = False

    def legal_moves(self, player: Optional[int] = None) -> List[int]:
        """Cycle indices the player may sow from (pits with >= 2 seeds)."""
        p = self.current_player if player is None else player
        return [i for i in range(NUM_PITS) if self.pits[p][i] >= 2]

    def seeds_of(self, player: int) -> int:
        return sum(self.pits[player])

    def board_view(self) -> List[List[int]]:
        """
        Physical board as 4 rows x 8 cols, from player 0's perspective:
            row 0: player 1 outer, row 1: player 1 inner,
            row 2: player 0 inner, row 3: player 0 outer.
        Player 1's rows are mirrored so facing columns line up visually.
        """
        p0, p1 = self.pits[0], self.pits[1]
        row_p1_outer = [p1[outer_index_for_col(opposite_col(c))] for c in range(COLS)]
        row_p1_inner = [p1[inner_index_for_col(opposite_col(c))] for c in range(COLS)]
        row_p0_inner = [p0[inner_index_for_col(c)] for c in range(COLS)]
        row_p0_outer = [p0[outer_index_for_col(c)] for c in range(COLS)]
        return [row_p1_outer, row_p1_inner, row_p0_inner, row_p0_outer]

    def copy(self) -> "IgisoroGame":
        return copy.deepcopy(self)

    # ------------------------------------------------------------------
    # Core move logic
    # ------------------------------------------------------------------
    def step(self, start_idx: int) -> MoveResult:
        """
        Execute the current player's move from cycle index start_idx.
        Raises ValueError on illegal moves. Advances the turn and updates
        terminal state.
        """
        if self.done:
            raise ValueError("Game is over.")
        p = self.current_player
        if start_idx not in self.legal_moves(p):
            raise ValueError(f"Illegal move {start_idx} for player {p}.")

        result = MoveResult()
        my = self.pits[p]
        opp = self.pits[1 - p]

        in_hand = my[start_idx]
        my[start_idx] = 0
        pos = start_idx

        while True:
            # Sow the seeds in hand, one per pit, counterclockwise.
            while in_hand > 0:
                pos = (pos + 1) % NUM_PITS
                my[pos] += 1
                in_hand -= 1
                result.sows += 1
                if result.sows > MAX_RELAY_SOWS:
                    result.relay_truncated = True
                    break
            if result.relay_truncated:
                break

            landed = pos
            if my[landed] == 1:
                # Landed in a previously empty pit: turn ends.
                break

            # Landed in an occupied pit. Check capture first.
            row, col = cycle_to_row_col(landed)
            captured_here = 0
            if row == "inner":
                oc = opposite_col(col)
                o_inner = inner_index_for_col(oc)
                o_outer = outer_index_for_col(oc)
                if opp[o_inner] > 0 and opp[o_outer] > 0:
                    captured_here = opp[o_inner] + opp[o_outer]
                    opp[o_inner] = 0
                    opp[o_outer] = 0

            if captured_here > 0:
                # Captured seeds re-enter along the original path:
                # sowing restarts from the pit after the original start.
                result.seeds_captured += captured_here
                result.captures += 1
                in_hand = captured_here
                pos = start_idx
            else:
                # Plain relay: pick up this pit and keep sowing.
                in_hand = my[landed]
                my[landed] = 0
                result.relays += 1

        self.move_count += 1
        self.current_player = 1 - p
        self._update_terminal()
        return result

    # ------------------------------------------------------------------
    # Terminal handling
    # ------------------------------------------------------------------
    def _update_terminal(self) -> None:
        # The player to move loses if they cannot move.
        if not self.legal_moves(self.current_player):
            self.done = True
            self.winner = 1 - self.current_player
            return
        if self.move_count >= MAX_MOVES:
            self.done = True
            s0, s1 = self.seeds_of(0), self.seeds_of(1)
            if s0 > s1:
                self.winner = 0
            elif s1 > s0:
                self.winner = 1
            else:
                self.winner = None  # draw

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------
    def render_text(self) -> str:
        rows = self.board_view()
        labels = ["P1 outer", "P1 inner", "P0 inner", "P0 outer"]
        lines = ["    " + " ".join(f"{c:>3}" for c in range(COLS))]
        for label, row in zip(labels, rows):
            lines.append(f"{label:>8} " + " ".join(f"{v:>3}" for v in row))
        lines.append(
            f"to move: P{self.current_player} | move {self.move_count} | "
            f"seeds P0={self.seeds_of(0)} P1={self.seeds_of(1)}"
        )
        return "\n".join(lines)
