"""Unit tests for the Igisoro rules engine."""

import random

import pytest

from environment.igisoro_game import (
    COLS,
    NUM_PITS,
    IgisoroGame,
    cycle_to_row_col,
    inner_index_for_col,
    opposite_col,
    outer_index_for_col,
)


# ----------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------
def test_cycle_mapping_roundtrip():
    seen = set()
    for idx in range(NUM_PITS):
        row, col = cycle_to_row_col(idx)
        assert row in ("outer", "inner")
        assert 0 <= col < COLS
        seen.add((row, col))
        back = outer_index_for_col(col) if row == "outer" else inner_index_for_col(col)
        assert back == idx
    assert len(seen) == NUM_PITS


def test_opposite_col_is_involution():
    for c in range(COLS):
        assert opposite_col(opposite_col(c)) == c


# ----------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------
def test_initial_setup():
    g = IgisoroGame()
    for p in range(2):
        assert g.seeds_of(p) == 32
        for c in range(COLS):
            assert g.pits[p][outer_index_for_col(c)] == 4
            assert g.pits[p][inner_index_for_col(c)] == 0
    assert g.current_player == 0
    assert not g.done


def test_initial_legal_moves_are_outer_row():
    g = IgisoroGame()
    assert g.legal_moves() == [outer_index_for_col(c) for c in range(COLS)]


# ----------------------------------------------------------------------
# Sowing and relay
# ----------------------------------------------------------------------
def test_simple_sow_ends_in_empty_pit():
    g = IgisoroGame()
    # Custom position: single pit with 2 seeds, empty pits ahead.
    g.pits[0] = [0] * NUM_PITS
    g.pits[0][0] = 2
    g.pits[1] = [0] * NUM_PITS
    g.pits[1][0] = 4  # keep opponent alive
    res = g.step(0)
    assert g.pits[0][1] == 1 and g.pits[0][2] == 1
    assert res.relays == 0 and res.seeds_captured == 0
    assert g.current_player == 1


def test_relay_picks_up_occupied_landing_pit():
    g = IgisoroGame()
    g.pits[0] = [0] * NUM_PITS
    g.pits[0][0] = 2   # sow into pits 1 and 2
    g.pits[0][2] = 1   # landing pit occupied -> relay with 2 seeds
    g.pits[1] = [0] * NUM_PITS
    g.pits[1][0] = 4
    res = g.step(0)
    # After relay: pit2 emptied, pits 3 and 4 get one seed each.
    assert g.pits[0][2] == 0
    assert g.pits[0][3] == 1 and g.pits[0][4] == 1
    assert res.relays == 1


def test_sowing_wraps_around_cycle():
    g = IgisoroGame()
    g.pits[0] = [0] * NUM_PITS
    g.pits[0][14] = 3  # sows into 15, 0, 1
    g.pits[1] = [0] * NUM_PITS
    g.pits[1][0] = 4
    g.step(14)
    assert g.pits[0][15] == 1 and g.pits[0][0] == 1 and g.pits[0][1] == 1


# ----------------------------------------------------------------------
# Capture
# ----------------------------------------------------------------------
def test_capture_requires_both_opposite_pits_occupied():
    g = IgisoroGame()
    landing = inner_index_for_col(3)
    oc = opposite_col(3)

    # Case 1: only opponent inner occupied -> no capture.
    g.pits[0] = [0] * NUM_PITS
    g.pits[0][landing - 2] = 2      # sows into landing-1 and landing
    g.pits[0][landing] = 1          # landing pit occupied
    g.pits[1] = [0] * NUM_PITS
    g.pits[1][inner_index_for_col(oc)] = 3
    g.pits[1][outer_index_for_col(oc)] = 0
    g.pits[1][0] = 4                # keep opponent alive elsewhere
    res = g.step(landing - 2)
    assert res.seeds_captured == 0
    assert g.pits[1][inner_index_for_col(oc)] == 3  # untouched


def test_capture_takes_both_pits_and_resows_from_start():
    g = IgisoroGame()
    landing = inner_index_for_col(3)
    start = landing - 2
    oc = opposite_col(3)

    g.pits[0] = [0] * NUM_PITS
    g.pits[0][start] = 2      # sows into start+1 and landing
    g.pits[0][landing] = 1    # occupied -> capture check triggers
    g.pits[1] = [0] * NUM_PITS
    g.pits[1][inner_index_for_col(oc)] = 2
    g.pits[1][outer_index_for_col(oc)] = 1
    g.pits[1][0] = 4

    before_total = g.seeds_of(0) + g.seeds_of(1)
    res = g.step(start)

    assert res.captures == 1
    assert res.seeds_captured == 3
    # Opponent pits emptied.
    assert g.pits[1][inner_index_for_col(oc)] == 0
    assert g.pits[1][outer_index_for_col(oc)] == 0
    # Captured seeds re-sown along the original path: start+1, start+2, start+3.
    # start+1 had 1 seed from the original sow, so it now has 2, and the
    # landing pit (start+2) gains another seed.
    assert g.pits[0][start + 1] == 2
    # Seed conservation: nothing leaves the board.
    assert g.seeds_of(0) + g.seeds_of(1) == before_total


def test_no_capture_when_landing_on_outer_row():
    g = IgisoroGame()
    landing = outer_index_for_col(4)
    start = landing - 2
    g.pits[0] = [0] * NUM_PITS
    g.pits[0][start] = 2
    g.pits[0][landing] = 1
    g.pits[1] = [0] * NUM_PITS
    # Opponent pits opposite col 4 fully loaded; still no capture from outer row.
    oc = opposite_col(4)
    g.pits[1][inner_index_for_col(oc)] = 5
    g.pits[1][outer_index_for_col(oc)] = 5
    g.pits[1][0] = 4
    res = g.step(start)
    assert res.seeds_captured == 0
    # Landing on occupied outer pit is a plain relay instead.
    assert res.relays >= 1


# ----------------------------------------------------------------------
# Legality and termination
# ----------------------------------------------------------------------
def test_single_seed_pit_is_illegal():
    g = IgisoroGame()
    g.pits[0] = [0] * NUM_PITS
    g.pits[0][0] = 1
    g.pits[0][5] = 2
    assert g.legal_moves(0) == [5]
    with pytest.raises(ValueError):
        g.step(0)


def test_player_with_no_moves_loses():
    g = IgisoroGame()
    g.pits[0] = [0] * NUM_PITS
    g.pits[0][0] = 2
    g.pits[1] = [0] * NUM_PITS
    g.pits[1][0] = 1
    g.pits[1][1] = 1   # opponent has seeds but no pit with >= 2
    g.step(0)          # after this, player 1 cannot move
    assert g.done
    assert g.winner == 0


def test_move_cap_scores_by_seed_count():
    g = IgisoroGame()
    g.move_count = 299
    g.pits[0] = [0] * NUM_PITS
    g.pits[0][0] = 10
    g.pits[1] = [0] * NUM_PITS
    g.pits[1][0] = 2
    g.pits[1][1] = 2
    g.step(0)
    assert g.done
    assert g.winner == 0  # more seeds on board


# ----------------------------------------------------------------------
# Invariants under random play
# ----------------------------------------------------------------------
def test_seed_conservation_random_games():
    rng = random.Random(7)
    for _ in range(25):
        g = IgisoroGame()
        while not g.done:
            moves = g.legal_moves()
            g.step(rng.choice(moves))
            assert g.seeds_of(0) + g.seeds_of(1) == 64
        assert g.winner in (0, 1, None)


def test_random_games_terminate():
    rng = random.Random(42)
    for _ in range(25):
        g = IgisoroGame()
        steps = 0
        while not g.done:
            g.step(rng.choice(g.legal_moves()))
            steps += 1
            assert steps <= 305  # MAX_MOVES safety
