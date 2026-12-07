"""Unit tests for the exact/bounded EndgameSolver (engine/endgame.py)."""

from __future__ import annotations

import unittest

from engine.bitboard import coord_to_index, coords_to_bitboard
from engine.endgame import EndgameSolver, longest_path_from_idx
from engine.negamax import SearchState
from simulator.sim import move_action


class TestEndgame(unittest.TestCase):
    def test_longest_path_chooses_optimal_corridor_over_dead_end(self) -> None:
        # Agent at (0, 1):
        # - Moving W -> (0, 0) is a 1-step dead-end if row 1 col 0..2 are blocked!
        # - Moving E -> (0, 2) -> (0, 3) -> (0, 4) -> (0, 5) gives length 4!
        trails = coords_to_bitboard([(1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (0, 6), (1, 6)])
        length, first_idx, exhausted = longest_path_from_idx(
            start_idx=coord_to_index(0, 1),
            blocked_bb=trails,
        )
        self.assertTrue(exhausted)
        self.assertEqual(length, 4)
        self.assertEqual(first_idx, coord_to_index(0, 2))

    def test_disconnected_endgame_solver_finds_longest_survival(self) -> None:
        # Disconnected chamber: A at (0, 1) with 4-cell path E vs 1-cell dead end W
        trails = coords_to_bitboard([(1, c) for c in range(9)] + [(0, 6)])
        state = SearchState(
            turn=20,
            my_idx=coord_to_index(0, 1),
            opp_idx=coord_to_index(8, 8),
            obstacles_bb=0,
            trails_bb=trails,
            has_bomb_my=False,
            has_bomb_opp=False,
            pickup_active=False,
            pickup_resolved=True,
            bomb_spawn_turn=-1,
            placed_idx=-1,
            placed_pt=-1,
            placed_cd=-1,
        )
        res = EndgameSolver.solve_disconnected_endgame(state, budget_ms=150.0)
        self.assertEqual(res.action, move_action("E"))
        self.assertEqual(res.expected_length, 4)

    def test_tactical_endgame_finds_forced_win(self) -> None:
        # Opponent at (0,0) with only exit (0,1), and (0,2) open.
        # Only NW to (0,1) forces a collision on (0,1) sealing opponent to 0 moves!
        obs = coords_to_bitboard([(1, 0), (1, 1)])
        state = SearchState(
            turn=15,
            my_idx=coord_to_index(1, 2),
            opp_idx=coord_to_index(0, 0),
            obstacles_bb=obs,
            trails_bb=0,
            has_bomb_my=False,
            has_bomb_opp=False,
            pickup_active=False,
            pickup_resolved=True,
            bomb_spawn_turn=-1,
            placed_idx=-1,
            placed_pt=-1,
            placed_cd=-1,
        )
        res = EndgameSolver.solve_tactical_endgame(state, max_depth=4, budget_ms=200.0)
        self.assertEqual(res.status, "FORCED_WIN")
        self.assertIn(res.action, (move_action("NW"), move_action("N")))


if __name__ == "__main__":
    unittest.main()
