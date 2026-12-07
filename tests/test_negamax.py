"""Unit tests for Joint-Action Negamax search (engine/negamax.py)."""

from __future__ import annotations

import unittest

from engine.bitboard import coord_to_index, coords_to_bitboard
from engine.negamax import NegamaxSearch, SearchState, step_simultaneous_bb
from simulator.sim import bomb_action, move_action


class TestNegamax(unittest.TestCase):
    def test_avoids_imminent_bomb_detonation(self) -> None:
        # Placed bomb at (4,4), pt=4, cd=2 -> explodes this turn (turn=6) after Move!
        # Agent is at (4,3) (inside 3x3 of (4,4)). Only W moves (4,2) / NW (3,2) / SW (5,2) exit blast!
        state = SearchState(
            turn=6,
            my_idx=coord_to_index(4, 3),
            opp_idx=coord_to_index(8, 8),
            obstacles_bb=0,
            trails_bb=0,
            has_bomb_my=False,
            has_bomb_opp=False,
            pickup_active=False,
            pickup_resolved=True,
            bomb_spawn_turn=-1,
            placed_idx=coord_to_index(4, 4),
            placed_pt=4,
            placed_cd=2,
        )
        nm = NegamaxSearch()
        res = nm.search(state, max_depth=3, budget_ms=250.0)
        self.assertEqual(res.action.kind, "MOVE")
        self.assertIn(res.action.dir, ("W", "NW", "SW"))

    def test_simultaneous_collision_handled_at_root(self) -> None:
        # A at (4,3), B at (4,5); both stepping onto (4,4) causes collision.
        # Verify step_simultaneous_bb resolves same-square collision accurately.
        state = SearchState(
            turn=3,
            my_idx=coord_to_index(4, 3),
            opp_idx=coord_to_index(4, 5),
            obstacles_bb=0,
            trails_bb=0,
            has_bomb_my=False,
            has_bomb_opp=False,
            pickup_active=True,
            pickup_resolved=True,
            bomb_spawn_turn=3,
            placed_idx=-1,
            placed_pt=-1,
            placed_cd=-1,
        )
        nxt, outcome = step_simultaneous_bb(state, move_action("E"), move_action("W"))
        self.assertIsNone(outcome)
        self.assertEqual(nxt.my_idx, coord_to_index(4, 3))
        self.assertEqual(nxt.opp_idx, coord_to_index(4, 5))
        self.assertFalse(nxt.pickup_active)
        self.assertTrue((nxt.trails_bb >> coord_to_index(4, 4)) & 1)

    def test_finds_forced_1ply_trapping_move(self) -> None:
        # Opponent at (0,0) has only exit (0,1), while (0,2) is open!
        # Only moving NW onto (0,1) collides with opponent and seals (0,1), leaving opp 0 moves!
        obs = coords_to_bitboard([(1, 0), (1, 1)])
        state = SearchState(
            turn=10,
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
        nm = NegamaxSearch()
        res = nm.search(state, max_depth=1, budget_ms=250.0)
        self.assertIn(res.action, (move_action("NW"), move_action("N")))
        self.assertGreater(res.score, 5000.0)
        self.assertGreater(res.action_scores[move_action("NW")], 5000.0)
        self.assertLess(res.action_scores[move_action("E")], 1000.0)

    def test_respects_short_time_budget(self) -> None:
        state = SearchState(
            turn=1,
            my_idx=coord_to_index(4, 3),
            opp_idx=coord_to_index(4, 5),
            obstacles_bb=0,
            trails_bb=0,
            has_bomb_my=False,
            has_bomb_opp=False,
            pickup_active=False,
            pickup_resolved=False,
            bomb_spawn_turn=5,
            placed_idx=-1,
            placed_pt=-1,
            placed_cd=-1,
        )
        nm = NegamaxSearch()
        res = nm.search(state, max_depth=6, budget_ms=40.0)
        self.assertEqual(res.action.kind, "MOVE")
        self.assertLess(res.elapsed_ms, 250.0)


if __name__ == "__main__":
    unittest.main()
