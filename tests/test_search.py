"""Unit tests for the Hybrid Search Controller (engine/search.py)."""

from __future__ import annotations

import unittest

from engine.bitboard import coord_to_index, coords_to_bitboard
from engine.search import HybridSearchEngine, fast_safe_fallback
from simulator.match_state import MatchStateTracker
from simulator.sim import AgentObservation, SimPlacedBombView, StartObservation


class TestHybridSearch(unittest.TestCase):
    def test_forced_single_move_returns_fast(self) -> None:
        trails = ((0, 1), (1, 0))  # only SE (1,1) is legal from (0,0)
        start = StartObservation("A", 9, (0, 0), (8, 8), ())
        tracker = MatchStateTracker(start)
        obs = AgentObservation(1, "A", (0, 0), None, trails, False, False, None, 0)
        tracker.update(obs)

        engine = HybridSearchEngine()
        dec = engine.choose_action(tracker, obs)
        self.assertEqual(dec.mode, "FORCED_MOVE")
        self.assertEqual(dec.action.kind, "MOVE")
        self.assertEqual(dec.action.dir, "SE")
        self.assertLess(dec.elapsed_ms, 50.0)

    def test_never_moves_onto_placed_bomb_even_in_fallback(self) -> None:
        # Placed bomb at (0, 1) and trail at (1, 0): fallback must pick SE -> (1, 1)
        act = fast_safe_fallback(
            my_idx=coord_to_index(0, 0),
            obstacles_bb=0,
            trails_bb=coords_to_bitboard([(1, 0)]),
            placed_bomb_idx=coord_to_index(0, 1),
        )
        self.assertEqual(act.kind, "MOVE")
        self.assertEqual(act.dir, "SE")

    def test_low_budget_triggers_fast_legal_fallback(self) -> None:
        start = StartObservation("A", 9, (4, 3), (4, 5), ((1, 1), (7, 7)))
        tracker = MatchStateTracker(start)
        obs = AgentObservation(1, "A", (4, 3), (4, 5), (), False, False, None, 0)
        tracker.update(obs)

        engine = HybridSearchEngine()
        dec = engine.choose_action(tracker, obs, budget_ms=15.0)
        self.assertEqual(dec.mode, "HEURISTIC_FALLBACK")
        self.assertEqual(dec.action.kind, "MOVE")
        self.assertLess(dec.elapsed_ms, 150.0)

    def test_escapes_bomb_danger_in_tactical_mode(self) -> None:
        start = StartObservation("A", 9, (4, 3), (8, 8), ())
        tracker = MatchStateTracker(start)
        obs = AgentObservation(
            t=6,
            you="A",
            pos=(4, 3),
            opp=None,
            trails=((3, 2), (5, 2)),
            pickup=False,
            has_bomb=False,
            placed=SimPlacedBombView(pos=(4, 4), pt=4, cd=2),
            strikes=0,
        )
        tracker.update(obs)
        engine = HybridSearchEngine()
        dec = engine.choose_action(tracker, obs, budget_ms=200.0)
        self.assertEqual(dec.action.kind, "MOVE")
        self.assertEqual(dec.action.dir, "W")

    def test_hybrid_midgame_normal_play_never_exceeds_budget(self) -> None:
        start = StartObservation("A", 9, (2, 2), (7, 7), ((1, 5), (7, 3)))
        tracker = MatchStateTracker(start)
        obs = AgentObservation(1, "A", (2, 2), None, (), False, False, None, 0)
        tracker.update(obs)

        engine = HybridSearchEngine()
        dec = engine.choose_action(tracker, obs, budget_ms=250.0)
        self.assertEqual(dec.mode, "HYBRID_NEGAMAX_MCTS")
        self.assertEqual(dec.action.kind, "MOVE")
        self.assertLess(dec.elapsed_ms, 600.0)


if __name__ == "__main__":
    unittest.main()
