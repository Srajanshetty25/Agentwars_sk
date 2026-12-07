"""Unit tests for Simultaneous-Move Determinized MCTS (engine/mcts.py)."""

from __future__ import annotations

import unittest

from engine.bitboard import coord_to_index, coords_to_bitboard
from engine.mcts import MCTSSearch, sample_determinized_worlds
from engine.negamax import SearchState
from simulator.match_state import MatchStateTracker
from simulator.sim import AgentObservation, StartObservation


class TestMCTS(unittest.TestCase):
    def test_mcts_escapes_imminent_bomb_and_avoids_dead_end(self) -> None:
        # Agent at (4, 3), bomb at (4, 4) exploding this turn (turn=6, pt=4, cd=2).
        # Also block (3, 2) and (5, 2) with trails, leaving W -> (4, 2) as safe escape!
        trails = coords_to_bitboard([(3, 2), (5, 2)])
        state = SearchState(
            turn=6,
            my_idx=coord_to_index(4, 3),
            opp_idx=coord_to_index(8, 8),
            obstacles_bb=0,
            trails_bb=trails,
            has_bomb_my=False,
            has_bomb_opp=False,
            pickup_active=False,
            pickup_resolved=True,
            bomb_spawn_turn=-1,
            placed_idx=coord_to_index(4, 4),
            placed_pt=4,
            placed_cd=2,
        )
        mcts = MCTSSearch(seed=7)
        res = mcts.search(state, max_simulations=250, budget_ms=300.0)
        self.assertEqual(res.action.kind, "MOVE")
        self.assertEqual(res.action.dir, "W")
        self.assertGreater(res.simulations, 10)

    def test_determinized_worlds_respect_fog_of_war(self) -> None:
        start = StartObservation("A", 9, (0, 0), (8, 8), ())
        tracker = MatchStateTracker(start)
        obs = AgentObservation(1, "A", (0, 0), None, (), False, False, None, 0)
        tracker.update(obs)
        worlds = sample_determinized_worlds(tracker, obs, num_worlds=4)
        self.assertGreaterEqual(len(worlds), 1)
        for w in worlds:
            self.assertEqual(w.my_idx, coord_to_index(0, 0))
            self.assertTrue((tracker.opp_possible_mask >> w.opp_idx) & 1)

        mcts = MCTSSearch(seed=11)
        res = mcts.search_worlds(worlds, max_simulations=120, budget_ms=200.0)
        self.assertEqual(res.action.kind, "MOVE")
        self.assertIn(res.action.dir, ("E", "SE", "S"))


if __name__ == "__main__":
    unittest.main()
