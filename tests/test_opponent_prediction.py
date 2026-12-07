"""Unit tests for adaptive opponent action prediction (engine/opponent_model.py)."""

from __future__ import annotations

import unittest

from engine.bitboard import coord_to_index, coords_to_bitboard
from engine.negamax import SearchState
from engine.opponent_model import OpponentModel, OpponentStyle
from simulator.sim import bomb_action, move_action


class TestOpponentPrediction(unittest.TestCase):
    def test_prediction_is_valid_probability_distribution_and_non_deterministic(self) -> None:
        model = OpponentModel()
        state = SearchState(
            turn=5,
            my_idx=coord_to_index(4, 2),
            opp_idx=coord_to_index(4, 6),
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
        probs = model.predict_opponent_actions(state)
        self.assertGreaterEqual(len(probs), 1)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
        # Never assumes 100% deterministic action
        self.assertLess(max(probs.values()), 0.98)
        self.assertGreater(min(probs.values()), 0.0)

    def test_aggressive_vs_defensive_prediction_shifts_approach_probability(self) -> None:
        state = SearchState(
            turn=5,
            my_idx=coord_to_index(4, 2),
            opp_idx=coord_to_index(4, 5),
            obstacles_bb=0,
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
        agg_model = OpponentModel()
        for _ in range(5):
            agg_model._apply_evidence({OpponentStyle.AGGRESSIVE: 3.0})
        probs_agg = agg_model.predict_opponent_actions(state)

        def_model = OpponentModel()
        for _ in range(5):
            def_model._apply_evidence({OpponentStyle.DEFENSIVE: 3.0})
        probs_def = def_model.predict_opponent_actions(state)

        # W moves closer to my_idx (4,2); E moves away
        self.assertGreater(probs_agg[move_action("W")], probs_def[move_action("W")])
        self.assertGreater(probs_def[move_action("E")], probs_agg[move_action("E")])

    def test_prediction_avoids_imminent_blast_and_includes_bomb_when_held(self) -> None:
        model = OpponentModel()
        for _ in range(4):
            model._apply_evidence({OpponentStyle.BOMB_FOCUSED: 3.0})
        state = SearchState(
            turn=8,
            my_idx=coord_to_index(4, 4),
            opp_idx=coord_to_index(4, 5),
            obstacles_bb=0,
            trails_bb=0,
            has_bomb_my=False,
            has_bomb_opp=True,
            pickup_active=False,
            pickup_resolved=True,
            bomb_spawn_turn=3,
            placed_idx=-1,
            placed_pt=-1,
            placed_cd=-1,
        )
        probs = model.predict_opponent_actions(state, include_bombs=True)
        self.assertIn(bomb_action(2), probs)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)

        # Test avoiding imminent bomb square
        blast_state = SearchState(
            turn=10,
            my_idx=coord_to_index(0, 0),
            opp_idx=coord_to_index(4, 3),
            obstacles_bb=0,
            trails_bb=0,
            has_bomb_my=False,
            has_bomb_opp=False,
            pickup_active=False,
            pickup_resolved=True,
            bomb_spawn_turn=-1,
            placed_idx=coord_to_index(4, 4),
            placed_pt=8,
            placed_cd=2,
        )
        probs_blast = model.predict_opponent_actions(blast_state)
        self.assertGreater(probs_blast[move_action("W")], probs_blast[move_action("N")])


if __name__ == "__main__":
    unittest.main()
