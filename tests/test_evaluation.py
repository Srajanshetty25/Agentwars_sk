"""Unit tests for strategic state evaluation (engine/evaluation.py)."""

from __future__ import annotations

import unittest

from engine.bitboard import coord_to_index, coords_to_bitboard
from engine.evaluation import LOSS_SCORE, WIN_SCORE, evaluate_board_state, evaluate_tracker_state, fast_eval_bb
from simulator.match_state import MatchStateTracker
from simulator.sim import AgentObservation, StartObservation


class TestEvaluation(unittest.TestCase):
    def test_terminal_win_and_loss(self) -> None:
        # A boxed in at (0,0) -> LOSS_SCORE
        trails = coords_to_bitboard([(0, 1), (1, 0), (1, 1)])
        ev_loss = evaluate_board_state(
            my_idx=coord_to_index(0, 0),
            opp_idx=coord_to_index(8, 8),
            obstacles_bb=0,
            trails_bb=trails,
            current_turn=5,
        )
        self.assertLess(ev_loss.total, LOSS_SCORE + 100)

        # Opp boxed in at (8,8) -> WIN_SCORE
        trails_opp = coords_to_bitboard([(7, 7), (7, 8), (8, 7)])
        ev_win = evaluate_board_state(
            my_idx=coord_to_index(0, 0),
            opp_idx=coord_to_index(8, 8),
            obstacles_bb=0,
            trails_bb=trails_opp,
            current_turn=5,
        )
        self.assertGreater(ev_win.total, WIN_SCORE - 100)

    def test_evaluation_components_reflect_bomb_danger_and_territory(self) -> None:
        # Standing inside an imminent bomb blast must score far worse in `safety`
        bomb_idx = coord_to_index(4, 4)
        ev_danger = evaluate_board_state(
            my_idx=coord_to_index(4, 3),
            opp_idx=coord_to_index(8, 8),
            obstacles_bb=0,
            trails_bb=0,
            placed_bomb_idx=bomb_idx,
            placed_turn=3,
            current_turn=5,
            known_countdown=2,
        )
        ev_safe = evaluate_board_state(
            my_idx=coord_to_index(4, 1),
            opp_idx=coord_to_index(8, 8),
            obstacles_bb=0,
            trails_bb=0,
            placed_bomb_idx=bomb_idx,
            placed_turn=3,
            current_turn=5,
            known_countdown=2,
        )
        self.assertLess(ev_danger.safety, 0.0)
        self.assertGreater(ev_safe.total, ev_danger.total)

    def test_fast_eval_agrees_with_territory_advantage(self) -> None:
        wall = coords_to_bitboard([(r, 2) for r in range(9)])
        s_small = fast_eval_bb(
            my_idx=coord_to_index(4, 1),
            opp_idx=coord_to_index(4, 5),
            obstacles_bb=0,
            trails_bb=wall,
        )
        s_large = fast_eval_bb(
            my_idx=coord_to_index(4, 5),
            opp_idx=coord_to_index(4, 1),
            obstacles_bb=0,
            trails_bb=wall,
        )
        self.assertLess(s_small, 0.0)
        self.assertGreater(s_large, 0.0)

    def test_evaluate_tracker_state_respects_fog_of_war(self) -> None:
        start = StartObservation("A", 9, (4, 3), (4, 6), ())
        tracker = MatchStateTracker(start)
        obs = AgentObservation(1, "A", (4, 3), None, (), True, False, None, 0)
        tracker.update(obs)
        ev = evaluate_tracker_state(tracker, has_bomb_my=False, pickup_active=True)
        self.assertGreater(ev.centre_control, 0.0)


if __name__ == "__main__":
    unittest.main()
