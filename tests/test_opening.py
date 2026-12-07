"""Unit tests for the Opening Strategy Engine (engine/opening.py)."""

from __future__ import annotations

import unittest

from engine.opening import OpeningEngine, OpeningStyle, select_opening_style
from engine.opponent_model import OpponentModel
from simulator.match_state import MatchStateTracker
from simulator.sim import AgentObservation, SimPlacedBombView, StartObservation


class TestOpeningStrategy(unittest.TestCase):
    def test_safe_expansion_and_dead_end_avoidance(self) -> None:
        # Agent at (0, 1) with obstacle at (1, 1) and trail at (0, 2)? Wait: (0,0) is a corner trap
        # if (1,0) & (1,1) are obstacles -> moving W to (0,0) gives 0 safe exits!
        start = StartObservation("A", 9, (0, 1), (8, 8), ((1, 0), (1, 1)))
        tracker = MatchStateTracker(start)
        obs = AgentObservation(1, "A", (0, 1), None, (), False, False, None, 0)
        tracker.update(obs)

        op = OpeningEngine()
        rec = op.evaluate_opening(tracker, obs, style=OpeningStyle.BALANCED)
        self.assertNotEqual(rec.action.dir, "W")
        # E -> (0, 2) or SE -> (1, 2) opens up the board
        self.assertIn(rec.action.dir, ("E", "SE"))

    def test_centre_oriented_opening_collects_active_pickup(self) -> None:
        start = StartObservation("A", 9, (4, 3), (4, 6), ())
        tracker = MatchStateTracker(start)
        obs = AgentObservation(3, "A", (4, 3), None, (), True, False, None, 0)
        tracker.update(obs)

        op = OpeningEngine()
        style = select_opening_style(tracker, obs)
        self.assertEqual(style, OpeningStyle.CENTRE_ORIENTED)
        rec = op.evaluate_opening(tracker, obs, style=OpeningStyle.CENTRE_ORIENTED)
        self.assertEqual(rec.action.dir, "E")  # (4, 4) pickup

    def test_all_five_opening_styles_produce_legal_actions(self) -> None:
        start = StartObservation("A", 9, (4, 3), (4, 5), ((1, 1), (7, 7)))
        tracker = MatchStateTracker(start)
        obs = AgentObservation(1, "A", (4, 3), (4, 5), (), False, False, None, 0)
        tracker.update(obs)

        op = OpeningEngine()
        for style in OpeningStyle:
            rec = op.evaluate_opening(tracker, obs, style=style)
            self.assertEqual(rec.style, style)
            self.assertEqual(rec.action.kind, "MOVE")
            # Never move onto opponent's start square (4, 5) — illegal E from (4,3) -> (4,4) is legal,
            # while (4,4) -> (4,5) would be blocked if at (4,4). Check general legality:
            self.assertIn(rec.action, rec.move_scores)

    def test_opening_never_picks_placed_bomb_and_respects_phase_end(self) -> None:
        start = StartObservation("A", 9, (4, 3), (8, 8), ())
        tracker = MatchStateTracker(start)
        obs = AgentObservation(
            t=4,
            you="A",
            pos=(4, 3),
            opp=None,
            trails=(),
            pickup=False,
            has_bomb=False,
            placed=SimPlacedBombView(pos=(4, 4), pt=3, cd=None),
            strikes=0,
        )
        tracker.update(obs)
        op = OpeningEngine(max_opening_turn=6)
        self.assertFalse(op.is_opening_phase(tracker, obs))  # active bomb disables opening autopilot
        rec = op.evaluate_opening(tracker, obs)
        self.assertNotEqual(rec.action.dir, "E")  # (4, 4) has placed bomb!

    def test_opening_respects_fog_of_war_without_hidden_state(self) -> None:
        start = StartObservation("A", 9, (0, 0), (8, 8), ())
        tracker = MatchStateTracker(start)
        obs = AgentObservation(1, "A", (0, 0), None, (), False, False, None, 0)
        tracker.update(obs)
        model = OpponentModel()
        rec = OpeningEngine().evaluate_opening(tracker, obs, opponent_model=model)
        self.assertIn(rec.action.dir, ("E", "SE", "S"))


if __name__ == "__main__":
    unittest.main()
