"""Unit tests for opponent style classification and confidence updates (engine/opponent_model.py)."""

from __future__ import annotations

import unittest

from engine.opponent_model import OpponentModel, OpponentStyle
from simulator.match_state import MatchStateTracker
from simulator.sim import AgentObservation, SimPlacedBombView, StartObservation


class TestOpponentModel(unittest.TestCase):
    def test_unknown_opponent_starts_balanced_with_zero_confidence(self) -> None:
        model = OpponentModel()
        prof = model.profile()
        self.assertEqual(prof.observations_count, 0)
        self.assertEqual(prof.confidence, 0.0)
        self.assertAlmostEqual(sum(prof.style_probs.values()), 1.0, places=6)

    def test_single_move_does_not_spike_confidence_to_certainty(self) -> None:
        start = StartObservation("A", 9, (4, 1), (4, 6), ())
        tracker = MatchStateTracker(start)
        model = OpponentModel()

        obs1 = AgentObservation(1, "A", (4, 1), None, (), False, False, None, 0)
        tracker.update(obs1)
        model.observe(tracker, obs1)

        obs2 = AgentObservation(2, "A", (4, 1), (4, 3), (), False, False, None, 0)
        tracker.update(obs2)
        prof = model.observe(tracker, obs2)
        self.assertLess(prof.confidence, 0.50)

    def test_aggressive_moves_increase_aggressive_style_probability(self) -> None:
        start = StartObservation("A", 9, (4, 0), (4, 5), ())
        tracker = MatchStateTracker(start)
        model = OpponentModel()

        # Opponent repeatedly steps toward A at (4,0): (4,5)->(4,4)->(4,3)->(4,2)->(4,1)
        opp_seq = [(4, 5), (4, 4), (4, 3), (4, 2), (4, 1)]
        for turn_i, opp_pos in enumerate(opp_seq, start=1):
            obs = AgentObservation(
                t=turn_i,
                you="A",
                pos=(4, 0),
                opp=opp_pos if abs(opp_pos[1] - 0) <= 2 else None,
                trails=(),
                pickup=False,
                has_bomb=False,
                placed=None,
                strikes=0,
            )
            # Make opp visible via (4, 2) anchor or simulate close tracking
            if turn_i == 1:
                obs = AgentObservation(1, "A", (4, 2), (4, 4), (), False, False, None, 0)
            elif turn_i == 2:
                obs = AgentObservation(2, "A", (4, 0), (4, 3), (), False, False, None, 0)
            elif turn_i == 3:
                obs = AgentObservation(3, "A", (4, 0), (4, 2), (), False, False, None, 0)
            elif turn_i == 4:
                obs = AgentObservation(4, "A", (4, 0), (4, 1), (), False, False, None, 0)
            tracker.update(obs)
            prof = model.observe(tracker, obs)

        self.assertEqual(prof.dominant_style, OpponentStyle.AGGRESSIVE)
        self.assertGreater(prof.confidence, 0.20)

    def test_bomb_collection_and_placement_shifts_toward_bomb_focused(self) -> None:
        start = StartObservation("A", 9, (0, 0), (4, 5), ())
        tracker = MatchStateTracker(start)
        model = OpponentModel()

        obs3 = AgentObservation(3, "A", (0, 0), None, (), True, False, None, 0)
        tracker.update(obs3)
        model.observe(tracker, obs3)

        # Turn 4: pickup gone -> opponent collected at (4,4)
        obs4 = AgentObservation(4, "A", (0, 0), None, (), False, False, None, 0)
        tracker.update(obs4)
        model.observe(tracker, obs4)

        # Turn 5: opponent places bomb at (4,4)
        obs5 = AgentObservation(
            5, "A", (0, 0), None, (), False, False, SimPlacedBombView((4, 4), 4, None), 0
        )
        tracker.update(obs5)
        prof = model.observe(tracker, obs5)
        self.assertEqual(prof.dominant_style, OpponentStyle.BOMB_FOCUSED)


if __name__ == "__main__":
    unittest.main()
