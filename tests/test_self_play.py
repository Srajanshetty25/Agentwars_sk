"""Unit tests for Fog-of-War self-play runner and league (training/self_play.py)."""

from __future__ import annotations

import unittest

from training.rl_agent import LinearRLAgent
from training.self_play import LEAGUE_OPPONENTS, SelfPlayConfig, SelfPlayRunner


class TestSelfPlay(unittest.TestCase):
    def test_supports_required_pairings_and_alternating_seats(self) -> None:
        runner = SelfPlayRunner()
        cfg = SelfPlayConfig(num_matches=2, base_seed=50, alternate_seats=True, budget_ms=20.0)

        for a_kind, b_kind in (
            ("champion_negamax", "champion_negamax"),
            ("champion_negamax", "challenger_phase6"),
            ("challenger_phase6", "challenger_phase6"),
            ("greedy", "champion_negamax"),
        ):
            summary, traces = runner.run_series(a_kind, b_kind, cfg)
            self.assertEqual(summary.matches, 2)
            self.assertEqual(len(traces), 2)
            self.assertEqual(traces[0].seat_a_kind, a_kind)
            self.assertEqual(traces[1].seat_b_kind, a_kind)
            self.assertEqual(summary.strikes_a, 0)

    def test_league_policies_only_receive_fog_of_war_observations(self) -> None:
        runner = SelfPlayRunner()
        rl = LinearRLAgent(seed=7)
        cfg = SelfPlayConfig(num_matches=2, base_seed=99, budget_ms=20.0)
        summary, traces = runner.run_series("experimental_rl", "random", cfg, rl_agent_a=rl)
        self.assertEqual(summary.matches, 2)
        self.assertEqual(summary.strikes_a, 0)
        self.assertGreater(len(traces[0].samples_a), 0)
        self.assertEqual(len(LEAGUE_OPPONENTS), 9)


if __name__ == "__main__":
    unittest.main()
