"""Unit tests for automated tournament scheduling, reproducibility, and promotion gate."""

from __future__ import annotations

import unittest

from tournament.runner import (
    CompetitorSpec,
    TournamentConfig,
    TournamentRunner,
)


class TestTournament(unittest.TestCase):
    def test_round_robin_mirrored_seats_and_seed_reproducibility(self) -> None:
        runner = TournamentRunner()
        specs = (
            CompetitorSpec("random", "random", "1.0"),
            CompetitorSpec("greedy", "greedy", "1.0"),
            CompetitorSpec("aggressive", "aggressive", "1.0"),
        )
        cfg = TournamentConfig(seeds=(801, 802, 803), paired_mirrored_seats=True)
        res1 = runner.run_round_robin(specs, cfg)
        res2 = runner.run_round_robin(specs, cfg)

        # 3 pairs * 3 seeds * 2 mirrored seats = 18 matches
        self.assertEqual(len(res1.matches), 18)
        self.assertEqual(res1.failed_matches, 0)
        for name in ("random", "greedy", "aggressive"):
            # Each agent plays 2 opponents * 3 seeds * 2 seats = 12 matches
            self.assertEqual(res1.agent_stats[name].matches, 12)
            self.assertEqual(
                res1.agent_stats[name].overall_win_rate,
                res2.agent_stats[name].overall_win_rate,
            )

    def test_failed_match_does_not_corrupt_tournament_and_flags_bad_competitor(self) -> None:
        runner = TournamentRunner()
        specs = (
            CompetitorSpec("greedy", "greedy", "1.0"),
            CompetitorSpec("broken_bot", "nonexistent_kind", "0.0"),
        )
        cfg = TournamentConfig(seeds=(810,), paired_mirrored_seats=True)
        res = runner.run_round_robin(specs, cfg)
        self.assertEqual(len(res.matches), 2)
        self.assertEqual(res.failed_matches, 2)
        self.assertEqual(res.agent_stats["greedy"].matches, 0)
        self.assertGreater(len(res.warnings), 0)

    def test_timeout_detection_and_promotion_gate_rejects_non_superior_challenger(self) -> None:
        runner = TournamentRunner()
        specs = (
            CompetitorSpec("champion_negamax", "greedy", "v1"),
            CompetitorSpec("challenger_slow", "random", "v2", budget_ms=10.0),
            CompetitorSpec("defensive", "defensive", "1.0"),
        )
        # Tight timeout_threshold_ms=0.01 forces timeout detection cleanly
        cfg = TournamentConfig(
            seeds=(820, 821, 822),
            paired_mirrored_seats=True,
            timeout_threshold_ms=0.01,
        )
        res = runner.run_round_robin(specs, cfg)
        self.assertGreater(res.agent_stats["challenger_slow"].timeouts, 0)

        decision = runner.evaluate_promotion_gate("champion_negamax", "challenger_slow", res)
        self.assertFalse(decision.approved)
        self.assertTrue(any("timed out" in r.lower() or "below threshold" in r.lower() for r in decision.reasons))


if __name__ == "__main__":
    unittest.main()
