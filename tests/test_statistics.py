"""Unit tests for tournament statistics, Wilson CIs, paired tests, and Elo (tournament/statistics.py)."""

from __future__ import annotations

import unittest

from tournament.statistics import (
    bootstrap_confidence_interval,
    compute_decisive_win_rate,
    compute_elo_ratings,
    compute_overall_win_rate,
    compute_score_rate,
    paired_comparison_stats,
    wilson_confidence_interval,
)


class TestStatistics(unittest.TestCase):
    def test_win_rate_and_decisive_win_rate_formulas(self) -> None:
        # 57W - 3D - 20L over 80 matches: Overall WR = 57/80 = 71.25%, Decisive WR = 57/77 = 74.026%
        self.assertAlmostEqual(compute_overall_win_rate(57, 80), 71.25, places=6)
        self.assertAlmostEqual(compute_decisive_win_rate(57, 20), (57.0 / 77.0) * 100.0, places=6)
        self.assertAlmostEqual(compute_score_rate(57, 3, 80), 73.125, places=6)
        self.assertEqual(compute_overall_win_rate(0, 0), 0.0)
        self.assertEqual(compute_decisive_win_rate(0, 0), 0.0)
        # All draws -> 0% overall WR and 0% decisive WR
        self.assertEqual(compute_overall_win_rate(0, 10), 0.0)
        self.assertEqual(compute_decisive_win_rate(0, 0), 0.0)

    def test_wilson_confidence_interval_bounds(self) -> None:
        lo, hi = wilson_confidence_interval(50, 100)
        self.assertGreater(lo, 39.0)
        self.assertLess(lo, 41.0)
        self.assertGreater(hi, 59.0)
        self.assertLess(hi, 61.0)
        self.assertEqual(wilson_confidence_interval(0, 0), (0.0, 0.0))

        # Verify exact Wilson formula for 57 / 80 (71.25%)
        w_lo, w_hi = wilson_confidence_interval(57, 80)
        self.assertAlmostEqual(w_lo, 60.54, delta=0.05)
        self.assertAlmostEqual(w_hi, 80.00, delta=0.05)
        self.assertLess(w_lo, 71.25)
        self.assertGreater(w_hi, 71.25)

    def test_elo_ratings_order_consistent_players(self) -> None:
        outcomes = [
            ("strong", "mid", 1.0),
            ("strong", "weak", 1.0),
            ("mid", "weak", 1.0),
            ("mid", "strong", 0.0),
            ("weak", "strong", 0.0),
            ("weak", "mid", 0.0),
        ] * 4
        elos = compute_elo_ratings(outcomes, agent_names=["strong", "mid", "weak"])
        self.assertGreater(elos["strong"], elos["mid"])
        self.assertGreater(elos["mid"], elos["weak"])
        self.assertAlmostEqual(sum(elos.values()) / 3.0, 1500.0, places=2)

    def test_paired_comparison_and_bootstrap_ci(self) -> None:
        scores_a = [1.0] * 18 + [0.5] * 2
        scores_b = [0.0] * 18 + [0.5] * 2
        comp = paired_comparison_stats("A", "B", scores_a, scores_b, seed=7)
        self.assertEqual(comp.paired_count, 20)
        self.assertTrue(comp.statistically_significant)
        self.assertGreater(comp.bootstrap_ci_95[0], 0.0)

        # Small or tied sample must not falsely claim significance
        small = paired_comparison_stats("A", "B", [1.0, 0.0], [0.0, 1.0])
        self.assertFalse(small.statistically_significant)

        ci = bootstrap_confidence_interval([10.0, 20.0, 30.0, 40.0], seed=42)
        self.assertLessEqual(ci[0], ci[1])

        # Binomial bootstrap for 57 wins / 80 matches brackets 71.25%
        b_lo, b_hi = bootstrap_confidence_interval([100.0] * 57 + [0.0] * 23, seed=42)
        self.assertLess(b_lo, 71.25)
        self.assertGreater(b_hi, 71.25)
        self.assertEqual(bootstrap_confidence_interval([100.0] * 10, seed=42), (100.0, 100.0))


if __name__ == "__main__":
    unittest.main()
