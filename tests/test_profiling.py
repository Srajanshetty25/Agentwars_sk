"""Unit tests for latency and difficult-situation profiling (tournament/profiling.py)."""

from __future__ import annotations

import unittest

from tournament.profiling import profile_agent_scenarios, summarize_latencies


class TestProfiling(unittest.TestCase):
    def test_latency_percentiles_and_timeout_detection(self) -> None:
        samples = [10.0, 20.0, 30.0, 40.0, 50.0, 3100.0]
        prof = summarize_latencies(samples, timeout_threshold_ms=3000.0)
        self.assertEqual(prof.sample_count, 6)
        self.assertAlmostEqual(prof.median_ms, 35.0)
        self.assertGreaterEqual(prof.p95_ms, 50.0)
        self.assertEqual(prof.max_ms, 3100.0)
        self.assertEqual(prof.timeout_count, 1)
        self.assertGreater(prof.timeout_rate_pct, 16.0)

    def test_six_difficult_scenarios_stay_under_3000ms(self) -> None:
        results, prof = profile_agent_scenarios("challenger_phase6", budget_ms=120.0)
        self.assertEqual(len(results), 6)
        self.assertEqual(prof.timeout_count, 0)
        for r in results:
            self.assertLess(r.total_ms, 1000.0)
            self.assertFalse(r.timed_out)


if __name__ == "__main__":
    unittest.main()
