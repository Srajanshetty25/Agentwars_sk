"""Unit tests for persistent JSON/CSV tournament leaderboard (tournament/leaderboard.py)."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from tournament.leaderboard import (
    build_leaderboard,
    recalculate_historical_reports,
    recalculate_leaderboard_row,
    save_leaderboard,
)
from tournament.runner import CompetitorSpec, TournamentConfig, TournamentRunner


class TestLeaderboard(unittest.TestCase):
    def test_leaderboard_build_and_historical_non_overwrite(self) -> None:
        runner = TournamentRunner()
        specs = (
            CompetitorSpec("random", "random", "1.0"),
            CompetitorSpec("greedy", "greedy", "1.0"),
        )
        cfg = TournamentConfig(seeds=(701, 702), paired_mirrored_seats=True)
        res = runner.run_round_robin(specs, cfg)
        entries = build_leaderboard(res)
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0].rank, 1)
        self.assertEqual(entries[1].rank, 2)
        for e in entries:
            self.assertAlmostEqual(e.overall_win_rate, round((e.wins / e.matches) * 100.0, 2), places=2)
            decisive = e.wins + e.losses
            exp_dec = round((e.wins / decisive) * 100.0, 2) if decisive > 0 else 0.0
            self.assertAlmostEqual(e.decisive_win_rate, exp_dec, places=2)
            self.assertLessEqual(e.wilson_ci_low, e.overall_win_rate + 0.01)
            self.assertGreaterEqual(e.wilson_ci_high, e.overall_win_rate - 0.01)

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            j1, c1, h1 = save_leaderboard(entries, out, run_id="test_run")
            # Saving again with the SAME run_id must NOT overwrite j1 or c1!
            j2, c2, h2 = save_leaderboard(entries, out, run_id="test_run")
            self.assertNotEqual(j1, j2)
            self.assertNotEqual(c1, c2)
            self.assertTrue(j1.exists() and j2.exists())
            self.assertTrue(c1.exists() and c2.exists())
            self.assertEqual(h1, h2)

            data = json.loads(j1.read_text(encoding="utf-8"))
            self.assertEqual(len(data["entries"]), 2)
            with c1.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            hist_lines = h1.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(hist_lines), 2)

    def test_recalculate_historical_reports_fixes_legacy_wr_and_cis(self) -> None:
        fixed_row = recalculate_leaderboard_row(
            {
                "rank": 1,
                "agent_name": "champion_negamax",
                "matches": 80,
                "wins": 57,
                "draws": 3,
                "losses": 20,
                "overall_win_rate": 73.12,  # Legacy half-credit value
                "decisive_win_rate": 74.03,
            }
        )
        self.assertEqual(fixed_row["overall_win_rate"], 71.25)
        self.assertEqual(fixed_row["decisive_win_rate"], 74.03)
        self.assertEqual(fixed_row["score_rate"], 73.12)
        self.assertAlmostEqual(fixed_row["wilson_ci_low"], 60.54, delta=0.05)
        self.assertAlmostEqual(fixed_row["wilson_ci_high"], 80.00, delta=0.05)

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            sample_payload = {
                "run_id": "legacy",
                "entries": [
                    {
                        "rank": 1,
                        "agent_name": "champion_negamax",
                        "agent_version": "phase5-v1",
                        "matches": 80,
                        "wins": 57,
                        "draws": 3,
                        "losses": 20,
                        "overall_win_rate": 73.12,
                        "decisive_win_rate": 74.03,
                        "points": 174.0,
                        "points_pct": 72.5,
                        "elo": 1674.7,
                        "avg_turns": 21.66,
                        "avg_territory_adv": -0.22,
                        "avg_ms": 19.54,
                        "max_ms": 58.68,
                        "invalid_actions": 0,
                        "timeouts": 0,
                    }
                ],
            }
            lp = out / "leaderboard_legacy.json"
            lp.write_text(json.dumps(sample_payload), encoding="utf-8")
            hp = out / "leaderboard_history.jsonl"
            hp.write_text(json.dumps(sample_payload) + "\n", encoding="utf-8")
            modified = recalculate_historical_reports(out)
            self.assertIn(lp, modified)
            self.assertIn(hp, modified)
            reloaded = json.loads(lp.read_text(encoding="utf-8"))
            self.assertEqual(reloaded["entries"][0]["overall_win_rate"], 71.25)
            self.assertEqual(reloaded["stats_formula_version"], 2)


if __name__ == "__main__":
    unittest.main()
