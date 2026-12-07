"""Unit tests for training dataset JSONL serialization (training/dataset.py)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from training.dataset import DecisionSample, load_samples_jsonl, save_samples_jsonl


class TestDataset(unittest.TestCase):
    def test_jsonl_roundtrip_and_deduplication(self) -> None:
        s1 = DecisionSample(
            match_id="m1",
            seed=42,
            seat="A",
            turn=1,
            pos=(4, 3),
            opp_visible=(4, 5),
            pickup=False,
            has_bomb=False,
            placed=None,
            legal_actions=("MOVE:N", "MOVE:E"),
            selected_action="MOVE:N",
            opp_action_probs={"MOVE:W": 0.6, "MOVE:S": 0.4},
            eval_components={"total": 12.5, "territory": 10.0},
            territory_advantage=1,
            reward=0.05,
            discounted_return=2.3,
            match_outcome=1.0,
            survival_duration=22,
        )
        s_dup = DecisionSample(
            match_id="m1",
            seed=42,
            seat="A",
            turn=1,
            pos=(4, 3),
            opp_visible=(4, 5),
            pickup=False,
            has_bomb=False,
            placed=None,
            legal_actions=("MOVE:N", "MOVE:E"),
            selected_action="MOVE:N",
            opp_action_probs=None,
            eval_components={"total": 12.5},
            territory_advantage=1,
            reward=0.05,
            discounted_return=2.3,
            match_outcome=1.0,
            survival_duration=22,
        )
        s2 = DecisionSample(
            match_id="m1",
            seed=42,
            seat="B",
            turn=1,
            pos=(4, 5),
            opp_visible=(4, 3),
            pickup=False,
            has_bomb=False,
            placed=(4, 4, 3),
            legal_actions=("MOVE:S",),
            selected_action="MOVE:S",
            opp_action_probs=None,
            eval_components={"total": -12.5},
            territory_advantage=-1,
            reward=-0.05,
            discounted_return=-2.3,
            match_outcome=-1.0,
            survival_duration=22,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "samples.jsonl"
            written = save_samples_jsonl(path, [s1, s_dup, s2], deduplicate=True)
            self.assertEqual(written, 2)
            loaded = load_samples_jsonl(path)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0], s1)
            self.assertEqual(loaded[1], s2)


if __name__ == "__main__":
    unittest.main()
