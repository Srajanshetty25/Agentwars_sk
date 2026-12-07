"""Unit tests for the reproducible RL training pipeline (training/train.py)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from training.rl_agent import RLCheckpoint
from training.train import TrainingConfig, run_training


class TestTrainingPipeline(unittest.TestCase):
    def test_training_pipeline_runs_and_respects_checkpoint_gating(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ckpt_dir = root / "checkpoints"
            ds_dir = root / "datasets"
            log_dir = root / "logs"

            cfg = TrainingConfig(
                seed=77,
                epochs=2,
                matches_per_opponent_per_epoch=1,
                val_matches_per_opponent=1,
                budget_ms=15.0,
            )
            rep = run_training(
                cfg,
                checkpoint_dir=ckpt_dir,
                dataset_dir=ds_dir,
                logs_dir=log_dir,
                save_dataset=True,
            )
            self.assertEqual(rep.total_train_matches, 18)  # 2 epochs * 9 opponents * 1 match
            self.assertGreater(rep.total_samples_collected, 0)
            self.assertTrue((ckpt_dir / "best_rl_checkpoint.json").exists())
            self.assertTrue(Path(rep.dataset_path).exists())
            self.assertTrue(rep.promoted_over_previous)

            # Create an artificially unbeatable checkpoint (win_rate=99.9%) and verify
            # a second training run does NOT overwrite the stronger checkpoint!
            strong = RLCheckpoint.load(ckpt_dir / "best_rl_checkpoint.json")
            unbeatable = RLCheckpoint(
                version=99,
                seed=strong.seed,
                train_matches=999,
                feature_names=strong.feature_names,
                weights=strong.weights,
                training_config=strong.training_config,
                reward_config=strong.reward_config,
                eval_results={"overall_win_rate": 99.9},
            )
            unbeatable.save(ckpt_dir / "best_rl_checkpoint.json")

            rep2 = run_training(
                cfg,
                checkpoint_dir=ckpt_dir,
                dataset_dir=ds_dir,
                logs_dir=log_dir,
                save_dataset=False,
            )
            self.assertFalse(rep2.promoted_over_previous)
            still_best = RLCheckpoint.load(ckpt_dir / "best_rl_checkpoint.json")
            self.assertEqual(still_best.version, 99)


if __name__ == "__main__":
    unittest.main()
