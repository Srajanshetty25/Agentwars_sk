"""Unit tests for central AgentConfig parameter space, bounds, splits, and serialization."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from engine.config import AgentConfig
from optimization.parameter_space import (
    DEFAULT_HELD_OUT_TEST_SEEDS,
    DEFAULT_PARAM_SPECS,
    DEFAULT_TRAIN_SEEDS_FULL,
    DEFAULT_VAL_SEEDS,
    agent_config_to_params,
    clamp_params,
    crossover_params,
    load_agent_config,
    params_to_agent_config,
    perturb_params,
    sample_random_params,
    save_agent_config,
    validate_seed_splits,
)


class TestParameterSpace(unittest.TestCase):
    def test_parameter_bounds_sampling_and_reproducibility(self) -> None:
        r1 = random.Random(123)
        r2 = random.Random(123)
        s1 = sample_random_params(r1)
        s2 = sample_random_params(r2)
        self.assertEqual(s1, s2)

        extreme = {sp.name: (sp.high + 1000.0 if i % 2 == 0 else sp.low - 1000.0) for i, sp in enumerate(DEFAULT_PARAM_SPECS)}
        clamped = clamp_params(extreme)
        for sp in DEFAULT_PARAM_SPECS:
            val = clamped[sp.name]
            self.assertGreaterEqual(val, sp.low)
            self.assertLessEqual(val, sp.high)
            if sp.kind == "int":
                self.assertIsInstance(val, int)

        child = crossover_params(s1, perturb_params(s1, r1), r1)
        for sp in DEFAULT_PARAM_SPECS:
            self.assertGreaterEqual(child[sp.name], sp.low)
            self.assertLessEqual(child[sp.name], sp.high)

    def test_agent_config_roundtrip_and_checkpoint_io(self) -> None:
        raw = sample_random_params(random.Random(77))
        cfg = params_to_agent_config(raw, name="test_cand", version="v0")
        back = agent_config_to_params(cfg)
        self.assertEqual(raw["eval.territory"], back["eval.territory"])
        self.assertEqual(raw["search.negamax_screen_depth"], back["search.negamax_screen_depth"])

        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "cand.json"
            save_agent_config(cfg, p, metadata={"tag": "unit"})
            loaded = load_agent_config(p)
            self.assertEqual(loaded, cfg)

        # Phase 5 Champion default stays cleanly distinguishable
        ch5 = AgentConfig.champion_phase5()
        self.assertFalse(ch5.enable_opening)
        self.assertFalse(ch5.enable_opponent_model)

    def test_seed_split_separation_rejects_overlap(self) -> None:
        validate_seed_splits(DEFAULT_TRAIN_SEEDS_FULL, DEFAULT_VAL_SEEDS, DEFAULT_HELD_OUT_TEST_SEEDS)
        with self.assertRaises(ValueError):
            validate_seed_splits((910001, 920001), (920001, 920002), (930001,))
        with self.assertRaises(ValueError):
            validate_seed_splits((910001,), (920001,), (910001,))
        with self.assertRaises(ValueError):
            validate_seed_splits((710001,), (920001,), (930001,))


if __name__ == "__main__":
    unittest.main()
