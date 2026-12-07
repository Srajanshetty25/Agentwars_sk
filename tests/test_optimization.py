"""Unit tests for Phase 9 optimization workflow, checkpoint preservation, and promotion gating."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from engine.config import AgentConfig
from optimization.experiments import evaluate_phase9_promotion, run_phase9_experiment
from optimization.optimizer import (
    CORE_LEAGUE_OPPONENTS,
    EvolutionaryOptimizer,
    LeagueEvalMetrics,
    default_opponent_specs,
)
from optimization.parameter_space import load_agent_config, save_agent_config
from tournament.statistics import PairedComparison


def _dummy_metrics(
    name: str,
    wr: float,
    *,
    per_opp: dict[str, float] | None = None,
    timeouts: int = 0,
    invalid: int = 0,
    max_ms: float = 50.0,
) -> LeagueEvalMetrics:
    opps = per_opp or {o: wr for o in CORE_LEAGUE_OPPONENTS}
    return LeagueEvalMetrics(
        agent_name=name,
        matches=80,
        wins=int(round(80 * wr / 100.0)),
        draws=0,
        losses=80 - int(round(80 * wr / 100.0)),
        overall_wr=wr,
        decisive_wr=wr,
        score_rate=wr,
        wilson_ci_95=(max(0.0, wr - 8.0), min(100.0, wr + 8.0)),
        bootstrap_ci_95=(max(0.0, wr - 8.0), min(100.0, wr + 8.0)),
        avg_ms=15.0,
        max_ms=max_ms,
        timeouts=timeouts,
        invalid_actions=invalid,
        avg_turns=20.0,
        avg_territory_adv=1.0,
        per_opponent_wdl={o: (8, 0, 2) for o in CORE_LEAGUE_OPPONENTS},
        per_opponent_wr=opps,
        objective_score=wr,
        match_outcomes={},
    )


class TestOptimization(unittest.TestCase):
    def test_promotion_gate_criteria_and_safety(self) -> None:
        ch_val = _dummy_metrics("champion_negamax", 70.0)
        ch_test = _dummy_metrics("champion_negamax", 70.0)
        cl_good_val = _dummy_metrics("challenger_phase9", 78.0)
        cl_good_test = _dummy_metrics("challenger_phase9", 78.0)
        sig_pos = PairedComparison("challenger_phase9", "champion_negamax", 40, 8.0, 2.5, (3.0, 13.0), 12, 24, 4, True)

        ok = evaluate_phase9_promotion(ch_val, cl_good_val, ch_test, cl_good_test, sig_pos)
        self.assertTrue(ok.approved)

        # Reject if territorial regresses significantly
        regressed_opps = {o: 80.0 for o in CORE_LEAGUE_OPPONENTS}
        regressed_opps["territorial"] = 40.0
        cl_reg = _dummy_metrics("challenger_phase9", 76.0, per_opp=regressed_opps)
        bad_reg = evaluate_phase9_promotion(ch_val, cl_good_val, ch_test, cl_reg, sig_pos)
        self.assertFalse(bad_reg.approved)

        # Reject if timeouts or strikes > 0
        cl_to = _dummy_metrics("challenger_phase9", 80.0, timeouts=1)
        bad_to = evaluate_phase9_promotion(ch_val, cl_good_val, ch_test, cl_to, sig_pos)
        self.assertFalse(bad_to.approved)

        # Reject if not statistically significant
        non_sig = PairedComparison("challenger_phase9", "champion_negamax", 40, 3.0, 4.0, (-4.0, 10.0), 8, 26, 6, False)
        bad_sig = evaluate_phase9_promotion(ch_val, cl_good_val, ch_test, cl_good_test, non_sig)
        self.assertFalse(bad_sig.approved)

    def test_optimizer_reproducibility_and_checkpoint_preservation(self) -> None:
        # Fast tiny optimization run using disjoint toy seeds
        opps_tr = default_opponent_specs(("random", "defensive"), budget_ms=15.0)
        opps_va = default_opponent_specs(("random", "defensive"), budget_ms=15.0)
        opt1 = EvolutionaryOptimizer(seed=555)
        r1 = opt1.optimize(
            train_seeds_fast=(940001,),
            train_seeds_full=(940001,),
            val_seeds=(950001,),
            opponents_train=opps_tr,
            opponents_val=opps_va,
            population_size=2,
            generations=1,
            elite_k=1,
            top_k_full_train=1,
            top_k_validation=1,
            budget_ms_train=15.0,
            budget_ms_val=15.0,
        )
        opt2 = EvolutionaryOptimizer(seed=555)
        r2 = opt2.optimize(
            train_seeds_fast=(940001,),
            train_seeds_full=(940001,),
            val_seeds=(950001,),
            opponents_train=opps_tr,
            opponents_val=opps_va,
            population_size=2,
            generations=1,
            elite_k=1,
            top_k_full_train=1,
            top_k_validation=1,
            budget_ms_train=15.0,
            budget_ms_val=15.0,
        )
        self.assertEqual(r1.best_params, r2.best_params)
        self.assertEqual(r1.best_record.validation.timeouts, 0)
        self.assertEqual(r1.best_record.validation.invalid_actions, 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir) / "ckpts"
            out_dir = Path(tmpdir) / "out"
            frozen_marker = ckpt_dir / "champion_phase5_frozen.json"
            save_agent_config(AgentConfig.champion_phase5(), frozen_marker, metadata={"custom_marker": 999})

            rep = run_phase9_experiment(
                train_seeds_fast=(940001,),
                train_seeds_full=(940001,),
                val_seeds=(950001,),
                test_seeds=(960001,),
                population_size=2,
                generations=1,
                elite_k=1,
                top_k_full_train=1,
                top_k_validation=1,
                budget_ms_train=15.0,
                budget_ms_val=15.0,
                budget_ms_test=15.0,
                optimizer_seed=555,
                output_dir=out_dir,
                checkpoints_dir=ckpt_dir,
                profile_budget_ms=40.0,
            )
            # Original frozen champion file must remain untouched
            frozen_payload = json.loads(frozen_marker.read_text(encoding="utf-8"))
            self.assertEqual(frozen_payload["metadata"].get("custom_marker"), 999)
            self.assertEqual(load_agent_config(frozen_marker), AgentConfig.champion_phase5())
            self.assertTrue((ckpt_dir / "best_challenger_config.json").exists())
            self.assertTrue((out_dir / "phase9_experiments.json").exists())
            self.assertEqual(rep.challenger_test.timeouts, 0)
            self.assertEqual(rep.challenger_test.invalid_actions, 0)


if __name__ == "__main__":
    unittest.main()
