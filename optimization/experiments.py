"""End-to-end Phase 9 experiment runner: optimize, validate, test on held-out seeds, and gate promotion."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from engine.config import AgentConfig
from optimization.optimizer import (
    CORE_LEAGUE_OPPONENTS,
    EvolutionaryOptimizer,
    LeagueEvalMetrics,
    OptimizationResult,
    default_opponent_specs,
    evaluate_spec_against_opponents,
    paired_eval_metrics_comparison,
)
from optimization.parameter_space import (
    DEFAULT_HELD_OUT_TEST_SEEDS,
    DEFAULT_PARAM_SPECS,
    DEFAULT_TRAIN_SEEDS_FAST,
    DEFAULT_TRAIN_SEEDS_FULL,
    DEFAULT_VAL_SEEDS,
    agent_config_to_params,
    save_agent_config,
    validate_seed_splits,
)
from tournament.profiling import DifficultScenarioResult, LatencyProfile, profile_agent_scenarios
from tournament.runner import CompetitorSpec, PromotionDecision, TournamentRunner
from tournament.statistics import PairedComparison


@dataclass(frozen=True, slots=True)
class ExperimentReport:
    """Complete Phase 9 optimization, validation, held-out, and promotion report."""

    timestamp_utc: str
    algorithm: str
    candidate_count: int
    total_matches: int
    elapsed_seconds: float
    train_seeds_fast: tuple[int, ...]
    train_seeds_full: tuple[int, ...]
    val_seeds: tuple[int, ...]
    test_seeds: tuple[int, ...]
    optimization: OptimizationResult
    champion_test: LeagueEvalMetrics
    challenger_test: LeagueEvalMetrics
    paired_test_vs_champion: PairedComparison
    h2h_challenger_vs_champion: tuple[int, int, int]
    promotion_decision: PromotionDecision
    champion_profile_summary: LatencyProfile
    champion_profile_rows: tuple[DifficultScenarioResult, ...]
    challenger_profile_summary: LatencyProfile
    challenger_profile_rows: tuple[DifficultScenarioResult, ...]
    checkpoint_paths: dict[str, str]


def evaluate_phase9_promotion(
    champion_val: LeagueEvalMetrics,
    challenger_val: LeagueEvalMetrics,
    champion_test: LeagueEvalMetrics,
    challenger_test: LeagueEvalMetrics,
    paired_test: PairedComparison,
    *,
    min_gain_pct: float = 2.0,
    max_allowed_ms: float = 2500.0,
) -> PromotionDecision:
    """Apply strict multi-split, style-coverage, safety, and statistical Champion Promotion Gate."""
    reasons: list[str] = []
    warnings: list[str] = []
    approved = True

    val_diff = challenger_val.overall_wr - champion_val.overall_wr
    test_diff = challenger_test.overall_wr - champion_test.overall_wr

    if val_diff <= 0.0:
        approved = False
        reasons.append(
            f"Validation WR did not improve over Champion ({challenger_val.overall_wr:.2f}% vs {champion_val.overall_wr:.2f}%)"
        )
    if test_diff < min_gain_pct:
        approved = False
        reasons.append(
            f"Held-out WR gain {test_diff:+.2f}% is below required +{min_gain_pct:.1f}% "
            f"(Challenger {challenger_test.overall_wr:.2f}% vs Champion {champion_test.overall_wr:.2f}%)"
        )
    if not paired_test.statistically_significant or paired_test.mean_diff_pct <= 0.0:
        approved = False
        reasons.append(
            f"Held-out paired comparison not statistically significant "
            f"(mean diff {paired_test.mean_diff_pct:+.2f}%, "
            f"95% CI [{paired_test.bootstrap_ci_95[0]:+.2f}%, {paired_test.bootstrap_ci_95[1]:+.2f}%], "
            f"n={paired_test.paired_count})"
        )

    for opp_name in CORE_LEAGUE_OPPONENTS:
        c_wr = champion_test.per_opponent_wr.get(opp_name, 0.0)
        l_wr = challenger_test.per_opponent_wr.get(opp_name, 0.0)
        if l_wr < c_wr - 12.0:
            warnings.append(f"Regression vs {opp_name}: Challenger {l_wr:.1f}% vs Champion {c_wr:.1f}%")
            if opp_name in ("greedy", "territorial") or l_wr < 45.0:
                approved = False
                reasons.append(
                    f"Significant matchup regression vs {opp_name} ({l_wr:.1f}% vs Champion {c_wr:.1f}%)"
                )

    if challenger_test.invalid_actions > 0:
        approved = False
        reasons.append(f"Challenger incurred {challenger_test.invalid_actions} invalid action(s)")
    if challenger_test.timeouts > 0:
        approved = False
        reasons.append(f"Challenger incurred {challenger_test.timeouts} timeout(s)")
    if challenger_test.max_ms > max_allowed_ms:
        approved = False
        reasons.append(f"Challenger max latency {challenger_test.max_ms:.1f}ms exceeds {max_allowed_ms:.0f}ms")

    if approved:
        reasons.append(
            f"APPROVED: Reproducible improvement on Validation ({val_diff:+.2f}%) and Held-Out Test "
            f"({test_diff:+.2f}%, 95% CI [{paired_test.bootstrap_ci_95[0]:+.2f}%, {paired_test.bootstrap_ci_95[1]:+.2f}%]) "
            f"with 0 timeouts and 0 strikes."
        )

    return PromotionDecision(
        approved=approved,
        champion_name="champion_negamax",
        challenger_name=challenger_test.agent_name,
        champion_version="phase5-v1",
        challenger_version="phase9-opt",
        reasons=tuple(reasons),
        warnings=tuple(warnings),
    )


def _metrics_to_jsonable(m: LeagueEvalMetrics) -> dict[str, Any]:
    d = asdict(m)
    d["match_outcomes"] = {f"{k[0]}__{k[1]}__{k[2]}": v for k, v in m.match_outcomes.items()}
    return d


def run_phase9_experiment(
    *,
    train_seeds_fast: tuple[int, ...] = DEFAULT_TRAIN_SEEDS_FAST,
    train_seeds_full: tuple[int, ...] = DEFAULT_TRAIN_SEEDS_FULL,
    val_seeds: tuple[int, ...] = DEFAULT_VAL_SEEDS,
    test_seeds: tuple[int, ...] = DEFAULT_HELD_OUT_TEST_SEEDS,
    population_size: int = 8,
    generations: int = 3,
    elite_k: int = 3,
    top_k_full_train: int = 5,
    top_k_validation: int = 3,
    budget_ms_train: float = 28.0,
    budget_ms_val: float = 35.0,
    budget_ms_test: float = 45.0,
    optimizer_seed: int = 2029,
    output_dir: str | Path = "optimization/results",
    checkpoints_dir: str | Path = "optimization/checkpoints",
    profile_budget_ms: float = 1550.0,
) -> ExperimentReport:
    """Execute the full Phase 9 pipeline with strict split isolation and persistence."""
    t0 = time.perf_counter()
    validate_seed_splits(train_seeds_full, val_seeds, test_seeds)
    if not set(train_seeds_fast).issubset(set(train_seeds_full)):
        raise ValueError("train_seeds_fast must be a subset of train_seeds_full")

    ckpt_dir = Path(checkpoints_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Preserve frozen Phase 5 Champion config checkpoint (write only if absent)
    frozen_champ_cfg = AgentConfig.champion_phase5()
    champ_ckpt_path = ckpt_dir / "champion_phase5_frozen.json"
    if not champ_ckpt_path.exists():
        save_agent_config(
            frozen_champ_cfg,
            champ_ckpt_path,
            metadata={"frozen": True, "phase": 5, "note": "Preserved original Champion"},
        )

    # Step 2-6: Evolutionary Optimization on Train + Validation Overfit Filtering
    opponents_train = default_opponent_specs(CORE_LEAGUE_OPPONENTS, budget_ms=budget_ms_train)
    opponents_val = default_opponent_specs(
        (*CORE_LEAGUE_OPPONENTS, "champion_negamax"),
        budget_ms=budget_ms_val,
    )
    opt = EvolutionaryOptimizer(seed=optimizer_seed)
    opt_res = opt.optimize(
        train_seeds_fast=train_seeds_fast,
        train_seeds_full=train_seeds_full,
        val_seeds=val_seeds,
        opponents_train=opponents_train,
        opponents_val=opponents_val,
        population_size=population_size,
        generations=generations,
        elite_k=elite_k,
        top_k_full_train=top_k_full_train,
        top_k_validation=top_k_validation,
        budget_ms_train=budget_ms_train,
        budget_ms_val=budget_ms_val,
    )

    # Step 7: Save best Challenger separately
    challenger_ckpt_path = ckpt_dir / "best_challenger_config.json"
    save_agent_config(
        opt_res.best_config,
        challenger_ckpt_path,
        metadata={
            "optimizer_seed": optimizer_seed,
            "candidate_id": opt_res.best_record.candidate_id,
            "generation": opt_res.best_record.generation,
            "val_overall_wr": round(opt_res.best_record.validation.overall_wr, 2)
            if opt_res.best_record.validation
            else None,
        },
    )

    # Step 8: Untouched Held-Out Evaluation (Champion vs Best Challenger across all opponents + H2H)
    runner = TournamentRunner()
    champ_test_spec = CompetitorSpec("champion_negamax", "champion_negamax", "phase5-v1", budget_ms=budget_ms_test)
    chall_test_spec = CompetitorSpec(
        "challenger_phase9",
        "configured",
        "phase9-opt",
        budget_ms=budget_ms_test,
        agent_config=opt_res.best_config,
    )
    opps_for_champ = default_opponent_specs(
        (*CORE_LEAGUE_OPPONENTS, "challenger_phase6"),
        budget_ms=budget_ms_test,
    ) + (chall_test_spec,)
    opps_for_chall = default_opponent_specs(
        (*CORE_LEAGUE_OPPONENTS, "challenger_phase6", "champion_negamax"),
        budget_ms=budget_ms_test,
    )

    champ_test = evaluate_spec_against_opponents(
        champ_test_spec, opps_for_champ, seeds=test_seeds, budget_ms=budget_ms_test, runner=runner
    )
    chall_test = evaluate_spec_against_opponents(
        chall_test_spec, opps_for_chall, seeds=test_seeds, budget_ms=budget_ms_test, runner=runner
    )
    total_matches = opt_res.total_matches + champ_test.matches + chall_test.matches

    paired_test = paired_eval_metrics_comparison(
        chall_test,
        champ_test,
        exclude_opponents=("champion_negamax", "challenger_phase9"),
    )
    h2h = chall_test.per_opponent_wdl.get("champion_negamax", (0, 0, 0))

    assert opt_res.best_record.validation is not None
    promotion = evaluate_phase9_promotion(
        opt_res.champion_validation,
        opt_res.best_record.validation,
        champ_test,
        chall_test,
        paired_test,
    )

    ckpt_paths = {
        "champion_frozen": str(champ_ckpt_path),
        "best_challenger": str(challenger_ckpt_path),
    }
    if promotion.approved:
        promoted_path = ckpt_dir / "promoted_champion_candidate.json"
        save_agent_config(
            opt_res.best_config,
            promoted_path,
            metadata={"promoted": True, "held_out_wr": round(chall_test.overall_wr, 2)},
        )
        ckpt_paths["promoted_challenger"] = str(promoted_path)

    # Profile both on 6 difficult scenarios
    prof_champ_rows, prof_champ_summary = profile_agent_scenarios(
        "champion_negamax", budget_ms=profile_budget_ms
    )
    prof_chall_rows, prof_chall_summary = profile_agent_scenarios(
        "configured", budget_ms=profile_budget_ms, agent_config=opt_res.best_config
    )

    ts = datetime.now(timezone.utc).isoformat()
    report = ExperimentReport(
        timestamp_utc=ts,
        algorithm="Multi-Objective Evolutionary Strategy (Elitist Crossover + Gaussian Perturbation + Disjoint Train/Val/Held-Out Gate)",
        candidate_count=len(opt_res.candidates),
        total_matches=total_matches,
        elapsed_seconds=time.perf_counter() - t0,
        train_seeds_fast=train_seeds_fast,
        train_seeds_full=train_seeds_full,
        val_seeds=val_seeds,
        test_seeds=test_seeds,
        optimization=opt_res,
        champion_test=champ_test,
        challenger_test=chall_test,
        paired_test_vs_champion=paired_test,
        h2h_challenger_vs_champion=h2h,
        promotion_decision=promotion,
        champion_profile_summary=prof_champ_summary,
        champion_profile_rows=tuple(prof_champ_rows),
        challenger_profile_summary=prof_chall_summary,
        challenger_profile_rows=tuple(prof_chall_rows),
        checkpoint_paths=ckpt_paths,
    )

    _save_experiment_outputs(report, out_dir)
    return report


def _save_experiment_outputs(report: ExperimentReport, out_dir: Path) -> None:
    default_p = agent_config_to_params(AgentConfig.challenger_phase6())
    opt = report.optimization
    best_p = opt.best_params
    changed_params = {
        k: {"baseline": default_p[k], "optimized": best_p[k]}
        for k in best_p
        if best_p[k] != default_p.get(k)
    }

    cand_logs = []
    for rec in opt.candidates:
        cand_logs.append(
            {
                "candidate_id": rec.candidate_id,
                "generation": rec.generation,
                "params": rec.params,
                "train_fast_wr": round(rec.train_fast.overall_wr, 2),
                "train_fast_obj": round(rec.train_fast.objective_score, 2),
                "train_full_wr": round(rec.train_full.overall_wr, 2) if rec.train_full else None,
                "train_full_obj": round(rec.train_full.objective_score, 2) if rec.train_full else None,
                "val_wr": round(rec.validation.overall_wr, 2) if rec.validation else None,
                "val_obj": round(rec.validation.objective_score, 2) if rec.validation else None,
                "overfit_rejected": rec.overfit_rejected,
                "overfit_reason": rec.overfit_reason,
            }
        )

    payload = {
        "timestamp_utc": report.timestamp_utc,
        "algorithm": report.algorithm,
        "parameters_count": len(DEFAULT_PARAM_SPECS),
        "candidate_count": report.candidate_count,
        "total_matches": report.total_matches,
        "elapsed_seconds": round(report.elapsed_seconds, 2),
        "seed_splits": {
            "train_fast": list(report.train_seeds_fast),
            "train_full": list(report.train_seeds_full),
            "validation": list(report.val_seeds),
            "held_out_test": list(report.test_seeds),
        },
        "best_params": best_p,
        "changed_from_phase6_default": changed_params,
        "champion_train_fast": _metrics_to_jsonable(opt.champion_train_fast),
        "champion_train_full": _metrics_to_jsonable(opt.champion_train_full),
        "champion_validation": _metrics_to_jsonable(opt.champion_validation),
        "best_challenger_train_full": _metrics_to_jsonable(opt.best_record.train_full)
        if opt.best_record.train_full
        else None,
        "best_challenger_validation": _metrics_to_jsonable(opt.best_record.validation)
        if opt.best_record.validation
        else None,
        "champion_held_out_test": _metrics_to_jsonable(report.champion_test),
        "challenger_held_out_test": _metrics_to_jsonable(report.challenger_test),
        "paired_test_vs_champion": asdict(report.paired_test_vs_champion),
        "h2h_challenger_vs_champion": list(report.h2h_challenger_vs_champion),
        "promotion_decision": asdict(report.promotion_decision),
        "profiling": {
            "champion": {
                "summary": asdict(report.champion_profile_summary),
                "scenarios": [asdict(r) for r in report.champion_profile_rows],
            },
            "challenger": {
                "summary": asdict(report.challenger_profile_summary),
                "scenarios": [asdict(r) for r in report.challenger_profile_rows],
            },
        },
        "candidates": cand_logs,
        "checkpoints": report.checkpoint_paths,
    }
    (out_dir / "phase9_experiments.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Markdown report
    ch_t = report.champion_test
    cl_t = report.challenger_test
    val_rec = opt.best_record.validation
    tr_rec = opt.best_record.train_full
    lines = [
        "# Phase 9 Parameter Optimization & Validation Report",
        "",
        f"- **Algorithm:** {report.algorithm}",
        f"- **Distinct Candidates Tested:** {report.candidate_count}",
        f"- **Total Matches Simulated:** {report.total_matches} in {report.elapsed_seconds:.2f}s",
        f"- **Promotion Approved:** `{report.promotion_decision.approved}`",
        "",
        "## 1. Split Comparison (Frozen Phase 5 Champion vs Best Phase 9 Challenger)",
        "",
        "| Split | Champion WR% | Champion AvgMs | Challenger WR% | Challenger AvgMs | Challenger Obj |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Train Full ({len(report.train_seeds_full)} seeds) | {opt.champion_train_full.overall_wr:.2f}% | {opt.champion_train_full.avg_ms:.2f} | {tr_rec.overall_wr if tr_rec else 0.0:.2f}% | {tr_rec.avg_ms if tr_rec else 0.0:.2f} | {tr_rec.objective_score if tr_rec else 0.0:.2f} |",
        f"| Validation ({len(report.val_seeds)} seeds) | {opt.champion_validation.overall_wr:.2f}% | {opt.champion_validation.avg_ms:.2f} | {val_rec.overall_wr if val_rec else 0.0:.2f}% | {val_rec.avg_ms if val_rec else 0.0:.2f} | {val_rec.objective_score if val_rec else 0.0:.2f} |",
        f"| Held-Out Test ({len(report.test_seeds)} seeds) | {ch_t.overall_wr:.2f}% | {ch_t.avg_ms:.2f} | {cl_t.overall_wr:.2f}% | {cl_t.avg_ms:.2f} | {cl_t.objective_score:.2f} |",
        "",
        "## 2. Held-Out Test Win Rate by Opponent Style",
        "",
        "| Opponent | Champion W-D-L | Champion WR% | Challenger W-D-L | Challenger WR% | Delta |",
        "|---|:---:|---:|:---:|---:|---:|",
    ]
    for opp_name in (*CORE_LEAGUE_OPPONENTS, "challenger_phase6"):
        cw, cd, cl = ch_t.per_opponent_wdl.get(opp_name, (0, 0, 0))
        lw, ld, ll = cl_t.per_opponent_wdl.get(opp_name, (0, 0, 0))
        c_wr = ch_t.per_opponent_wr.get(opp_name, 0.0)
        l_wr = cl_t.per_opponent_wr.get(opp_name, 0.0)
        lines.append(
            f"| `{opp_name}` | {cw}-{cd}-{cl} | {c_wr:.2f}% | {lw}-{ld}-{ll} | {l_wr:.2f}% | {l_wr - c_wr:+.2f}% |"
        )
    h2h = report.h2h_challenger_vs_champion
    lines.extend(
        [
            "",
            f"- **Direct Head-to-Head (`challenger_phase9` vs `champion_negamax`):** `{h2h[0]}W-{h2h[1]}D-{h2h[2]}L`",
            f"- **Paired Held-Out Diff (`n={report.paired_test_vs_champion.paired_count}`):** "
            f"`{report.paired_test_vs_champion.mean_diff_pct:+.2f}%` "
            f"(95% Bootstrap CI `[{report.paired_test_vs_champion.bootstrap_ci_95[0]:+.2f}%, "
            f"{report.paired_test_vs_champion.bootstrap_ci_95[1]:+.2f}%]`, "
            f"sig=`{report.paired_test_vs_champion.statistically_significant}`)",
            "",
            "## 3. Promotion Decision Reasons",
            "",
        ]
    )
    for r in report.promotion_decision.reasons:
        lines.append(f"- {r}")
    for w in report.promotion_decision.warnings:
        lines.append(f"- Warning: {w}")
    (out_dir / "phase9_report.md").write_text("\n".join(lines), encoding="utf-8")
