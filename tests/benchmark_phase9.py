"""Phase 9 Multi-Seed Parameter Optimization, Validation & Held-Out Benchmark Script."""

from __future__ import annotations

from optimization.experiments import run_phase9_experiment
from optimization.optimizer import CORE_LEAGUE_OPPONENTS


def run_phase9_benchmark() -> None:
    report = run_phase9_experiment(
        population_size=8,
        generations=3,
        elite_k=3,
        top_k_full_train=5,
        top_k_validation=3,
        budget_ms_train=25.0,
        budget_ms_val=35.0,
        budget_ms_test=45.0,
        optimizer_seed=2029,
        output_dir="optimization/results",
        checkpoints_dir="optimization/checkpoints",
        profile_budget_ms=1550.0,
    )

    opt = report.optimization
    val_m = opt.best_record.validation
    tr_m = opt.best_record.train_full
    ch_t = report.champion_test
    cl_t = report.challenger_test
    print(
        f"Phase 9 complete: {report.candidate_count} candidates, "
        f"{report.total_matches} matches in {report.elapsed_seconds:.2f}s"
    )
    print(f"Promotion Approved: {report.promotion_decision.approved}")
    for r in report.promotion_decision.reasons:
        print(f"  Reason: {r}")
    for w in report.promotion_decision.warnings:
        print(f"  Warning: {w}")
    print(
        f"Train Full ({len(report.train_seeds_full)} seeds): "
        f"Champ={opt.champion_train_full.overall_wr:.2f}% | "
        f"Chall={tr_m.overall_wr if tr_m else 0.0:.2f}%"
    )
    print(
        f"Validation ({len(report.val_seeds)} seeds): "
        f"Champ={opt.champion_validation.overall_wr:.2f}% | "
        f"Chall={val_m.overall_wr if val_m else 0.0:.2f}%"
    )
    print(
        f"Held-Out Test ({len(report.test_seeds)} seeds): "
        f"Champ={ch_t.overall_wr:.2f}% (AvgMs={ch_t.avg_ms:.2f}, MaxMs={ch_t.max_ms:.2f}) | "
        f"Chall={cl_t.overall_wr:.2f}% (AvgMs={cl_t.avg_ms:.2f}, MaxMs={cl_t.max_ms:.2f})"
    )
    print(f"H2H (Challenger vs Champion): {report.h2h_challenger_vs_champion}")
    print("Held-Out per-opponent WR:")
    for opp in (*CORE_LEAGUE_OPPONENTS, "challenger_phase6"):
        print(
            f"  {opp:18s}: Champ={ch_t.per_opponent_wr.get(opp, 0.0):5.1f}% "
            f"| Chall={cl_t.per_opponent_wr.get(opp, 0.0):5.1f}%"
        )
    print(
        f"Profiling (1550ms cap): Champ mean={report.champion_profile_summary.mean_ms:.2f}ms "
        f"max={report.champion_profile_summary.max_ms:.2f}ms | "
        f"Chall mean={report.challenger_profile_summary.mean_ms:.2f}ms "
        f"max={report.challenger_profile_summary.max_ms:.2f}ms"
    )


if __name__ == "__main__":
    run_phase9_benchmark()
