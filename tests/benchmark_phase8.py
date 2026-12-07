"""Phase 8 Automated 9-Agent Multi-Seed Tournament, Profiling & Report Generator."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from tournament.leaderboard import build_leaderboard, save_leaderboard
from tournament.profiling import profile_agent_scenarios
from tournament.runner import (
    TournamentConfig,
    TournamentRunner,
    default_nine_competitors,
)


def run_phase8_benchmark() -> None:
    results_dir = Path("tournament/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    # Disjoint evaluation seeds (never overlapping Phase 7 training 2026.. or val 500_000..)
    seeds = (710001, 710002, 710003, 710004, 710005)
    competitors = default_nine_competitors(budget_ms=50.0)
    cfg = TournamentConfig(
        seeds=seeds,
        paired_mirrored_seats=True,  # 2 mirrored matches/seed * 5 seeds = 10 matches/pair (360 total!)
        turn_budget_ms=50.0,
        timeout_threshold_ms=2900.0,
    )

    runner = TournamentRunner()
    result = runner.run_round_robin(competitors, cfg)
    leaderboard = build_leaderboard(result)
    paired_cc = runner.paired_scores_for_agents(result, "challenger_phase6", "champion_negamax")
    promotion = runner.evaluate_promotion_gate("champion_negamax", "challenger_phase6", result)

    # Profile Champion and Challenger on 6 difficult situations at full competition budget (1550ms)
    prof_champ_rows, prof_champ_summary = profile_agent_scenarios("champion_negamax", budget_ms=1550.0)
    prof_chall_rows, prof_chall_summary = profile_agent_scenarios("challenger_phase6", budget_ms=1550.0)

    run_id = "phase8_eval"
    lb_json, lb_csv, lb_hist = save_leaderboard(
        leaderboard,
        results_dir,
        run_id=run_id,
        metadata={"seeds": list(seeds), "paired_mirrored_seats": True, "total_matches": len(result.matches)},
    )

    # Save comprehensive JSON report
    report_json = results_dir / "phase8_report.json"
    report_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": list(seeds),
        "total_matches": len(result.matches),
        "failed_matches": result.failed_matches,
        "elapsed_seconds": round(result.elapsed_seconds, 2),
        "leaderboard": [asdict(e) for e in leaderboard],
        "agent_stats": {k: asdict(v) for k, v in result.agent_stats.items()},
        "pairwise_wdl": {f"{a}__vs__{b}": list(wdl) for (a, b), wdl in result.pairwise_wdl.items()},
        "seed_win_rates": {str(s): mp for s, mp in result.seed_win_rates.items()},
        "champion_vs_challenger_paired": asdict(paired_cc),
        "promotion_decision": asdict(promotion),
        "profiling": {
            "champion": {
                "summary": asdict(prof_champ_summary),
                "scenarios": [asdict(r) for r in prof_champ_rows],
            },
            "challenger": {
                "summary": asdict(prof_chall_summary),
                "scenarios": [asdict(r) for r in prof_chall_rows],
            },
        },
        "warnings": result.warnings,
    }
    report_json.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    # Save human-readable Markdown report
    lines: list[str] = [
        "# Phase 8 Automated Tournament & Benchmark Report",
        "",
        f"- **Competitors:** {len(competitors)}",
        f"- **Seeds:** {list(seeds)} (`paired_mirrored_seats=True`, {len(seeds) * (2 if cfg.paired_mirrored_seats else 1)} matches/pair)",
        f"- **Total Matches Completed:** {len(result.matches)} (failed: {result.failed_matches}) in {result.elapsed_seconds:.2f}s",
        "",
        "## 1. Leaderboard",
        "",
        "| Rank | Agent | Version | Matches | W-D-L | Overall WR% | Decisive WR% | Pts | Pts% | Elo | 95% Wilson CI | AvgT | AvgMs | MaxMs | TO | Strk |",
        "|---:|---|---|---:|:---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|",
    ]
    for e in leaderboard:
        st = result.agent_stats[e.agent_name]
        lines.append(
            f"| {e.rank} | `{e.agent_name}` | {e.agent_version} | {e.matches} | {e.wins}-{e.draws}-{e.losses} | "
            f"{e.overall_win_rate:.1f}% | {e.decisive_win_rate:.1f}% | {e.points:.0f} | {e.points_pct:.1f}% | "
            f"{e.elo:.1f} | [{st.wilson_ci_95[0]:.1f}%, {st.wilson_ci_95[1]:.1f}%] | {e.avg_turns:.1f} | "
            f"{e.avg_ms:.2f} | {e.max_ms:.2f} | {e.timeouts} | {e.invalid_actions} |"
        )

    lines.extend(["", "## 2. Champion vs Challenger Comparison", ""])
    lines.append(
        f"- **Paired Comparison (`challenger_phase6` vs `champion_negamax`, n={paired_cc.paired_count}):** "
        f"mean diff `{paired_cc.mean_diff_pct:+.2f}%` (SE `{paired_cc.std_err_pct:.2f}%`), "
        f"95% Bootstrap CI `[{paired_cc.bootstrap_ci_95[0]:+.2f}%, {paired_cc.bootstrap_ci_95[1]:+.2f}%]`, "
        f"significant=`{paired_cc.statistically_significant}`"
    )
    h2h = result.pairwise_wdl.get(("challenger_phase6", "champion_negamax"), (0, 0, 0))
    lines.append(f"- **Direct Head-to-Head:** `challenger_phase6` vs `champion_negamax`: `{h2h[0]}W-{h2h[1]}D-{h2h[2]}L`")
    lines.append(f"- **Promotion Gate Approved:** `{promotion.approved}`")
    for r in promotion.reasons:
        lines.append(f"  - {r}")
    for w in promotion.warnings:
        lines.append(f"  - Warning: {w}")

    lines.extend(["", "## 3. Performance Profiling (6 Difficult Situations, Full 1550 ms Cap)", ""])
    for lbl, summary, rows in (
        ("Champion (`champion_negamax`)", prof_champ_summary, prof_champ_rows),
        ("Challenger (`challenger_phase6`)", prof_chall_summary, prof_chall_rows),
    ):
        lines.append(
            f"### {lbl} — mean={summary.mean_ms:.2f}ms, median={summary.median_ms:.2f}ms, "
            f"p95={summary.p95_ms:.2f}ms, p99={summary.p99_ms:.2f}ms, max={summary.max_ms:.2f}ms, timeouts={summary.timeout_count}"
        )
        lines.append("")
        lines.append("| Scenario | Mode | Action | Total ms | Tracker ms | OppModel ms | Eval ms | Search ms |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|")
        for r in rows:
            lines.append(
                f"| `{r.scenario}` | `{r.mode}` | `{r.chosen_action}` | {r.total_ms:.2f} | "
                f"{r.tracker_ms:.3f} | {r.opponent_model_ms:.3f} | {r.evaluation_ms:.3f} | {r.search_ms:.2f} |"
            )
        lines.append("")

    report_md = results_dir / "phase8_report.md"
    report_md.write_text("\n".join(lines), encoding="utf-8")

    print(f"Tournament completed: {len(result.matches)} matches in {result.elapsed_seconds:.2f}s (failed={result.failed_matches})")
    print(f"Saved: {lb_json}, {lb_csv}, {lb_hist}, {report_json}, {report_md}\n")
    print(report_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    run_phase8_benchmark()
