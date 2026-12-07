"""Phase 7 Evaluation: Training Experiment + Champion vs Challenger vs Experimental RL.

Runs reproducible self-play training (saving checkpoint & JSONL dataset), then
benchmarks all three agents on held-out seeds across 6 opponent archetypes plus
pairwise head-to-head series, reporting:
- Win / Draw / Loss rates + 95% Wilson Score Confidence Intervals
- Average survival time (turns) & average territory advantage
- Average & worst-case decision time (ms)
- Timeout frequency & invalid-action strike frequency
"""

from __future__ import annotations

import math
import time
from pathlib import Path

from training.rl_agent import FEATURE_NAMES, LinearRLAgent, RLCheckpoint
from training.self_play import SelfPlayConfig, SelfPlayRunner, SelfPlaySummary
from training.train import TrainingConfig, run_training


def wilson_ci_95(successes: float, n: int) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (in %) for ``successes / n``."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.96
    p = successes / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0))


def _evaluate_agent(
    runner: SelfPlayRunner,
    agent_kind: str,
    opponents: tuple[str, ...],
    *,
    matches_per_opp: int,
    base_seed: int,
    budget_ms: float,
    rl_agent: LinearRLAgent | None = None,
) -> tuple[list[SelfPlaySummary], dict[str, float]]:
    summaries: list[SelfPlaySummary] = []
    tot_w = tot_d = tot_l = tot_to = tot_strk = 0
    tot_turns = 0.0
    terr_weighted = 0.0
    ms_weighted = 0.0
    max_ms = 0.0

    for idx, opp in enumerate(opponents):
        cfg = SelfPlayConfig(
            num_matches=matches_per_opp,
            base_seed=base_seed + idx * 1_000,
            alternate_seats=True,
            budget_ms=budget_ms,
        )
        s, _ = runner.run_series(
            agent_kind,
            opp,
            cfg,
            rl_agent_a=rl_agent,
            epsilon_a=0.0,
            collect_traces=True,
        )
        summaries.append(s)
        tot_w += s.wins_a
        tot_d += s.draws
        tot_l += s.losses_a
        tot_to += s.timeouts_a
        tot_strk += s.strikes_a
        tot_turns += s.avg_turns * s.matches
        terr_weighted += s.avg_territory_adv_a * s.matches
        ms_weighted += s.avg_ms_a * s.matches
        if s.max_ms_a > max_ms:
            max_ms = s.max_ms_a

    n = max(1, tot_w + tot_d + tot_l)
    wr = (tot_w + 0.5 * tot_d) / n * 100.0
    ci_lo, ci_hi = wilson_ci_95(tot_w + 0.5 * tot_d, n)
    agg = {
        "wins": float(tot_w),
        "draws": float(tot_d),
        "losses": float(tot_l),
        "matches": float(n),
        "win_rate": wr,
        "draw_rate": tot_d / n * 100.0,
        "loss_rate": tot_l / n * 100.0,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "avg_turns": tot_turns / n,
        "avg_terr_adv": terr_weighted / n,
        "avg_ms": ms_weighted / n,
        "max_ms": max_ms,
        "timeouts": float(tot_to),
        "strikes": float(tot_strk),
    }
    return summaries, agg


def run_phase7_experiment() -> None:
    print("=== Step 1: Running Reproducible Self-Play League Training ===")
    train_cfg = TrainingConfig(
        seed=2026,
        epochs=4,
        matches_per_opponent_per_epoch=5,
        val_matches_per_opponent=4,
        learning_rate=0.02,
        gamma=0.96,
        l2_reg=1e-4,
        epsilon_start=0.25,
        epsilon_end=0.05,
        budget_ms=30.0,
    )
    report = run_training(train_cfg)
    print(f"  Total train matches  : {report.total_train_matches}")
    print(f"  Samples collected    : {report.total_samples_collected}")
    print(f"  Mean TD err/epoch    : {[round(x, 4) for x in report.mean_td_error_by_epoch]}")
    print(f"  Val win rate/epoch   : {list(report.val_win_rate_by_epoch)}")
    print(f"  Best val win rate    : {report.best_val_win_rate:.2f}%")
    print(f"  Checkpoint           : {report.best_checkpoint_path} (promoted={report.promoted_over_previous})")
    print(f"  Dataset              : {report.dataset_path}")
    print(f"  Training wall time   : {report.elapsed_seconds:.2f}s\n")

    ckpt = RLCheckpoint.load(report.best_checkpoint_path)
    rl_agent = LinearRLAgent.from_checkpoint(ckpt)
    print("Learned Top Weights:")
    for name, w in sorted(zip(FEATURE_NAMES, rl_agent.weights), key=lambda kv: abs(kv[1]), reverse=True)[:8]:
        print(f"  {name:<22}: {w:+.4f}")

    print("\n=== Step 2: Held-Out Evaluation (Champion vs Challenger vs Experimental RL) ===")
    runner = SelfPlayRunner()
    opponents = ("random", "greedy", "aggressive", "defensive", "bomb_focused", "territorial")
    matches_per_opp = 12
    eval_seed = 800_000
    eval_budget = 45.0

    t0 = time.perf_counter()
    champ_rows, champ_agg = _evaluate_agent(
        runner, "champion_negamax", opponents,
        matches_per_opp=matches_per_opp, base_seed=eval_seed, budget_ms=eval_budget,
    )
    chall_rows, chall_agg = _evaluate_agent(
        runner, "challenger_phase6", opponents,
        matches_per_opp=matches_per_opp, base_seed=eval_seed, budget_ms=eval_budget,
    )
    exp_rows, exp_agg = _evaluate_agent(
        runner, "experimental_rl", opponents,
        matches_per_opp=matches_per_opp, base_seed=eval_seed, budget_ms=eval_budget,
        rl_agent=rl_agent,
    )

    print(f"\nPer-Opponent Breakdown ({matches_per_opp} matches/opp = 72 matches/agent, held-out seeds):\n")
    print(f"{'Opponent':<14} | {'Champion (Negamax)':<22} | {'Challenger (Ph6)':<22} | {'Experimental (RL)':<22}")
    print("-" * 88)
    for r_c, r_l, r_e in zip(champ_rows, chall_rows, exp_rows):
        print(
            f"{r_c.agent_b:<14} | "
            f"{r_c.wins_a:2d}-{r_c.draws:2d}-{r_c.losses_a:2d} ({r_c.win_rate_a:5.1f}%)   | "
            f"{r_l.wins_a:2d}-{r_l.draws:2d}-{r_l.losses_a:2d} ({r_l.win_rate_a:5.1f}%)   | "
            f"{r_e.wins_a:2d}-{r_e.draws:2d}-{r_e.losses_a:2d} ({r_e.win_rate_a:5.1f}%)"
        )
    print("-" * 88)

    for label, agg in (
        ("Champion (Ph5)", champ_agg),
        ("Challenger (Ph6)", chall_agg),
        ("Experimental RL", exp_agg),
    ):
        print(
            f"{label:<16}: {int(agg['wins']):2d}W-{int(agg['draws']):2d}D-{int(agg['losses']):2d}L | "
            f"WR={agg['win_rate']:5.1f}% (95% CI [{agg['ci_lo']:4.1f}%, {agg['ci_hi']:4.1f}%]) | "
            f"Draw={agg['draw_rate']:4.1f}% | AvgT={agg['avg_turns']:4.1f} | "
            f"TerrAdv={agg['avg_terr_adv']:+5.2f} | AvgMs={agg['avg_ms']:5.2f} | MaxMs={agg['max_ms']:5.2f} | "
            f"TO={int(agg['timeouts'])} | Strk={int(agg['strikes'])}"
        )

    # Head-to-head pairwise check
    print("\nHead-to-Head Pairwise (12 matches each, alternating seats):")
    h2h_cfg = SelfPlayConfig(num_matches=12, base_seed=910_000, alternate_seats=True, budget_ms=eval_budget)
    s_exp_champ, _ = runner.run_series("experimental_rl", "champion_negamax", h2h_cfg, rl_agent_a=rl_agent)
    s_exp_chall, _ = runner.run_series("experimental_rl", "challenger_phase6", h2h_cfg, rl_agent_a=rl_agent)
    s_chall_champ, _ = runner.run_series("challenger_phase6", "champion_negamax", h2h_cfg)
    for s in (s_exp_champ, s_exp_chall, s_chall_champ):
        print(f"  {s.agent_a:<18} vs {s.agent_b:<18} : {s.wins_a}W-{s.draws}D-{s.losses_a}L ({s.win_rate_a:.1f}%)")
    print(f"\nEvaluation elapsed: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    run_phase7_experiment()
