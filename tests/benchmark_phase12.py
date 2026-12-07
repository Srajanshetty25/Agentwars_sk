"""Phase 12 Multi-Split Experiment, Clutch Telemetry & Champion Comparison Benchmark."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from engine.config import AgentConfig, StrategicPhase12Config
from engine.strategic_bombs import analyze_terrain_clearing
from engine.strategic_selector import ExperimentalPhase12Policy
from engine.bitboard import coord_to_index, coords_to_bitboard
from optimization.optimizer import CORE_LEAGUE_OPPONENTS, paired_eval_metrics_comparison
from optimization.parameter_space import load_agent_config
from simulator.sim import GameSimulator, SimConfig
from tournament.profiling import summarize_latencies
from tournament.statistics import (
    bootstrap_confidence_interval,
    compute_decisive_win_rate,
    compute_overall_win_rate,
    paired_comparison_stats,
    wilson_confidence_interval,
)

# Strictly disjoint Phase 12 seeds
PHASE12_TRAIN_SEEDS: tuple[int, ...] = (1010001, 1010002, 1010003)
PHASE12_VAL_SEEDS: tuple[int, ...] = (1020001, 1020002, 1020003, 1020004)
PHASE12_TEST_SEEDS: tuple[int, ...] = (1030001, 1030002, 1030003, 1030004, 1030005, 1030006)

ALL_NINE_OPPONENTS: tuple[str, ...] = (
    "random",
    "greedy",
    "territorial",
    "aggressive",
    "defensive",
    "bomb_focused",
    "challenger_phase6",
    "challenger_phase9",
    "champion_negamax",
)


def _make_opponent(name: str, *, seed: int, budget_ms: float) -> Any:
    from training.self_play import LeaguePolicy

    if name == "challenger_phase9":
        p9 = Path("optimization/checkpoints/best_challenger_config.json")
        cfg = load_agent_config(p9)
        return LeaguePolicy("configured", seed=seed, budget_ms=budget_ms, agent_config=cfg)
    return LeaguePolicy(name, seed=seed, budget_ms=budget_ms)


def _eval_phase12_vs_opponents(
    *,
    cfg: StrategicPhase12Config | None,
    use_frozen_champion: bool = False,
    opponents: tuple[str, ...] = ALL_NINE_OPPONENTS,
    seeds: tuple[int, ...],
    budget_ms: float = 45.0,
) -> dict[str, Any]:
    from training.self_play import LeaguePolicy

    wins = draws = losses = invalid_actions = 0
    win_flags: list[float] = []
    times_ms: list[float] = []
    per_opp_wdl: dict[str, list[int]] = {o: [0, 0, 0] for o in opponents}
    match_outcomes: dict[tuple[str, int, str], float] = {}

    total_turns = 0
    clutch_triggers = 0
    clutch_overrides = 0
    opening_overrides = 0
    bomb_actions = 0
    phase_totals = {"OPENING": 0, "MIDGAME": 0, "ENDGAME": 0}
    matches_with_clutch = 0
    matches_clutch_won = 0
    matches_clutch_drawn = 0
    matches_clutch_lost = 0
    clutch_survival_count = 0
    successful_examples: list[dict[str, Any]] = []
    failed_examples: list[dict[str, Any]] = []

    for opp_name in opponents:
        for seed in seeds:
            for seat_is_a in (True, False):
                my_seat = "A" if seat_is_a else "B"
                seat_tag = "A" if seat_is_a else "B"
                opp = _make_opponent(opp_name, seed=seed + (2 if seat_is_a else 1), budget_ms=budget_ms)

                if use_frozen_champion:
                    me = LeaguePolicy("champion_negamax", seed=seed + (1 if seat_is_a else 2), budget_ms=budget_ms)
                else:
                    assert cfg is not None
                    me = ExperimentalPhase12Policy(config=cfg, budget_ms=budget_ms)

                sim_cfg = SimConfig(seed=seed)
                if seat_is_a:
                    res = GameSimulator.run_match(me, opp, sim_cfg, on_start_a=me.on_start, on_start_b=opp.on_start)
                    strikes = res.final_state.strikes_a
                else:
                    res = GameSimulator.run_match(opp, me, sim_cfg, on_start_a=opp.on_start, on_start_b=me.on_start)
                    strikes = res.final_state.strikes_b

                invalid_actions += strikes
                times_ms.extend(me.times_ms)
                total_turns += res.turns

                if res.winner is None:
                    draws += 1
                    wf = 0.0
                    per_opp_wdl[opp_name][1] += 1
                elif res.winner == my_seat:
                    wins += 1
                    wf = 1.0
                    per_opp_wdl[opp_name][0] += 1
                else:
                    losses += 1
                    wf = 0.0
                    per_opp_wdl[opp_name][2] += 1
                win_flags.append(wf)
                match_outcomes[(opp_name, seed, seat_tag)] = wf

                if not use_frozen_champion:
                    sel = me.selector
                    clutch_triggers += sel.clutch_trigger_turns
                    clutch_overrides += sel.clutch_override_turns
                    opening_overrides += sel.opening_override_turns
                    bomb_actions += sel.strategic_bomb_turns
                    for k, v in sel.phase_counts.items():
                        phase_totals[k] = phase_totals.get(k, 0) + v

                    if sel.clutch_override_turns > 0:
                        matches_with_clutch += 1
                        if res.winner is None:
                            matches_clutch_drawn += 1
                        elif res.winner == my_seat:
                            matches_clutch_won += 1
                        else:
                            matches_clutch_lost += 1

                        # Check survival >= 3 turns (or match win) after first clutch intervention
                        first_cr = sel.clutch_records[0]
                        survived = (res.winner == my_seat) or (res.turns - int(first_cr["turn"]) >= 3)
                        if survived:
                            clutch_survival_count += 1

                        ex = {
                            "opponent": opp_name,
                            "seed": seed,
                            "seat": my_seat,
                            "winner": res.winner,
                            "reason": res.reason,
                            "turns": res.turns,
                            **first_cr,
                        }
                        if res.winner == my_seat and len(successful_examples) < 5:
                            successful_examples.append(ex)
                        elif res.winner != my_seat and res.winner is not None and len(failed_examples) < 5:
                            failed_examples.append(ex)

    n = wins + draws + losses
    prof = summarize_latencies(times_ms, timeout_threshold_ms=2900.0)
    per_opp_wr = {o: round(compute_overall_win_rate(wdl[0], sum(wdl)), 2) for o, wdl in per_opp_wdl.items()}
    return {
        "matches": n,
        "wdl": [wins, draws, losses],
        "overall_wr": round(compute_overall_win_rate(wins, n), 2),
        "decisive_wr": round(compute_decisive_win_rate(wins, losses), 2),
        "draw_rate": round((draws / max(1, n)) * 100.0, 2),
        "wilson_ci_95": [round(x, 2) for x in wilson_confidence_interval(wins, n)],
        "bootstrap_ci_95": [round(x, 2) for x in bootstrap_confidence_interval([w * 100.0 for w in win_flags], seed=42)],
        "invalid_actions": invalid_actions,
        "timeouts": prof.timeout_count,
        "latency_ms": {
            "mean": round(prof.mean_ms, 3),
            "median": round(prof.median_ms, 3),
            "p95": round(prof.p95_ms, 3),
            "max": round(prof.max_ms, 3),
        },
        "per_opponent_wdl": per_opp_wdl,
        "per_opponent_wr": per_opp_wr,
        "telemetry": {
            "total_turns": total_turns,
            "clutch_trigger_turns": clutch_triggers,
            "clutch_override_turns": clutch_overrides,
            "clutch_override_pct": round((clutch_overrides / max(1, total_turns)) * 100.0, 2),
            "matches_with_clutch": matches_with_clutch,
            "matches_clutch_won": matches_clutch_won,
            "matches_clutch_drawn": matches_clutch_drawn,
            "matches_clutch_lost": matches_clutch_lost,
            "clutch_match_win_rate": round((matches_clutch_won / max(1, matches_with_clutch)) * 100.0, 2),
            "post_clutch_survival_rate": round((clutch_survival_count / max(1, matches_with_clutch)) * 100.0, 2),
            "opening_override_turns": opening_overrides,
            "strategic_bomb_turns": bomb_actions,
            "phase_counts": phase_totals,
            "successful_clutch_examples": successful_examples,
            "failed_clutch_examples": failed_examples,
        },
        "_match_outcomes": match_outcomes,
    }


def run_phase12_benchmark() -> None:
    t0 = time.perf_counter()

    # 1. Calibrate threshold variants on TRAIN seeds (greedy, territorial, bomb_focused, aggressive)
    cal_opps = ("greedy", "territorial", "aggressive", "bomb_focused")
    thresholds = (12.0, 22.0, 35.0)
    train_results: dict[float, dict[str, Any]] = {}
    for th in thresholds:
        cfg = StrategicPhase12Config(clutch_intervention_threshold=th, opening_override_threshold=16.0)
        train_results[th] = _eval_phase12_vs_opponents(
            cfg=cfg, opponents=cal_opps, seeds=PHASE12_TRAIN_SEEDS, budget_ms=40.0
        )

    # 2. Validate on separate VAL seeds & pick best generalizing threshold
    val_results: dict[float, dict[str, Any]] = {}
    for th in thresholds:
        cfg = StrategicPhase12Config(clutch_intervention_threshold=th, opening_override_threshold=16.0)
        val_results[th] = _eval_phase12_vs_opponents(
            cfg=cfg, opponents=cal_opps, seeds=PHASE12_VAL_SEEDS, budget_ms=40.0
        )

    best_th = max(
        thresholds,
        key=lambda th: (val_results[th]["overall_wr"], -val_results[th]["latency_ms"]["mean"]),
    )
    best_cfg = StrategicPhase12Config(
        clutch_intervention_threshold=best_th,
        opening_override_threshold=16.0,
        allow_obstacle_clearing=False,
    )

    # 3. Single Untouched Held-Out Test Evaluation against ALL 9 opponents (incl. direct Champion H2H)
    exp_test = _eval_phase12_vs_opponents(
        cfg=best_cfg,
        use_frozen_champion=False,
        opponents=ALL_NINE_OPPONENTS,
        seeds=PHASE12_TEST_SEEDS,
        budget_ms=45.0,
    )
    champ_test_opps = tuple(o for o in ALL_NINE_OPPONENTS if o != "champion_negamax")
    champ_test = _eval_phase12_vs_opponents(
        cfg=None,
        use_frozen_champion=True,
        opponents=champ_test_opps,
        seeds=PHASE12_TEST_SEEDS,
        budget_ms=45.0,
    )

    # Paired statistical test on shared 8 baseline/challenger opponents (6 seeds * 2 seats * 8 opps = 96 games)
    shared_keys = sorted(
        k
        for k in (set(exp_test["_match_outcomes"].keys()) & set(champ_test["_match_outcomes"].keys()))
    )
    scores_exp = [exp_test["_match_outcomes"][k] for k in shared_keys]
    scores_champ = [champ_test["_match_outcomes"][k] for k in shared_keys]
    paired = paired_comparison_stats("experimental_phase12", "champion_negamax", scores_exp, scores_champ)

    # Terrain clearing verification snapshot (PDF p.5 vs enabled flag)
    obstacles = tuple((r, 3) for r in range(9))
    obs_bb = coords_to_bitboard(obstacles)
    tc_off = analyze_terrain_clearing(
        my_idx=coord_to_index(4, 2), opp_idx=coord_to_index(4, 7),
        countdown=2, obstacles_bb=obs_bb, trails_bb=0, allow_obstacle_clearing=False,
    )
    tc_on = analyze_terrain_clearing(
        my_idx=coord_to_index(4, 2), opp_idx=coord_to_index(4, 7),
        countdown=2, obstacles_bb=obs_bb, trails_bb=0, allow_obstacle_clearing=True,
    )
    trails_bb = coords_to_bitboard(tuple((r, 3) for r in range(9)))
    tc_trail = analyze_terrain_clearing(
        my_idx=coord_to_index(4, 2), opp_idx=coord_to_index(4, 7),
        countdown=2, obstacles_bb=0, trails_bb=trails_bb, allow_obstacle_clearing=False,
    )

    # Promotion gate check
    wr_gain = exp_test["overall_wr"] - champ_test["overall_wr"]
    any_style_reg = any(
        exp_test["per_opponent_wr"][o] < champ_test["per_opponent_wr"][o] - 12.0
        for o in champ_test_opps
    )
    approved = bool(
        wr_gain >= 2.0
        and paired.statistically_significant
        and paired.mean_diff_pct > 0.0
        and not any_style_reg
        and exp_test["timeouts"] == 0
        and exp_test["invalid_actions"] == 0
    )

    # Strip private outcome dicts before JSON dump
    for r in (*train_results.values(), *val_results.values(), exp_test, champ_test):
        r.pop("_match_outcomes", None)

    out_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "selected_threshold": best_th,
        "selected_config": asdict(best_cfg),
        "seed_splits": {
            "train": list(PHASE12_TRAIN_SEEDS),
            "validation": list(PHASE12_VAL_SEEDS),
            "held_out_test": list(PHASE12_TEST_SEEDS),
        },
        "train_calibration": {str(k): v for k, v in train_results.items()},
        "validation": {str(k): v for k, v in val_results.items()},
        "held_out_experimental_phase12": exp_test,
        "held_out_champion_negamax": champ_test,
        "paired_vs_champion": asdict(paired),
        "h2h_vs_champion_wdl": exp_test["per_opponent_wdl"]["champion_negamax"],
        "terrain_clearing_verification": {
            "obstacle_rule_disabled_by_default": {
                "viable": tc_off.is_viable,
                "obstacles_cleared": tc_off.obstacles_cleared_count,
                "newly_accessible": tc_off.newly_accessible_cells,
            },
            "obstacle_rule_when_enabled": {
                "viable": tc_on.is_viable,
                "obstacles_cleared": tc_on.obstacles_cleared_count,
                "newly_accessible": tc_on.newly_accessible_cells,
                "territory_delta": tc_on.territory_delta,
                "can_escape": tc_on.escape.can_escape,
            },
            "trail_clearing_always_enabled": {
                "viable": tc_trail.is_viable,
                "trails_cleared": tc_trail.trails_cleared_count,
                "newly_accessible": tc_trail.newly_accessible_cells,
                "territory_delta": tc_trail.territory_delta,
                "can_escape": tc_trail.escape.can_escape,
            },
        },
        "promotion_approved": approved,
    }

    out_path = Path("optimization/results/phase12_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    print(f"Phase 12 Complete in {out_payload['elapsed_seconds']}s | Best clutch threshold={best_th}")
    print(f"Promotion Approved: {approved}")
    print(
        f"Held-Out Experimental Phase 12 ({exp_test['matches']}m): WDL={exp_test['wdl']} "
        f"WR={exp_test['overall_wr']}% Dec={exp_test['decisive_wr']}% CI={exp_test['wilson_ci_95']} "
        f"Latency(mean={exp_test['latency_ms']['mean']}ms, p95={exp_test['latency_ms']['p95']}ms, max={exp_test['latency_ms']['max']}ms) "
        f"Invalid={exp_test['invalid_actions']} TO={exp_test['timeouts']}"
    )
    print(
        f"Held-Out Frozen Champion       ({champ_test['matches']}m): WDL={champ_test['wdl']} "
        f"WR={champ_test['overall_wr']}% Dec={champ_test['decisive_wr']}% CI={champ_test['wilson_ci_95']} "
        f"Latency(mean={champ_test['latency_ms']['mean']}ms, p95={champ_test['latency_ms']['p95']}ms, max={champ_test['latency_ms']['max']}ms) "
        f"Invalid={champ_test['invalid_actions']} TO={champ_test['timeouts']}"
    )
    print(f"Paired diff ({paired.paired_count}g): {paired.mean_diff_pct:+.2f}% CI={paired.bootstrap_ci_95} sig={paired.statistically_significant}")
    print(f"Direct H2H vs Champion: {exp_test['per_opponent_wdl']['champion_negamax']}")
    print("Per-Opponent Held-Out WR (Exp Phase 12 vs Frozen Champion):")
    for o in ALL_NINE_OPPONENTS:
        c_str = f"{champ_test['per_opponent_wdl'][o]} ({champ_test['per_opponent_wr'][o]:5.1f}%)" if o in champ_test["per_opponent_wdl"] else "-"
        print(f"  {o:18s}: Exp={exp_test['per_opponent_wdl'][o]} ({exp_test['per_opponent_wr'][o]:5.1f}%) | Champ={c_str}")
    print("Clutch Telemetry:", json.dumps(exp_test["telemetry"], indent=2))


if __name__ == "__main__":
    run_phase12_benchmark()
