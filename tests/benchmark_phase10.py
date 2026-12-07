"""Phase 10 Local SDK Verification, Profiling & Frozen Champion Parity Benchmark."""

from __future__ import annotations

import json
import os
import time
import tracemalloc
from pathlib import Path
from typing import Any

import play
from engine.config import AgentConfig
from optimization.optimizer import CORE_LEAGUE_OPPONENTS, default_opponent_specs, evaluate_spec_against_opponents
from simulator.sim import GameSimulator, SimConfig, bomb_action, move_action
from tests.test_sdk_integration import _load_real_client_types_and_board
from tournament.profiling import summarize_latencies
from tournament.runner import CompetitorSpec
from tournament.statistics import compute_decisive_win_rate, compute_overall_win_rate


def _run_sdk_harness_matches(
    seeds: tuple[int, ...] = (980001, 980002, 980003, 980004),
    opponents: tuple[str, ...] = CORE_LEAGUE_OPPONENTS,
    *,
    budget_ms: float = 45.0,
) -> dict[str, Any]:
    ctypes, cboard = _load_real_client_types_and_board()
    from training.self_play import LeaguePolicy

    tstate: dict[str, Any] = {
        "agent_name": play.CHAMPION_CONFIG.name,
        "agent_version": play.CHAMPION_CONFIG.version,
        "champion_verified": play.CHAMPION_VERIFIED,
        "matches": 0,
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "total_turns": 0,
        "total_turn_ms": 0.0,
        "max_turn_ms": 0.0,
        "fallback_count": 0,
        "bomb_placements": 0,
        "history": [],
    }

    turn_wall_ms: list[float] = []
    turn_cpu_ms: list[float] = []
    per_opp: dict[str, list[int]] = {o: [0, 0, 0] for o in opponents}
    invalid_actions = 0

    for opp_name in opponents:
        for seed in seeds:
            for seat_is_a in (True, False):
                my_seat = "A" if seat_is_a else "B"
                sdk_board_box: dict[str, Any] = {}
                mstate_box: dict[str, Any] = {}

                def on_start_sdk(start_obs: Any) -> None:
                    sdk_start = ctypes.StartInfo(
                        match_id=f"p10-{opp_name}-{seed}-{my_seat}",
                        resume_token="local",
                        you=start_obs.you,
                        size=start_obs.size,
                        pos=start_obs.pos,
                        opp_start=start_obs.opp_start,
                        obstacles=list(start_obs.obstacles),
                        turn_timeout_ms=3000,
                        max_strikes=3,
                    )
                    sdk_board_box["b"] = cboard.BoardState.from_start(
                        size=start_obs.size,
                        you=start_obs.you,
                        pos=start_obs.pos,
                        opp_start=start_obs.opp_start,
                        obstacles=start_obs.obstacles,
                    )
                    mstate_box["m"] = play.setup_match(sdk_start, tstate)

                def policy_sdk(my_obs: Any):
                    placed_sdk = (
                        ctypes.PlacedBomb(pos=my_obs.placed.pos, pt=my_obs.placed.pt, cd=my_obs.placed.cd)
                        if my_obs.placed is not None
                        else None
                    )
                    sdk_board_box["b"].update_from_turn(
                        t=my_obs.t,
                        pos=my_obs.pos,
                        opp=my_obs.opp,
                        trails=list(my_obs.trails),
                        pickup=my_obs.pickup,
                        has_bomb=my_obs.has_bomb,
                        placed=placed_sdk,
                        strikes=my_obs.strikes,
                    )
                    sdk_turn = ctypes.TurnState(
                        t=my_obs.t,
                        pos=my_obs.pos,
                        opp=my_obs.opp,
                        trails=list(my_obs.trails),
                        pickup=my_obs.pickup,
                        has_bomb=my_obs.has_bomb,
                        placed=placed_sdk,
                        strikes=my_obs.strikes,
                        deadline_ms=0,
                        board=sdk_board_box["b"],
                    )
                    w0 = time.perf_counter_ns()
                    c0 = time.process_time_ns()
                    sdk_act = mstate_box["m"]["session"].choose_turn_action(
                        sdk_turn, budget_override_ms=budget_ms
                    )
                    turn_wall_ms.append((time.perf_counter_ns() - w0) / 1_000_000.0)
                    turn_cpu_ms.append((time.process_time_ns() - c0) / 1_000_000.0)
                    _ = sdk_act.to_wire(my_obs.t)
                    return (
                        move_action(sdk_act.dir)  # type: ignore[arg-type]
                        if sdk_act.kind == "MOVE"
                        else bomb_action(int(sdk_act.cd))
                    )

                opp = LeaguePolicy(opp_name, seed=seed + (2 if seat_is_a else 1), budget_ms=budget_ms)
                sim_cfg = SimConfig(seed=seed)
                if seat_is_a:
                    res = GameSimulator.run_match(
                        policy_sdk, opp, sim_cfg, on_start_a=on_start_sdk, on_start_b=opp.on_start
                    )
                    my_strikes = res.final_state.strikes_a
                else:
                    res = GameSimulator.run_match(
                        opp, policy_sdk, sim_cfg, on_start_a=opp.on_start, on_start_b=on_start_sdk
                    )
                    my_strikes = res.final_state.strikes_b

                invalid_actions += my_strikes
                play.on_match_end(
                    ctypes.EndInfo(winner=res.winner, reason=res.reason, t=res.turns, you=my_seat),
                    mstate_box["m"],
                    tstate,
                )
                if res.winner is None:
                    per_opp[opp_name][1] += 1
                elif res.winner == my_seat:
                    per_opp[opp_name][0] += 1
                else:
                    per_opp[opp_name][2] += 1

    # Measure traced peak memory on sample matches with default production turn budget
    peak_mem_kb = 0.0
    tracemalloc.start()
    try:
        for seed in (seeds[0],):
            sdk_board_box_mem: dict[str, Any] = {}
            mstate_box_mem: dict[str, Any] = {}
            tstate_mem = dict(tstate)
            tstate_mem["history"] = []

            def on_s_mem(start_obs: Any) -> None:
                tracemalloc.reset_peak()
                sdk_start = ctypes.StartInfo(
                    match_id="mem-check",
                    resume_token="local",
                    you=start_obs.you,
                    size=start_obs.size,
                    pos=start_obs.pos,
                    opp_start=start_obs.opp_start,
                    obstacles=list(start_obs.obstacles),
                    turn_timeout_ms=3000,
                    max_strikes=3,
                )
                sdk_board_box_mem["b"] = cboard.BoardState.from_start(
                    size=start_obs.size,
                    you=start_obs.you,
                    pos=start_obs.pos,
                    opp_start=start_obs.opp_start,
                    obstacles=start_obs.obstacles,
                )
                mstate_box_mem["m"] = play.setup_match(sdk_start, tstate_mem)

            def pol_mem(my_obs: Any):
                placed_sdk = (
                    ctypes.PlacedBomb(pos=my_obs.placed.pos, pt=my_obs.placed.pt, cd=my_obs.placed.cd)
                    if my_obs.placed is not None
                    else None
                )
                sdk_board_box_mem["b"].update_from_turn(
                    t=my_obs.t,
                    pos=my_obs.pos,
                    opp=my_obs.opp,
                    trails=list(my_obs.trails),
                    pickup=my_obs.pickup,
                    has_bomb=my_obs.has_bomb,
                    placed=placed_sdk,
                    strikes=my_obs.strikes,
                )
                sdk_turn = ctypes.TurnState(
                    t=my_obs.t,
                    pos=my_obs.pos,
                    opp=my_obs.opp,
                    trails=list(my_obs.trails),
                    pickup=my_obs.pickup,
                    has_bomb=my_obs.has_bomb,
                    placed=placed_sdk,
                    strikes=my_obs.strikes,
                    deadline_ms=0,
                    board=sdk_board_box_mem["b"],
                )
                sdk_act = play.on_turn(sdk_turn, mstate_box_mem["m"], tstate_mem)
                _, peak = tracemalloc.get_traced_memory()
                nonlocal peak_mem_kb
                peak_mem_kb = max(peak_mem_kb, peak / 1024.0)
                return (
                    move_action(sdk_act.dir)  # type: ignore[arg-type]
                    if sdk_act.kind == "MOVE"
                    else bomb_action(int(sdk_act.cd))
                )

            opp_mem = LeaguePolicy("greedy", seed=seed + 2)
            res_mem = GameSimulator.run_match(
                pol_mem, opp_mem, SimConfig(seed=seed), on_start_a=on_s_mem, on_start_b=opp_mem.on_start
            )
            play.on_match_end(
                ctypes.EndInfo(winner=res_mem.winner, reason=res_mem.reason, t=res_mem.turns, you="A"),
                mstate_box_mem["m"],
                tstate_mem,
            )
    finally:
        tracemalloc.stop()

    wall_prof = summarize_latencies(turn_wall_ms, timeout_threshold_ms=2900.0)
    cpu_prof = summarize_latencies(turn_cpu_ms, timeout_threshold_ms=2900.0)

    w = int(tstate["wins"])
    d = int(tstate["draws"])
    l = int(tstate["losses"])
    m = int(tstate["matches"])
    return {
        "matches": m,
        "wdl": [w, d, l],
        "overall_wr": round(compute_overall_win_rate(w, m), 2),
        "decisive_wr": round(compute_decisive_win_rate(w, l), 2),
        "invalid_actions": invalid_actions,
        "fallbacks": int(tstate["fallback_count"]),
        "bombs_placed": int(tstate["bomb_placements"]),
        "peak_mem_kb": round(peak_mem_kb, 1),
        "wall_ms": {
            "mean": round(wall_prof.mean_ms, 3),
            "median": round(wall_prof.median_ms, 3),
            "p95": round(wall_prof.p95_ms, 3),
            "p99": round(wall_prof.p99_ms, 3),
            "max": round(wall_prof.max_ms, 3),
            "timeouts": wall_prof.timeout_count,
        },
        "cpu_ms": {
            "mean": round(cpu_prof.mean_ms, 3),
            "median": round(cpu_prof.median_ms, 3),
            "p95": round(cpu_prof.p95_ms, 3),
            "p99": round(cpu_prof.p99_ms, 3),
            "max": round(cpu_prof.max_ms, 3),
        },
        "per_opponent_wdl": per_opp,
    }


def run_phase10_benchmark() -> None:
    seeds = (980001, 980002, 980003, 980004)
    budget_ms = 45.0

    sdk_res = _run_sdk_harness_matches(seeds=seeds, budget_ms=budget_ms)

    # Compare against original frozen Champion in offline simulator runner
    champ_spec = CompetitorSpec("champion_negamax", "champion_negamax", "phase5-v1", budget_ms=budget_ms)
    opps = default_opponent_specs(CORE_LEAGUE_OPPONENTS, budget_ms=budget_ms)
    ref_res = evaluate_spec_against_opponents(champ_spec, opps, seeds=seeds, budget_ms=budget_ms)

    report = {
        "champion_verified": play.CHAMPION_VERIFIED,
        "champion_config": AgentConfig.champion_phase5().to_dict(),
        "live_credentials_present": bool(os.getenv("TEAM_TOKEN") and os.getenv("SERVER_URL")),
        "integrated_sdk_local": sdk_res,
        "reference_frozen_champion": {
            "matches": ref_res.matches,
            "wdl": [ref_res.wins, ref_res.draws, ref_res.losses],
            "overall_wr": round(ref_res.overall_wr, 2),
            "decisive_wr": round(ref_res.decisive_wr, 2),
            "avg_ms": round(ref_res.avg_ms, 3),
            "max_ms": round(ref_res.max_ms, 3),
            "timeouts": ref_res.timeouts,
            "invalid_actions": ref_res.invalid_actions,
            "per_opponent_wdl": {k: list(v) for k, v in ref_res.per_opponent_wdl.items()},
        },
    }
    out = Path("optimization/results/phase10_verification.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Champion Config Verified: {play.CHAMPION_VERIFIED}")
    print(f"Integrated SDK Harness ({sdk_res['matches']} matches): WDL={sdk_res['wdl']} WR={sdk_res['overall_wr']}% Dec={sdk_res['decisive_wr']}% Invalid={sdk_res['invalid_actions']} Mem={sdk_res['peak_mem_kb']}KB")
    print(f"  Wall ms: {sdk_res['wall_ms']}")
    print(f"  CPU  ms: {sdk_res['cpu_ms']}")
    print(f"Reference Frozen Champion ({ref_res.matches} matches): WDL={[ref_res.wins, ref_res.draws, ref_res.losses]} WR={ref_res.overall_wr:.2f}% Dec={ref_res.decisive_wr:.2f}% AvgMs={ref_res.avg_ms:.2f} MaxMs={ref_res.max_ms:.2f}")
    print("Per-opponent WDL (SDK Integrated vs Reference):")
    for opp in CORE_LEAGUE_OPPONENTS:
        print(f"  {opp:14s}: SDK={sdk_res['per_opponent_wdl'][opp]} | Ref={list(ref_res.per_opponent_wdl[opp])}")


if __name__ == "__main__":
    run_phase10_benchmark()
