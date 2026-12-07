"""Phase 11 Final Tournament Benchmark, Reliability Check, and Competition ZIP Packager."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import tracemalloc
import zipfile
from pathlib import Path
from typing import Any

import play
from engine.config import AgentConfig
from engine.sdk_adapter import DEFAULT_BACKUP_CHAMPION_PATH, compute_config_sha256, load_verified_champion_config
from optimization.parameter_space import load_agent_config
from simulator.sim import GameSimulator, SimConfig, bomb_action, move_action
from tests.test_sdk_integration import _load_real_client_types_and_board
from tournament.profiling import summarize_latencies
from tournament.runner import CompetitorSpec
from tournament.statistics import compute_decisive_win_rate, compute_overall_win_rate

FINAL_OPPONENTS: tuple[str, ...] = (
    "random",
    "greedy",
    "territorial",
    "aggressive",
    "defensive",
    "bomb_focused",
    "challenger_phase6",
    "challenger_phase9",
)

PACKAGE_INCLUDE_ROOT_FILES: tuple[str, ...] = (
    "play.py",
    "requirements.txt",
    "README.md",
    "checkpoints/champion_phase5_backup.json",
)
PACKAGE_INCLUDE_DIRS: tuple[str, ...] = (
    "client",
    "engine",
    "simulator",
)


def _opponent_policy(name: str, *, seed: int, budget_ms: float) -> Any:
    from training.self_play import LeaguePolicy

    if name == "challenger_phase9":
        p9_ckpt = Path("optimization/checkpoints/best_challenger_config.json")
        cfg = load_agent_config(p9_ckpt)
        return LeaguePolicy("configured", seed=seed, budget_ms=budget_ms, agent_config=cfg)
    return LeaguePolicy(name, seed=seed, budget_ms=budget_ms)


def run_final_8_opponent_benchmark(
    *,
    seeds: tuple[int, ...] = (990001, 990002, 990003, 990004),
    budget_ms: float = 45.0,
) -> dict[str, Any]:
    """Benchmark Integrated SDK Champion vs Reference Frozen Champion across 8 opponents."""
    ctypes, cboard = _load_real_client_types_and_board()
    from training.self_play import LeaguePolicy

    def _run_mode(use_integrated_sdk: bool) -> dict[str, Any]:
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
        wall_ms: list[float] = []
        cpu_ms: list[float] = []
        per_opp: dict[str, list[int]] = {o: [0, 0, 0] for o in FINAL_OPPONENTS}
        invalid_actions = 0

        for opp_name in FINAL_OPPONENTS:
            for seed in seeds:
                for seat_is_a in (True, False):
                    my_seat = "A" if seat_is_a else "B"
                    opp = _opponent_policy(opp_name, seed=seed + (2 if seat_is_a else 1), budget_ms=budget_ms)
                    sim_cfg = SimConfig(seed=seed)

                    if use_integrated_sdk:
                        sdk_board_box: dict[str, Any] = {}
                        mstate_box: dict[str, Any] = {}

                        def on_start_sdk(start_obs: Any) -> None:
                            sdk_start = ctypes.StartInfo(
                                match_id=f"p11-{opp_name}-{seed}-{my_seat}",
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
                            wall_ms.append((time.perf_counter_ns() - w0) / 1_000_000.0)
                            cpu_ms.append((time.process_time_ns() - c0) / 1_000_000.0)
                            return (
                                move_action(sdk_act.dir)  # type: ignore[arg-type]
                                if sdk_act.kind == "MOVE"
                                else bomb_action(int(sdk_act.cd))
                            )

                        if seat_is_a:
                            res = GameSimulator.run_match(
                                policy_sdk, opp, sim_cfg, on_start_a=on_start_sdk, on_start_b=opp.on_start
                            )
                            strikes = res.final_state.strikes_a
                        else:
                            res = GameSimulator.run_match(
                                opp, policy_sdk, sim_cfg, on_start_a=opp.on_start, on_start_b=on_start_sdk
                            )
                            strikes = res.final_state.strikes_b

                        play.on_match_end(
                            ctypes.EndInfo(winner=res.winner, reason=res.reason, t=res.turns, you=my_seat),
                            mstate_box["m"],
                            tstate,
                        )
                    else:
                        champ = LeaguePolicy(
                            "champion_negamax",
                            seed=seed + (1 if seat_is_a else 2),
                            budget_ms=budget_ms,
                        )
                        if seat_is_a:
                            res = GameSimulator.run_match(
                                champ, opp, sim_cfg, on_start_a=champ.on_start, on_start_b=opp.on_start
                            )
                            strikes = res.final_state.strikes_a
                        else:
                            res = GameSimulator.run_match(
                                opp, champ, sim_cfg, on_start_a=opp.on_start, on_start_b=champ.on_start
                            )
                            strikes = res.final_state.strikes_b
                        wall_ms.extend(champ.times_ms)
                        cpu_ms.extend(champ.times_ms)
                        tstate["matches"] += 1
                        if res.winner is None:
                            tstate["draws"] += 1
                        elif res.winner == my_seat:
                            tstate["wins"] += 1
                        else:
                            tstate["losses"] += 1

                    invalid_actions += strikes
                    if res.winner is None:
                        per_opp[opp_name][1] += 1
                    elif res.winner == my_seat:
                        per_opp[opp_name][0] += 1
                    else:
                        per_opp[opp_name][2] += 1

        prof_w = summarize_latencies(wall_ms, timeout_threshold_ms=2900.0)
        prof_c = summarize_latencies(cpu_ms, timeout_threshold_ms=2900.0)
        w, d, l = int(tstate["wins"]), int(tstate["draws"]), int(tstate["losses"])
        m = int(tstate["matches"])
        per_opp_wr = {
            name: round(compute_overall_win_rate(wdl[0], sum(wdl)), 2) for name, wdl in per_opp.items()
        }
        return {
            "matches": m,
            "wdl": [w, d, l],
            "overall_wr": round(compute_overall_win_rate(w, m), 2),
            "decisive_wr": round(compute_decisive_win_rate(w, l), 2),
            "draw_rate": round((d / max(1, m)) * 100.0, 2),
            "invalid_actions": invalid_actions,
            "timeouts": prof_w.timeout_count,
            "wall_ms": {
                "mean": round(prof_w.mean_ms, 3),
                "median": round(prof_w.median_ms, 3),
                "p95": round(prof_w.p95_ms, 3),
                "max": round(prof_w.max_ms, 3),
            },
            "cpu_ms": {
                "mean": round(prof_c.mean_ms, 3),
                "median": round(prof_c.median_ms, 3),
                "p95": round(prof_c.p95_ms, 3),
                "max": round(prof_c.max_ms, 3),
            },
            "per_opponent_wdl": per_opp,
            "per_opponent_wr": per_opp_wr,
        }

    return {
        "integrated_sdk": _run_mode(True),
        "reference_frozen_champion": _run_mode(False),
    }


def check_memory_stability(num_matches: int = 8) -> dict[str, Any]:
    """Verify no memory leak or unbounded state growth across consecutive matches."""
    ctypes, cboard = _load_real_client_types_and_board()
    from training.self_play import LeaguePolicy

    tstate = dict(play.tournament_state)
    tstate["history"] = []
    retained_kb: list[float] = []
    peak_kb = 0.0

    tracemalloc.start()
    try:
        for i in range(num_matches):
            seed = 995000 + i
            sdk_board_box: dict[str, Any] = {}
            mstate_box: dict[str, Any] = {}

            def on_s(so: Any) -> None:
                sdk_start = ctypes.StartInfo(
                    match_id=f"mem-{i}",
                    resume_token="r",
                    you=so.you,
                    size=so.size,
                    pos=so.pos,
                    opp_start=so.opp_start,
                    obstacles=list(so.obstacles),
                    turn_timeout_ms=3000,
                    max_strikes=3,
                )
                sdk_board_box["b"] = cboard.BoardState.from_start(
                    size=so.size, you=so.you, pos=so.pos, opp_start=so.opp_start, obstacles=so.obstacles
                )
                mstate_box["m"] = play.setup_match(sdk_start, tstate)

            def pol(obs_a: Any):
                pl = (
                    ctypes.PlacedBomb(pos=obs_a.placed.pos, pt=obs_a.placed.pt, cd=obs_a.placed.cd)
                    if obs_a.placed is not None
                    else None
                )
                sdk_board_box["b"].update_from_turn(
                    t=obs_a.t,
                    pos=obs_a.pos,
                    opp=obs_a.opp,
                    trails=list(obs_a.trails),
                    pickup=obs_a.pickup,
                    has_bomb=obs_a.has_bomb,
                    placed=pl,
                    strikes=obs_a.strikes,
                )
                ts = ctypes.TurnState(
                    obs_a.t,
                    obs_a.pos,
                    obs_a.opp,
                    list(obs_a.trails),
                    obs_a.pickup,
                    obs_a.has_bomb,
                    pl,
                    obs_a.strikes,
                    0,
                    sdk_board_box["b"],
                )
                act = mstate_box["m"]["session"].choose_turn_action(ts, budget_override_ms=45.0)
                return move_action(act.dir) if act.kind == "MOVE" else bomb_action(int(act.cd))

            opp = LeaguePolicy("greedy", seed=seed + 2)
            res = GameSimulator.run_match(pol, opp, SimConfig(seed=seed), on_start_a=on_s, on_start_b=opp.on_start)
            play.on_match_end(ctypes.EndInfo(res.winner, res.reason, res.turns, "A"), mstate_box["m"], tstate)

            cur, pk = tracemalloc.get_traced_memory()
            retained_kb.append(round(cur / 1024.0, 2))
            peak_kb = max(peak_kb, pk / 1024.0)
    finally:
        tracemalloc.stop()

    growth_kb = round(retained_kb[-1] - retained_kb[1], 2) if len(retained_kb) >= 2 else 0.0
    return {
        "matches": num_matches,
        "retained_kb_per_match": retained_kb,
        "peak_kb": round(peak_kb, 2),
        "growth_after_warmup_kb": growth_kb,
    }


def build_competition_zip(zip_path: str | Path = "dist/agentwars_champion_phase5.zip") -> dict[str, Any]:
    """Create minimal clean competition ZIP and verify extraction + py_compile + smoke parity."""
    root = Path(__file__).resolve().parent.parent
    out_zip = Path(zip_path)
    if not out_zip.is_absolute():
        out_zip = root / out_zip
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    included_files: list[str] = []
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in PACKAGE_INCLUDE_ROOT_FILES:
            fp = root / rel
            if not fp.exists():
                raise FileNotFoundError(f"Required package file missing: {fp}")
            zf.write(fp, arcname=rel)
            included_files.append(rel)

        for dname in PACKAGE_INCLUDE_DIRS:
            dpath = root / dname
            for p in sorted(dpath.rglob("*")):
                if p.is_dir():
                    continue
                if "__pycache__" in p.parts or p.suffix == ".pyc":
                    continue
                rel_p = p.relative_to(root).as_posix()
                zf.write(p, arcname=rel_p)
                included_files.append(rel_p)

    # Verify ZIP contents, extraction, compilation, and Champion load inside extracted tree
    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(out_zip, "r") as zf:
            zf.extractall(tmpdir)
        ext_root = Path(tmpdir)
        py_files = [
            str(p)
            for p in sorted(ext_root.rglob("*.py"))
        ]
        subprocess.run([sys.executable, "-m", "py_compile", *py_files], check=True)

        # Verify extracted play + backup checkpoint parity in isolated subprocess
        verify_code = (
            "import json; from pathlib import Path; import play; "
            "from engine.config import AgentConfig; "
            "assert play.CHAMPION_VERIFIED is True; "
            "assert play.CHAMPION_CONFIG == AgentConfig.champion_phase5(); "
            "assert Path('checkpoints/champion_phase5_backup.json').exists(); "
            "assert not Path('optimization').exists() and not Path('training').exists(); "
            "print('PACKAGE_VERIFIED_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", verify_code],
            cwd=ext_root,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "PACKAGE_VERIFIED_OK" in proc.stdout

    zip_sha = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    return {
        "zip_path": str(out_zip),
        "size_bytes": out_zip.stat().st_size,
        "file_count": len(included_files),
        "included_files": included_files,
        "zip_sha256": zip_sha,
        "extraction_verified": True,
    }


def run_phase11_suite() -> None:
    cfg, ok = load_verified_champion_config(DEFAULT_BACKUP_CHAMPION_PATH)
    assert ok and cfg == AgentConfig.champion_phase5(), "Backup checkpoint verification failed!"
    backup_payload = json.loads(DEFAULT_BACKUP_CHAMPION_PATH.read_text(encoding="utf-8"))

    bench = run_final_8_opponent_benchmark()
    mem = check_memory_stability()
    pkg = build_competition_zip()

    report = {
        "champion_name": cfg.name,
        "champion_version": cfg.version,
        "backup_checkpoint": str(DEFAULT_BACKUP_CHAMPION_PATH),
        "backup_sha256_config": backup_payload.get("sha256_config"),
        "backup_file_sha256": hashlib.sha256(DEFAULT_BACKUP_CHAMPION_PATH.read_bytes()).hexdigest(),
        "config_sha256_computed": compute_config_sha256(cfg),
        "live_practice_credentials_available": bool(os.getenv("TEAM_TOKEN") and os.getenv("SERVER_URL")),
        "tournament_benchmark": bench,
        "memory_stability": mem,
        "competition_package": pkg,
    }
    out_json = Path("optimization/results/phase11_final_report.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    sdk_b = bench["integrated_sdk"]
    ref_b = bench["reference_frozen_champion"]
    print(f"Champion Verified: {cfg.name} ({cfg.version}) SHA256={report['backup_sha256_config']}")
    print(
        f"Integrated SDK ({sdk_b['matches']}m): WDL={sdk_b['wdl']} WR={sdk_b['overall_wr']}% "
        f"Dec={sdk_b['decisive_wr']}% Draw={sdk_b['draw_rate']}% "
        f"Wall(mean={sdk_b['wall_ms']['mean']} med={sdk_b['wall_ms']['median']} p95={sdk_b['wall_ms']['p95']} max={sdk_b['wall_ms']['max']}) "
        f"Invalid={sdk_b['invalid_actions']} TO={sdk_b['timeouts']}"
    )
    print(
        f"Reference Frozen ({ref_b['matches']}m): WDL={ref_b['wdl']} WR={ref_b['overall_wr']}% "
        f"Dec={ref_b['decisive_wr']}% Draw={ref_b['draw_rate']}% "
        f"Wall(mean={ref_b['wall_ms']['mean']} med={ref_b['wall_ms']['median']} p95={ref_b['wall_ms']['p95']} max={ref_b['wall_ms']['max']}) "
        f"Invalid={ref_b['invalid_actions']} TO={ref_b['timeouts']}"
    )
    print("Per-Opponent WR (SDK vs Reference):")
    for o in FINAL_OPPONENTS:
        print(
            f"  {o:18s}: SDK={sdk_b['per_opponent_wdl'][o]} ({sdk_b['per_opponent_wr'][o]:5.1f}%) | "
            f"Ref={ref_b['per_opponent_wdl'][o]} ({ref_b['per_opponent_wr'][o]:5.1f}%)"
        )
    print(f"Memory stability ({mem['matches']}m): retained_kb={mem['retained_kb_per_match']} peak={mem['peak_kb']}KB growth={mem['growth_after_warmup_kb']}KB")
    print(f"Competition ZIP: {pkg['zip_path']} ({pkg['size_bytes']} bytes, {pkg['file_count']} files, sha256={pkg['zip_sha256']})")


if __name__ == "__main__":
    run_phase11_suite()
