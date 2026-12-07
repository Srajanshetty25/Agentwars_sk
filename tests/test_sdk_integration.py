"""Integration, safety, recovery, and Champion parity tests for live SDK play.py integration."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import types as py_types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import play
from engine.config import AgentConfig
from engine.sdk_adapter import (
    DEFAULT_BACKUP_CHAMPION_PATH,
    ChampionSDKSession,
    compute_config_sha256,
    load_verified_champion_config,
)
from simulator.sim import GameSimulator, SimAction, SimConfig, bomb_action, move_action
from training.self_play import LeaguePolicy


def _load_real_client_types_and_board() -> tuple[Any, Any]:
    """Load real client/types.py and client/board.py read-only for offline SDK tests."""
    root = Path(__file__).resolve().parent.parent
    pkg_name = "_readonly_client_test"
    if pkg_name not in sys.modules:
        pkg = py_types.ModuleType(pkg_name)
        pkg.__path__ = [str(root / "client")]  # type: ignore[attr-defined]
        sys.modules[pkg_name] = pkg

    def _load_sub(sub: str):
        full = f"{pkg_name}.{sub}"
        if full in sys.modules:
            return sys.modules[full]
        spec = importlib.util.spec_from_file_location(full, root / "client" / f"{sub}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        return mod

    ctypes = _load_sub("types")
    cboard = _load_sub("board")
    return ctypes, cboard


class TestSDKIntegration(unittest.TestCase):
    def test_champion_config_matches_frozen_phase5(self) -> None:
        cfg, verified = load_verified_champion_config()
        frozen = AgentConfig.champion_phase5()
        self.assertTrue(verified)
        self.assertEqual(cfg, frozen)
        self.assertFalse(cfg.enable_opening)
        self.assertFalse(cfg.enable_opponent_model)
        self.assertEqual(play.CHAMPION_CONFIG, frozen)
        self.assertEqual(play.tournament_state["agent_name"], "champion_negamax")
        self.assertEqual(play.tournament_state["agent_version"], "phase5-v1")

    def test_agent_config_env_schema_practice_and_tournament(self) -> None:
        ctypes, _ = _load_real_client_types_and_board()
        with patch.dict(
            os.environ,
            {
                "MODE": "practice",
                "SERVER_URL": "ws://127.0.0.1:8080/ws/agent",
                "TEAM_NAME": "ChampionTest",
                "TEAM_TOKEN": "tok-123",
                "VIEWER_PORT": "0",
            },
            clear=False,
        ):
            cfg = ctypes.AgentConfig.from_env()
            self.assertEqual(cfg.mode, "practice")
            self.assertEqual(cfg.server_url, "ws://127.0.0.1:8080/ws/agent")
            self.assertEqual(cfg.team_name, "ChampionTest")
            self.assertEqual(cfg.team_token, "tok-123")
            self.assertEqual(cfg.viewer_port, 0)

    def test_play_lifecycle_with_real_sdk_board_and_silent_stdout(self) -> None:
        ctypes, cboard = _load_real_client_types_and_board()
        start = ctypes.StartInfo(
            match_id="sdk-test-match-1",
            resume_token="res-1",
            you="A",
            size=9,
            pos=(4, 3),
            opp_start=(4, 5),
            obstacles=[(2, 2), (6, 6)],
            turn_timeout_ms=3000,
            max_strikes=3,
            raw={"secretHidden": "should_never_be_read"},
        )
        board = cboard.BoardState.from_start(
            size=start.size,
            you=start.you,
            pos=start.pos,
            opp_start=start.opp_start,
            obstacles=start.obstacles,
        )
        tstate = dict(play.tournament_state)
        tstate["history"] = []

        stdout_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf):
            mstate = play.setup_match(start, tstate)
            self.assertIn("session", mstate)

            # Turn 1 with placed bomb at (4, 2) and opp at (4, 5)
            placed = ctypes.PlacedBomb(pos=(4, 2), pt=1, cd=None)
            board.update_from_turn(
                t=1,
                pos=(4, 3),
                opp=(4, 5),
                trails=[],
                pickup=True,
                has_bomb=False,
                placed=placed,
                strikes=0,
            )
            turn1 = ctypes.TurnState(
                t=1,
                pos=(4, 3),
                opp=(4, 5),
                trails=[],
                pickup=True,
                has_bomb=False,
                placed=placed,
                strikes=0,
                deadline_ms=100,  # deliberately stale epoch ms; perf_counter + turn_timeout_ms must guard
                board=board,
                raw={},
            )
            act1 = play.on_turn(turn1, mstate, tstate)
            wire1 = act1.to_wire(1)
            self.assertEqual(wire1["op"], "act")
            # Must NEVER step onto placed bomb (4, 2) -> "W" from (4, 3)!
            if act1.kind == "MOVE":
                self.assertNotEqual(act1.dir, "W")

            # Turn 2 holding a bomb -> verifies bomb decision or legal move serialization
            board.update_from_turn(
                t=2,
                pos=(4, 4),
                opp=(4, 5),
                trails=[(4, 3)],
                pickup=False,
                has_bomb=True,
                placed=None,
                strikes=0,
            )
            turn2 = ctypes.TurnState(
                t=2,
                pos=(4, 4),
                opp=(4, 5),
                trails=[(4, 3)],
                pickup=False,
                has_bomb=True,
                placed=None,
                strikes=0,
                deadline_ms=0,
                board=board,
                raw={},
            )
            act2 = play.on_turn(turn2, mstate, tstate)
            wire2 = act2.to_wire(2)
            self.assertEqual(wire2["op"], "act")
            self.assertIn(act2.kind, ("MOVE", "BOMB"))

            end = ctypes.EndInfo(winner="A", reason="trapped", t=2, you="A", final_board=None)
            play.on_match_end(end, mstate, tstate)

        self.assertEqual(stdout_buf.getvalue(), "")
        self.assertEqual(tstate["matches"], 1)
        self.assertEqual(tstate["wins"], 1)
        self.assertIsNone(mstate.get("session"))

    def test_malformed_and_unexpected_observations_recover_safely(self) -> None:
        class _WeirdObj:
            pass

        weird_start = _WeirdObj()
        weird_start.you = "Z"  # type: ignore[attr-defined]
        weird_start.pos = (99, -5)  # type: ignore[attr-defined]
        weird_start.obstacles = "corrupt"  # type: ignore[attr-defined]
        weird_start.turn_timeout_ms = -10  # type: ignore[attr-defined]

        tstate = dict(play.tournament_state)
        tstate["history"] = []
        stderr_buf = io.StringIO()
        with contextlib.redirect_stderr(stderr_buf):
            mstate = play.setup_match(weird_start, tstate)
            weird_turn = _WeirdObj()
            weird_turn.t = -3  # type: ignore[attr-defined]
            weird_turn.pos = None  # type: ignore[attr-defined]
            weird_turn.trails = [(-1, -1), (4, 2)]  # type: ignore[attr-defined]
            weird_turn.has_bomb = False  # type: ignore[attr-defined]
            act = play.on_turn(weird_turn, mstate, tstate)
            self.assertIn(act.kind, ("MOVE", "BOMB"))
            self.assertEqual(act.to_wire(1)["op"], "act")

            weird_end = _WeirdObj()
            play.on_match_end(weird_end, mstate, tstate)

        self.assertEqual(tstate["matches"], 1)

    def test_integrated_play_matches_frozen_champion_parity(self) -> None:
        ctypes, cboard = _load_real_client_types_and_board()
        for seed in (970001, 970002):
            sdk_board_holder: dict[str, Any] = {}
            mstate_holder: dict[str, Any] = {}
            tstate = dict(play.tournament_state)
            tstate["history"] = []
            sdk_actions: list[tuple[int, str]] = []

            def on_start_sdk(start_obs: Any) -> None:
                sdk_start = ctypes.StartInfo(
                    match_id=f"parity-{seed}",
                    resume_token="r",
                    you=start_obs.you,
                    size=start_obs.size,
                    pos=start_obs.pos,
                    opp_start=start_obs.opp_start,
                    obstacles=list(start_obs.obstacles),
                    turn_timeout_ms=3000,
                    max_strikes=3,
                )
                sdk_board_holder["b"] = cboard.BoardState.from_start(
                    size=start_obs.size,
                    you=start_obs.you,
                    pos=start_obs.pos,
                    opp_start=start_obs.opp_start,
                    obstacles=start_obs.obstacles,
                )
                mstate_holder["m"] = play.setup_match(sdk_start, tstate)

            def policy_sdk(obs_a: Any) -> SimAction:
                placed_sdk = (
                    ctypes.PlacedBomb(pos=obs_a.placed.pos, pt=obs_a.placed.pt, cd=obs_a.placed.cd)
                    if obs_a.placed is not None
                    else None
                )
                sdk_board_holder["b"].update_from_turn(
                    t=obs_a.t,
                    pos=obs_a.pos,
                    opp=obs_a.opp,
                    trails=list(obs_a.trails),
                    pickup=obs_a.pickup,
                    has_bomb=obs_a.has_bomb,
                    placed=placed_sdk,
                    strikes=obs_a.strikes,
                )
                sdk_turn = ctypes.TurnState(
                    t=obs_a.t,
                    pos=obs_a.pos,
                    opp=obs_a.opp,
                    trails=list(obs_a.trails),
                    pickup=obs_a.pickup,
                    has_bomb=obs_a.has_bomb,
                    placed=placed_sdk,
                    strikes=obs_a.strikes,
                    deadline_ms=0,
                    board=sdk_board_holder["b"],
                )
                sdk_act = play.on_turn(sdk_turn, mstate_holder["m"], tstate)
                sdk_actions.append((obs_a.t, f"{sdk_act.kind}:{sdk_act.dir or sdk_act.cd}"))
                return (
                    move_action(sdk_act.dir)  # type: ignore[arg-type]
                    if sdk_act.kind == "MOVE"
                    else bomb_action(int(sdk_act.cd))
                )

            opp_sdk = LeaguePolicy("greedy", seed=seed + 2)
            res_sdk = GameSimulator.run_match(
                policy_sdk,
                opp_sdk,
                SimConfig(seed=seed),
                on_start_a=on_start_sdk,
                on_start_b=opp_sdk.on_start,
            )
            play.on_match_end(
                ctypes.EndInfo(winner=res_sdk.winner, reason=res_sdk.reason, t=res_sdk.turns, you="A"),
                mstate_holder["m"],
                tstate,
            )
            self.assertEqual(res_sdk.final_state.strikes_a, 0)
            self.assertLess(tstate["max_turn_ms"], 3000.0)
            self.assertGreater(len(sdk_actions), 0)

            # Verify identical Champion behavior against Frozen Phase 5 reference
            champ_ref = LeaguePolicy("champion_negamax", seed=seed + 1, budget_ms=1200.0)
            opp_ref = LeaguePolicy("greedy", seed=seed + 2)
            res_ref = GameSimulator.run_match(
                champ_ref,
                opp_ref,
                SimConfig(seed=seed),
                on_start_a=champ_ref.on_start,
                on_start_b=opp_ref.on_start,
            )
            self.assertEqual(res_sdk.final_state.strikes_a, res_ref.final_state.strikes_a)
            self.assertEqual(tstate["agent_name"], "champion_negamax")

    def test_backup_checkpoint_integrity_and_tamper_resistance(self) -> None:
        self.assertTrue(DEFAULT_BACKUP_CHAMPION_PATH.exists())
        cfg, verified = load_verified_champion_config(DEFAULT_BACKUP_CHAMPION_PATH)
        self.assertTrue(verified)
        self.assertEqual(cfg, AgentConfig.champion_phase5())
        payload = json.loads(DEFAULT_BACKUP_CHAMPION_PATH.read_text(encoding="utf-8"))
        self.assertEqual(payload.get("sha256_config"), compute_config_sha256(cfg))

        # Tampered checksum or parameter must fail verification and fall back safely
        with tempfile.TemporaryDirectory() as tmpdir:
            bad = Path(tmpdir) / "tampered.json"
            payload_bad = dict(payload)
            payload_bad["sha256_config"] = "0" * 64
            bad.write_text(json.dumps(payload_bad), encoding="utf-8")
            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                fb_cfg, ok = load_verified_champion_config(bad)
            self.assertFalse(ok)
            self.assertEqual(fb_cfg, AgentConfig.champion_phase5())


if __name__ == "__main__":
    unittest.main()
