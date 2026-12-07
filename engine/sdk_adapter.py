"""Live SDK adapter integrating Frozen Phase 5 Champion Negamax with the AgentWars Python client.

Handles:
- Verified loading of Frozen Phase 5 Champion parameters.
- Safe conversion of SDK ``StartInfo`` / ``TurnState`` / ``EndInfo`` without ever accessing
  hidden state or ``raw`` payloads.
- Persistent ``MatchStateTracker`` updates across turns.
- Strict legality validation (filtering ``placed.pos`` missed by ``client.board.legal_moves``).
- Local ``time.perf_counter()`` budget management and safe fallback recovery.
- Stderr-only logging (never polluting stdout).
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from engine.bitboard import BOARD_SIZE, Coord, coord_to_index
from engine.config import AgentConfig
from engine.movegen import blocked_mask, legal_move_pairs
from engine.negamax import NegamaxSearch
from engine.search import HybridSearchEngine, fast_safe_fallback
from simulator.match_state import MatchStateTracker
from simulator.sim import SimAction, move_action

DEFAULT_FROZEN_CHAMPION_PATH = Path("optimization/checkpoints/champion_phase5_frozen.json")
DEFAULT_BACKUP_CHAMPION_PATH = Path("checkpoints/champion_phase5_backup.json")
DEFAULT_VALID_DIRS: tuple[str, ...] = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
_DIR_DELTAS: dict[str, tuple[int, int]] = {
    "N": (-1, 0),
    "NE": (-1, 1),
    "E": (0, 1),
    "SE": (1, 1),
    "S": (1, 0),
    "SW": (1, -1),
    "W": (0, -1),
    "NW": (-1, -1),
}


def _build_stderr_logger() -> logging.Logger:
    logger = logging.getLogger("agentwars.sdk")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.WARNING)
    logger.propagate = False
    return logger


_LOGGER = _build_stderr_logger()


@dataclass(frozen=True, slots=True)
class FallbackAction:
    """Lightweight Action-compatible container used only if ``websockets`` is absent locally."""

    kind: str
    dir: str | None = None
    cd: int | None = None

    def to_wire(self, turn: int) -> dict[str, Any]:
        if self.kind == "MOVE":
            if self.dir not in _DIR_DELTAS:
                raise ValueError(f"Invalid move direction: {self.dir!r}")
            return {"op": "act", "t": turn, "move": self.dir}
        if self.kind == "BOMB":
            if self.cd not in (2, 3, 4, 5):
                raise ValueError(f"Invalid bomb countdown: {self.cd!r}")
            return {"op": "act", "t": turn, "act": "BOMB", "cd": self.cd}
        raise ValueError(f"Unknown action kind: {self.kind!r}")


@dataclass(frozen=True, slots=True)
class _SafePlacedBomb:
    pos: Coord
    pt: int
    cd: int | None = None


@dataclass(frozen=True, slots=True)
class _SafeStartView:
    match_id: str
    you: str
    size: int
    pos: Coord
    opp_start: Coord
    obstacles: tuple[Coord, ...]
    turn_timeout_ms: int
    max_strikes: int


@dataclass(frozen=True, slots=True)
class _SafeObsView:
    t: int
    you: str
    pos: Coord
    opp: Coord | None
    trails: tuple[Coord, ...]
    pickup: bool
    has_bomb: bool
    placed: _SafePlacedBomb | None
    strikes: int


def compute_config_sha256(cfg: AgentConfig) -> str:
    """Compute canonical SHA-256 hex digest of an ``AgentConfig`` dictionary."""
    canonical = json.dumps(cfg.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def load_verified_champion_config(
    checkpoint_path: str | Path = DEFAULT_FROZEN_CHAMPION_PATH,
) -> tuple[AgentConfig, bool]:
    """Load Frozen Phase 5 Champion config and verify exact parameter parity + checksum.

    Returns ``(config, verified_against_checkpoint_file)``. Always refuses tampered or
    non-Champion checkpoints by falling back to canonical ``AgentConfig.champion_phase5()``.
    """
    expected = AgentConfig.champion_phase5()
    p = Path(checkpoint_path)
    if not p.exists() and Path(checkpoint_path) == DEFAULT_FROZEN_CHAMPION_PATH and DEFAULT_BACKUP_CHAMPION_PATH.exists():
        p = DEFAULT_BACKUP_CHAMPION_PATH
    if not p.exists():
        return expected, True

    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
        loaded = AgentConfig.from_dict(payload["config"])
        sha_rec = payload.get("sha256_config")
        if sha_rec is not None and str(sha_rec) != compute_config_sha256(loaded):
            _LOGGER.error(
                "SHA-256 mismatch in %s; enforcing canonical Phase 5 Champion.",
                p,
            )
            return expected, False
        if loaded != expected:
            _LOGGER.error(
                "Frozen Champion checkpoint mismatch at %s; enforcing canonical Phase 5 Champion.",
                p,
            )
            return expected, False
        return loaded, True
    except Exception as exc:
        _LOGGER.error("Failed reading %s (%r); enforcing canonical Phase 5 Champion.", p, exc)
        return expected, False


def _in_bounds(r: int, c: int, size: int = BOARD_SIZE) -> bool:
    return 0 <= r < size and 0 <= c < size


def _coerce_coord(val: Any, *, default: Coord | None = None, size: int = BOARD_SIZE) -> Coord | None:
    try:
        if val is None or len(val) < 2:
            return default
        r, c = int(val[0]), int(val[1])
        if not _in_bounds(r, c, size):
            return default
        return (r, c)
    except Exception:
        return default


def _coerce_coord_list(vals: Any, *, size: int = BOARD_SIZE) -> tuple[Coord, ...]:
    if not isinstance(vals, Iterable) or isinstance(vals, (str, bytes, dict)):
        return ()
    out: list[Coord] = []
    for item in vals:
        c = _coerce_coord(item, default=None, size=size)
        if c is not None:
            out.append(c)
    return tuple(out)


def parse_safe_start(start: Any) -> _SafeStartView:
    """Safely normalize an SDK ``StartInfo`` (never reading hidden/raw attributes)."""
    size = max(5, min(15, int(getattr(start, "size", BOARD_SIZE) or BOARD_SIZE)))
    you_raw = str(getattr(start, "you", "A") or "A").strip().upper()
    you = "B" if you_raw == "B" else "A"
    default_pos: Coord = (4, 3) if you == "A" else (4, 5)
    default_opp: Coord = (4, 5) if you == "A" else (4, 3)

    pos = _coerce_coord(getattr(start, "pos", None), default=default_pos, size=size) or default_pos
    opp_start = _coerce_coord(getattr(start, "opp_start", None), default=default_opp, size=size) or default_opp
    obstacles = _coerce_coord_list(getattr(start, "obstacles", ()), size=size)

    try:
        timeout_ms = max(100, int(getattr(start, "turn_timeout_ms", 3000) or 3000))
    except Exception:
        timeout_ms = 3000
    try:
        max_strikes = max(1, int(getattr(start, "max_strikes", 3) or 3))
    except Exception:
        max_strikes = 3

    return _SafeStartView(
        match_id=str(getattr(start, "match_id", "") or ""),
        you=you,
        size=size,
        pos=pos,
        opp_start=opp_start,
        obstacles=obstacles,
        turn_timeout_ms=timeout_ms,
        max_strikes=max_strikes,
    )


def parse_safe_turn(
    state: Any,
    *,
    you: str,
    prev_pos: Coord,
    prev_turn: int,
    size: int = BOARD_SIZE,
) -> _SafeObsView:
    """Safely normalize an SDK ``TurnState`` without exposing ``state.raw``."""
    try:
        t = int(getattr(state, "t", prev_turn + 1))
        if t < 0:
            t = max(1, prev_turn + 1)
    except Exception:
        t = max(1, prev_turn + 1)

    pos = _coerce_coord(getattr(state, "pos", None), default=prev_pos, size=size) or prev_pos
    opp = _coerce_coord(getattr(state, "opp", None), default=None, size=size)
    trails = _coerce_coord_list(getattr(state, "trails", ()), size=size)
    pickup = bool(getattr(state, "pickup", False))
    has_bomb = bool(getattr(state, "has_bomb", False))

    placed_raw = getattr(state, "placed", None)
    placed: _SafePlacedBomb | None = None
    if placed_raw is not None:
        p_pos = _coerce_coord(getattr(placed_raw, "pos", None), default=None, size=size)
        if p_pos is not None:
            try:
                p_pt = int(getattr(placed_raw, "pt", t))
            except Exception:
                p_pt = t
            cd_raw = getattr(placed_raw, "cd", None)
            try:
                p_cd = int(cd_raw) if cd_raw is not None else None
            except Exception:
                p_cd = None
            placed = _SafePlacedBomb(pos=p_pos, pt=p_pt, cd=p_cd)

    try:
        strikes = max(0, int(getattr(state, "strikes", 0) or 0))
    except Exception:
        strikes = 0

    return _SafeObsView(
        t=t,
        you=you,
        pos=pos,
        opp=opp,
        trails=trails,
        pickup=pickup,
        has_bomb=has_bomb,
        placed=placed,
        strikes=strikes,
    )


def _is_legal_sdk_sim_action(
    act: SimAction,
    legal_pairs: list[tuple[str, int]],
    has_bomb: bool,
    placed_idx: int,
) -> bool:
    if act.kind == "MOVE":
        return any(d == act.dir for d, _ in legal_pairs)
    if act.kind == "BOMB":
        return bool(has_bomb and placed_idx < 0 and act.cd in (2, 3, 4, 5) and len(legal_pairs) > 0)
    return False


class ChampionSDKSession:
    """Per-match runtime session running Frozen Phase 5 ``champion_negamax``."""

    def __init__(
        self,
        start: Any,
        *,
        champion_config: AgentConfig | None = None,
        move_fn: Callable[[str], Any] | None = None,
        bomb_fn: Callable[[int], Any] | None = None,
    ) -> None:
        if champion_config is None:
            cfg, verified = load_verified_champion_config()
        else:
            cfg, verified = champion_config, (champion_config == AgentConfig.champion_phase5())
        self.config = cfg
        self.champion_verified = verified
        self.safe_start = parse_safe_start(start)
        self.tracker = MatchStateTracker(self.safe_start, destroy_obstacles=False)
        self.negamax = NegamaxSearch(
            weights=cfg.eval_weights,
            worst_case_far=cfg.search.negamax_worst_weight_far,
        )
        self.world_builder = HybridSearchEngine(config=cfg)
        self.max_depth = int(cfg.search.negamax_screen_depth)

        self._move_fn = move_fn or (lambda d: FallbackAction(kind="MOVE", dir=d))
        self._bomb_fn = bomb_fn or (lambda cd: FallbackAction(kind="BOMB", cd=cd))

        # Per-match metrics
        self.turn_times_ms: list[float] = []
        self.fallback_count: int = 0
        self.bomb_count: int = 0
        self.move_count: int = 0
        self.errors_logged: int = 0

    def compute_turn_budget_ms(self) -> float:
        """Compute local wall-time cap well below ``turn_timeout_ms`` (avoids clock skew)."""
        timeout_ms = float(self.safe_start.turn_timeout_ms)
        reserve_ms = max(400.0, min(1100.0, timeout_ms * 0.35))
        return max(40.0, min(1200.0, timeout_ms - reserve_ms))

    def _to_sdk_action(self, sim_act: SimAction) -> Any:
        if sim_act.kind == "BOMB" and sim_act.cd in (2, 3, 4, 5):
            self.bomb_count += 1
            return self._bomb_fn(int(sim_act.cd))
        self.move_count += 1
        d = sim_act.dir if sim_act.dir in _DIR_DELTAS else "N"
        return self._move_fn(d)

    def choose_turn_action(self, state: Any, *, budget_override_ms: float | None = None) -> Any:
        """Execute one turn of Frozen Phase 5 Champion Negamax with strict safety guards."""
        t0 = time.perf_counter()
        obs = parse_safe_turn(
            state,
            you=self.safe_start.you,
            prev_pos=self.tracker.my_pos,
            prev_turn=self.tracker.turn,
            size=self.safe_start.size,
        )

        try:
            self.tracker.update(obs)
        except Exception as exc:
            self.errors_logged += 1
            _LOGGER.warning("Tracker update failed on turn %s: %r; using SDK fallback.", obs.t, exc)
            return self._emergency_board_fallback(state, obs, t0)

        opp_idx = (
            coord_to_index(*self.tracker.opp_confirmed_pos)
            if self.tracker.opp_confirmed_pos is not None
            else -1
        )
        blk = blocked_mask(
            self.tracker.obstacles_bb,
            self.tracker.observed_trails_bb,
            opp_idx=opp_idx,
            bomb_idx=self.tracker.placed_pos_idx,
        )
        legal_pairs = legal_move_pairs(self.tracker.my_idx, blk)

        if not legal_pairs:
            # No legal moves exist; verify against SDK board if possible, else safe "N"
            self.fallback_count += 1
            self.turn_times_ms.append((time.perf_counter() - t0) * 1000.0)
            return self._emergency_board_fallback(state, obs, t0)

        safe_fb = fast_safe_fallback(
            my_idx=self.tracker.my_idx,
            obstacles_bb=self.tracker.obstacles_bb,
            trails_bb=self.tracker.observed_trails_bb,
            opp_idx=opp_idx,
            placed_bomb_idx=self.tracker.placed_pos_idx,
        )

        # Single forced move when no bomb can be placed -> immediate return
        if len(legal_pairs) == 1 and not (obs.has_bomb and self.tracker.placed_pos_idx < 0):
            chosen_sim = move_action(legal_pairs[0][0])
            self.tracker.record_action(obs.t, chosen_sim)
            self.turn_times_ms.append((time.perf_counter() - t0) * 1000.0)
            return self._to_sdk_action(chosen_sim)

        eff_budget_ms = budget_override_ms if budget_override_ms is not None else self.compute_turn_budget_ms()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rem_budget_ms = eff_budget_ms - elapsed_ms

        chosen_sim: SimAction = safe_fb
        if rem_budget_ms <= 8.0:
            self.fallback_count += 1
        else:
            try:
                world = self.world_builder._build_primary_world(self.tracker, obs)
                res = self.negamax.search(
                    world,
                    max_depth=self.max_depth,
                    budget_ms=rem_budget_ms,
                )
                candidate = res.action
                if _is_legal_sdk_sim_action(
                    candidate, legal_pairs, obs.has_bomb, self.tracker.placed_pos_idx
                ):
                    chosen_sim = candidate
                else:
                    self.fallback_count += 1
                    _LOGGER.warning("Search produced illegal action %r on turn %s; fallback used.", candidate, obs.t)
            except Exception as exc:
                self.errors_logged += 1
                self.fallback_count += 1
                _LOGGER.warning("Negamax search error on turn %s: %r; fallback used.", obs.t, exc)

        # Cross-validate against SDK BoardState if attached (protecting placed.pos bug in client.board)
        chosen_sim = self._validate_against_sdk_board(chosen_sim, safe_fb, state, obs, legal_pairs)

        self.tracker.record_action(obs.t, chosen_sim)
        self.turn_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return self._to_sdk_action(chosen_sim)

    def _validate_against_sdk_board(
        self,
        chosen_sim: SimAction,
        safe_fb: SimAction,
        state: Any,
        obs: _SafeObsView,
        legal_pairs: list[tuple[str, int]],
    ) -> SimAction:
        board = getattr(state, "board", None)
        if board is None:
            return chosen_sim

        if chosen_sim.kind == "BOMB":
            if obs.has_bomb and obs.placed is None and chosen_sim.cd in (2, 3, 4, 5):
                return chosen_sim
            return safe_fb

        try:
            if hasattr(board, "simulate_move") and chosen_sim.dir is not None:
                dest = board.simulate_move(chosen_sim.dir)
                placed_pos = obs.placed.pos if obs.placed is not None else None
                if dest is not None and dest != placed_pos:
                    return chosen_sim
        except Exception:
            pass

        # Pick first legal move from legal_pairs that satisfies SDK board + placed exclusion
        placed_pos = obs.placed.pos if obs.placed is not None else None
        for d, idx in legal_pairs:
            rc = (idx // BOARD_SIZE, idx % BOARD_SIZE)
            if rc != placed_pos:
                return move_action(d)  # type: ignore[arg-type]
        return safe_fb

    def _emergency_board_fallback(self, state: Any, obs: _SafeObsView, t0: float) -> Any:
        placed_pos = obs.placed.pos if obs.placed is not None else None
        board = getattr(state, "board", None)
        if board is not None and hasattr(board, "legal_moves") and hasattr(board, "simulate_move"):
            try:
                for d in board.legal_moves():
                    if board.simulate_move(d) != placed_pos:
                        self.turn_times_ms.append((time.perf_counter() - t0) * 1000.0)
                        self.move_count += 1
                        return self._move_fn(d)
            except Exception:
                pass
        self.turn_times_ms.append((time.perf_counter() - t0) * 1000.0)
        self.move_count += 1
        return self._move_fn("N")
