"""AgentWars production entry point using Frozen Phase 5 Champion (Negamax).

Implements the official AgentWars Python SDK lifecycle:
- ``setup_match(start, tournament_state)``
- ``on_turn(state, match_state, tournament_state)``
- ``on_match_end(end, match_state, tournament_state)``

Configure runtime via environment variables read by ``client.AgentConfig.from_env()``:
- ``TEAM_TOKEN`` (required by live SDK runner)
- ``MODE`` (``practice`` or ``tournament``)
- ``SERVER_URL`` (default ``ws://localhost:8080/ws/agent``)
- ``TEAM_NAME`` (default ``MyPythonAgent``)
- ``VIEWER_PORT`` (default ``3000``)

Do NOT modify anything inside ``client/``.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

from engine.sdk_adapter import (
    ChampionSDKSession,
    FallbackAction,
    load_verified_champion_config,
)

try:
    from client import (
        Action,
        EndInfo,
        StartInfo,
        TurnState,
        move,
        place_bomb,
        run_agent,
    )

    SDK_WEBSOCKETS_AVAILABLE = True
except ModuleNotFoundError as _sdk_exc:
    if _sdk_exc.name != "websockets":
        raise
    SDK_WEBSOCKETS_AVAILABLE = False
    Action = FallbackAction  # type: ignore[misc, assignment]
    StartInfo = Any  # type: ignore[misc, assignment]
    TurnState = Any  # type: ignore[misc, assignment]
    EndInfo = Any  # type: ignore[misc, assignment]

    def move(direction: str) -> FallbackAction:  # type: ignore[misc]
        return FallbackAction(kind="MOVE", dir=direction)

    def place_bomb(countdown: int) -> FallbackAction:  # type: ignore[misc]
        return FallbackAction(kind="BOMB", cd=int(countdown))

    def run_agent(*args: Any, **kwargs: Any) -> None:  # type: ignore[misc]
        raise ModuleNotFoundError(
            "The 'websockets>=12.0' package is required to connect to a live AgentWars server. "
            "Install dependencies via: pip install -r requirements.txt"
        )


_LOGGER = logging.getLogger("agentwars.play")
if not _LOGGER.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    _LOGGER.addHandler(_handler)
    _LOGGER.setLevel(logging.WARNING)
_LOGGER.propagate = False

# Load and verify Frozen Phase 5 Champion once at module startup
CHAMPION_CONFIG, CHAMPION_VERIFIED = load_verified_champion_config()

# Persistent state shared across all matches in a session.
tournament_state: dict[str, Any] = {
    "agent_name": CHAMPION_CONFIG.name,
    "agent_version": CHAMPION_CONFIG.version,
    "champion_verified": CHAMPION_VERIFIED,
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


def setup_match(
    start: StartInfo,
    tournament_state: dict[str, Any],
) -> dict[str, Any]:
    """Called once when a match starts. Initialize verified Champion session."""
    cfg, verified = load_verified_champion_config()
    tournament_state["agent_name"] = cfg.name
    tournament_state["agent_version"] = cfg.version
    tournament_state["champion_verified"] = bool(verified)

    try:
        session = ChampionSDKSession(
            start,
            champion_config=cfg,
            move_fn=move,
            bomb_fn=place_bomb,
        )
        return {
            "match_id": session.safe_start.match_id,
            "you": session.safe_start.you,
            "session": session,
        }
    except Exception as exc:
        _LOGGER.error("setup_match failed (%r); using emergency blank match state.", exc)
        return {
            "match_id": str(getattr(start, "match_id", "")),
            "you": str(getattr(start, "you", "A")),
            "session": None,
        }


def on_turn(
    state: TurnState,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> Action:
    """Called each turn. Return legal ``move(direction)`` or ``place_bomb(countdown)``."""
    try:
        session = match_state.get("session") if isinstance(match_state, dict) else None
        if session is not None:
            action = session.choose_turn_action(state)
            if isinstance(action, Action):
                return action
    except Exception as exc:
        _LOGGER.error("on_turn error (%r); executing emergency legal fallback.", exc)

    # Emergency fallback: filter board legal moves excluding active placed bomb tile
    placed_raw = getattr(state, "placed", None)
    placed_pos = tuple(placed_raw.pos) if placed_raw is not None and hasattr(placed_raw, "pos") else None
    board = getattr(state, "board", None)
    if board is not None and hasattr(board, "legal_moves"):
        try:
            for d in board.legal_moves():
                if hasattr(board, "simulate_move") and board.simulate_move(d) == placed_pos:
                    continue
                return move(d)  # type: ignore[arg-type]
        except Exception:
            pass
    return move("N")


def on_match_end(
    end: EndInfo,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> None:
    """Called when a match finishes. Safely update ``tournament_state`` across matches."""
    tournament_state["matches"] = int(tournament_state.get("matches", 0)) + 1

    is_draw = bool(getattr(end, "is_draw", getattr(end, "winner", None) is None))
    is_win = bool(getattr(end, "is_win", False))
    if not is_draw and not is_win:
        winner = getattr(end, "winner", None)
        you = getattr(end, "you", None) or (match_state.get("you") if isinstance(match_state, dict) else None)
        is_win = bool(winner is not None and you is not None and winner == you)

    if is_draw:
        tournament_state["draws"] = int(tournament_state.get("draws", 0)) + 1
    elif is_win:
        tournament_state["wins"] = int(tournament_state.get("wins", 0)) + 1
    else:
        tournament_state["losses"] = int(tournament_state.get("losses", 0)) + 1

    session = match_state.get("session") if isinstance(match_state, dict) else None
    if session is not None:
        turn_times = getattr(session, "turn_times_ms", [])
        tournament_state["total_turns"] = int(tournament_state.get("total_turns", 0)) + len(turn_times)
        tournament_state["total_turn_ms"] = float(tournament_state.get("total_turn_ms", 0.0)) + sum(turn_times)
        if turn_times:
            tournament_state["max_turn_ms"] = max(
                float(tournament_state.get("max_turn_ms", 0.0)),
                max(turn_times),
            )
        tournament_state["fallback_count"] = int(tournament_state.get("fallback_count", 0)) + int(
            getattr(session, "fallback_count", 0)
        )
        tournament_state["bomb_placements"] = int(tournament_state.get("bomb_placements", 0)) + int(
            getattr(session, "bomb_count", 0)
        )

    history = tournament_state.setdefault("history", [])
    if isinstance(history, list):
        history.append(
            {
                "match_id": match_state.get("match_id", "") if isinstance(match_state, dict) else "",
                "winner": getattr(end, "winner", None),
                "reason": str(getattr(end, "reason", "") or ""),
                "turns": int(getattr(end, "t", 0) or 0),
                "is_win": is_win,
                "is_draw": is_draw,
                "has_final_board": getattr(end, "final_board", None) is not None,
            }
        )
        if len(history) > 50:
            del history[:-50]

    # Release per-match session cleanly to keep long tournament memory bounded
    if isinstance(match_state, dict):
        match_state.pop("session", None)


if __name__ == "__main__":
    run_agent(setup_match, on_turn, on_match_end, tournament_state)
