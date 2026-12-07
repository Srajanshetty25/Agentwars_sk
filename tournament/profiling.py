"""Decision latency and component-breakdown profiling for difficult AgentWars situations."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from engine.bitboard import coord_to_index
from engine.evaluation import evaluate_tracker_state
from engine.negamax import NegamaxSearch
from engine.opponent_model import OpponentModel
from engine.search import AdaptiveChallengerEngine, HybridSearchEngine
from simulator.match_state import MatchStateTracker
from simulator.sim import AgentObservation, SimPlacedBombView, StartObservation


@dataclass(frozen=True, slots=True)
class LatencyProfile:
    """Aggregate decision latency distribution statistics (in milliseconds)."""

    sample_count: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    timeout_count: int
    timeout_rate_pct: float


@dataclass(frozen=True, slots=True)
class DifficultScenarioResult:
    """Component timing breakdown on one difficult tactical situation."""

    scenario: str
    agent_name: str
    mode: str
    chosen_action: str
    total_ms: float
    tracker_ms: float
    opponent_model_ms: float
    evaluation_ms: float
    search_ms: float
    timed_out: bool


def summarize_latencies(
    latencies_ms: list[float],
    *,
    timeout_threshold_ms: float = 3000.0,
) -> LatencyProfile:
    """Compute mean, median, p95, p99, max, and timeout rate over latency samples."""
    n = len(latencies_ms)
    if n == 0:
        return LatencyProfile(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0)
    s = sorted(latencies_ms)
    mid = n // 2
    median = (s[mid - 1] + s[mid]) / 2.0 if n % 2 == 0 else s[mid]
    p95 = s[min(n - 1, int(0.95 * n))]
    p99 = s[min(n - 1, int(0.99 * n))]
    timeouts = sum(1 for x in s if x >= timeout_threshold_ms)
    return LatencyProfile(
        sample_count=n,
        mean_ms=sum(s) / n,
        median_ms=median,
        p95_ms=p95,
        p99_ms=p99,
        max_ms=s[-1],
        timeout_count=timeouts,
        timeout_rate_pct=(timeouts / n) * 100.0,
    )


def difficult_scenarios() -> list[tuple[str, StartObservation, AgentObservation]]:
    """Return 6 difficult tactical scenarios required for stress profiling."""
    return [
        (
            "active_bomb",
            StartObservation("A", 9, (4, 4), (4, 7), ((2, 2), (6, 6))),
            AgentObservation(
                10, "A", (4, 4), None, ((4, 3), (3, 4), (5, 4)), False, False,
                SimPlacedBombView((4, 4), pt=8, cd=2), 0,
            ),
        ),
        (
            "restricted_movement",
            StartObservation("A", 9, (0, 1), (8, 8), ((1, 0), (1, 1), (1, 2))),
            AgentObservation(
                12, "A", (0, 1), None, ((0, 0), (0, 2)), False, False, None, 0,
            ),
        ),
        (
            "close_opponent",
            StartObservation("A", 9, (4, 3), (4, 5), ((1, 1), (7, 7))),
            AgentObservation(
                4, "A", (4, 3), (4, 5), ((5, 3),), True, False, None, 0,
            ),
        ),
        (
            "hidden_opponent",
            StartObservation("A", 9, (2, 2), (6, 6), ((1, 5), (7, 3))),
            AgentObservation(
                7, "A", (2, 2), None, ((2, 1), (3, 2)), False, True, None, 0,
            ),
        ),
        (
            "small_endgame",
            StartObservation("A", 9, (1, 1), (7, 7), ((0, 3), (8, 5))),
            AgentObservation(
                24,
                "A",
                (1, 1),
                None,
                ((0, 0), (0, 1), (0, 2), (1, 0), (2, 0), (2, 1), (2, 2), (2, 3), (1, 3)),
                False,
                False,
                None,
                0,
            ),
        ),
        (
            "multiple_bomb_traps",
            StartObservation("A", 9, (1, 2), (0, 0), ((2, 0), (2, 1))),
            AgentObservation(
                9,
                "A",
                (1, 2),
                (0, 0),
                ((1, 0), (2, 2)),
                False,
                True,
                None,
                0,
            ),
        ),
    ]


def profile_agent_scenarios(
    agent_kind: str,
    *,
    budget_ms: float = 1550.0,
    timeout_threshold_ms: float = 3000.0,
    agent_config: Any = None,
) -> tuple[list[DifficultScenarioResult], LatencyProfile]:
    """Profile component breakdown (tracker, opponent model, eval, search) across 6 difficult situations."""
    results: list[DifficultScenarioResult] = []
    latencies: list[float] = []

    for name, start, obs in difficult_scenarios():
        tracker = MatchStateTracker(start)
        opp_model = OpponentModel()
        challenger = (
            HybridSearchEngine(
                turn_timeout_ms=timeout_threshold_ms,
                critical_budget_ms=budget_ms,
                ordinary_budget_ms=min(900.0, budget_ms),
                config=agent_config,
            )
            if agent_config is not None
            else AdaptiveChallengerEngine(
                turn_timeout_ms=timeout_threshold_ms,
                critical_budget_ms=budget_ms,
                ordinary_budget_ms=min(900.0, budget_ms),
            )
        )
        negamax = NegamaxSearch()
        world_builder = HybridSearchEngine()

        t_start = time.perf_counter()

        # 1. Tracker update
        t1 = time.perf_counter()
        tracker.update(obs)
        tracker_ms = (time.perf_counter() - t1) * 1000.0

        # 2. Opponent modeling
        t2 = time.perf_counter()
        opp_model.observe(tracker, obs)
        world = world_builder._build_primary_world(tracker, obs)
        opp_model.predict_opponent_actions(world)
        opp_ms = (time.perf_counter() - t2) * 1000.0

        # 3. Evaluation
        t3 = time.perf_counter()
        evaluate_tracker_state(tracker, has_bomb_my=bool(obs.has_bomb), pickup_active=bool(obs.pickup))
        eval_ms = (time.perf_counter() - t3) * 1000.0

        # 4. Search
        t4 = time.perf_counter()
        if agent_kind == "champion_negamax":
            res = negamax.search(world, max_depth=4, budget_ms=budget_ms)
            mode = f"NEGAMAX_d{res.depth_reached}"
            act = res.action
        else:
            dec = challenger.choose_action(tracker, obs, budget_ms=budget_ms)
            mode = dec.mode
            act = dec.action
        search_ms = (time.perf_counter() - t4) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        latencies.append(total_ms)
        act_str = f"MOVE:{act.dir}" if act.kind == "MOVE" else f"BOMB:{act.cd}"
        results.append(
            DifficultScenarioResult(
                scenario=name,
                agent_name=agent_kind,
                mode=mode,
                chosen_action=act_str,
                total_ms=total_ms,
                tracker_ms=tracker_ms,
                opponent_model_ms=opp_ms,
                evaluation_ms=eval_ms,
                search_ms=search_ms,
                timed_out=(total_ms >= timeout_threshold_ms),
            )
        )

    return results, summarize_latencies(latencies, timeout_threshold_ms=timeout_threshold_ms)
