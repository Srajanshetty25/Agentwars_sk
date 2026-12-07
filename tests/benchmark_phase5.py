"""Phase 5 Head-to-Head Benchmark: Random, Greedy, Negamax, MCTS, and Hybrid Search.

Runs Fog-of-War matches inside ``GameSimulator`` using ``MatchStateTracker``
(never exposing hidden simulator state to any agent), measuring:
- Win / Draw / Loss rates
- Average survival turns
- Average & worst-case decision time (ms)
- Timeout frequency (> 2000 ms) and invalid-action strike frequency
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

from engine.bitboard import BOARD_SIZE, coord_to_index
from engine.bomb_logic import score_bomb_placements
from engine.evaluation import evaluate_board_state
from engine.mcts import MCTSSearch, sample_determinized_worlds
from engine.movegen import blocked_mask, legal_move_pairs
from engine.negamax import NegamaxSearch, SearchState, step_simultaneous_bb
from engine.search import HybridSearchEngine
from simulator.match_state import MatchStateTracker
from simulator.sim import (
    AgentObservation,
    GameSimulator,
    SimAction,
    SimConfig,
    StartObservation,
    bomb_action,
    move_action,
)


@dataclass
class AgentStats:
    name: str
    wins: int = 0
    draws: int = 0
    losses: int = 0
    total_turns: int = 0
    decision_times_ms: list[float] = None  # type: ignore[assignment]
    timeouts: int = 0
    strikes: int = 0

    def __post_init__(self) -> None:
        if self.decision_times_ms is None:
            self.decision_times_ms = []


class _PolicyWrapper:
    def __init__(self, kind: str, seed: int, budget_ms: float) -> None:
        self.kind = kind
        self.rng = random.Random(seed)
        self.budget_ms = budget_ms
        self.tracker: MatchStateTracker | None = None
        self.negamax = NegamaxSearch()
        self.mcts = MCTSSearch(seed=seed)
        self.hybrid = HybridSearchEngine(seed=seed)
        self.times_ms: list[float] = []
        self.timeouts: int = 0

    def on_start(self, start: StartObservation) -> None:
        self.tracker = MatchStateTracker(start)

    def __call__(self, obs: AgentObservation) -> SimAction:
        assert self.tracker is not None
        t0 = time.perf_counter()
        self.tracker.update(obs)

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
        pairs = legal_move_pairs(self.tracker.my_idx, blk)
        if not pairs:
            act = move_action("N")
        elif self.kind == "random":
            act = move_action(self.rng.choice(pairs)[0])
        elif self.kind == "greedy":
            act = self._greedy_action(obs, pairs, opp_idx)
        elif self.kind == "negamax":
            world = self.hybrid._build_primary_world(self.tracker, obs)
            act = self.negamax.search(world, max_depth=3, budget_ms=self.budget_ms).action
        elif self.kind == "mcts":
            worlds = sample_determinized_worlds(self.tracker, obs, num_worlds=4, rng=self.rng)
            act = self.mcts.search_worlds(worlds, max_simulations=240, budget_ms=self.budget_ms).action
        elif self.kind == "hybrid":
            act = self.hybrid.choose_action(self.tracker, obs, budget_ms=self.budget_ms).action
        else:
            raise ValueError(f"Unknown bot kind: {self.kind}")

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.times_ms.append(dt_ms)
        if dt_ms > 2000.0:
            self.timeouts += 1
        self.tracker.record_action(obs.t, act)
        return act

    def _greedy_action(
        self,
        obs: AgentObservation,
        pairs: list[tuple[str, int]],
        opp_idx: int,
    ) -> SimAction:
        assert self.tracker is not None
        # Check strong safe bomb
        if obs.has_bomb and self.tracker.placed_pos_idx < 0:
            bevals = score_bomb_placements(
                my_idx=self.tracker.my_idx,
                has_bomb=True,
                obstacles_bb=self.tracker.obstacles_bb,
                trails_bb=self.tracker.observed_trails_bb,
                opp_idx=opp_idx,
                existing_bomb_idx=self.tracker.placed_pos_idx,
            )
            if bevals and bevals[0].is_safe and bevals[0].score > 30.0:
                return bomb_action(bevals[0].countdown)

        best_d = pairs[0][0]
        best_s = -1e18
        my_bit = 1 << self.tracker.my_idx
        for d, t_idx in pairs:
            ev = evaluate_board_state(
                my_idx=t_idx,
                opp_idx=opp_idx,
                obstacles_bb=self.tracker.obstacles_bb,
                trails_bb=self.tracker.observed_trails_bb | my_bit,
                has_bomb_my=obs.has_bomb,
                has_bomb_opp=self.tracker.opp_has_bomb_est,
                pickup_active=obs.pickup,
                placed_bomb_idx=self.tracker.placed_pos_idx,
                placed_turn=self.tracker.placed_turn,
                current_turn=obs.t + 1,
                known_countdown=self.tracker.placed_cd,
            )
            if ev.total > best_s:
                best_s = ev.total
                best_d = d
        return move_action(best_d)  # type: ignore[arg-type]


def run_critical_stress_benchmark() -> None:
    """Measure HybridSearchEngine on difficult positions at full competition budget (1550 ms)."""
    from simulator.sim import SimPlacedBombView

    scenarios = [
        (
            "Opening Contest (4 obs, pickup)",
            StartObservation("A", 9, (4, 3), (4, 5), ((1, 1), (1, 7), (7, 1), (7, 7))),
            AgentObservation(3, "A", (4, 3), (4, 5), (), True, False, None, 0),
        ),
        (
            "Midgame Bomb + Hidden Opp",
            StartObservation("A", 9, (3, 3), (4, 5), ((1, 2), (7, 6))),
            AgentObservation(
                10, "A", (3, 3), None, ((4, 3), (3, 2), (2, 3)), False, True,
                SimPlacedBombView(pos=(5, 5), pt=8, cd=None), 0,
            ),
        ),
        (
            "Close Duel With Active Bomb",
            StartObservation("A", 9, (4, 4), (4, 6), ((2, 2), (6, 6))),
            AgentObservation(
                12, "A", (4, 4), (4, 5), ((4, 3), (5, 4), (3, 5)), False, False,
                SimPlacedBombView(pos=(4, 4), pt=10, cd=2), 0,
            ),
        ),
    ]
    engine = HybridSearchEngine(turn_timeout_ms=3000.0, critical_budget_ms=1550.0, ordinary_budget_ms=900.0)
    print("\nDifficult-Position Full-Budget Stress Check (Turn Limit < 3000 ms):")
    worst = 0.0
    for label, start, obs in scenarios:
        tr = MatchStateTracker(start)
        t0 = time.perf_counter()
        tr.update(obs)
        dec = engine.choose_action(tr, obs)
        total_ms = (time.perf_counter() - t0) * 1000.0
        worst = max(worst, total_ms)
        print(f"  {label:<32} -> {dec.mode:<21} act={dec.action.kind}:{dec.action.dir or dec.action.cd} time={total_ms:7.2f} ms")
    print(f"  Worst-case difficult turn time   : {worst:.2f} ms (margin to 3000 ms: {3000.0 - worst:.2f} ms)")


def run_benchmark(matches_per_pair: int = 10, budget_ms: float = 45.0) -> None:
    agents = ("random", "greedy", "negamax", "mcts", "hybrid")
    stats: dict[str, AgentStats] = {k: AgentStats(k) for k in agents}

    pair_results: dict[tuple[str, str], tuple[int, int, int]] = {}
    t_all = time.perf_counter()

    for i, a_name in enumerate(agents):
        for j, b_name in enumerate(agents):
            if i >= j:
                continue
            w_a = d_ab = l_a = 0
            for m in range(matches_per_pair):
                # Alternate seats A/B across seeds for fairness
                seed = 1000 + m * 17 + i * 7 + j * 13
                cfg = SimConfig(seed=seed)
                if m % 2 == 0:
                    pa = _PolicyWrapper(a_name, seed + 1, budget_ms)
                    pb = _PolicyWrapper(b_name, seed + 2, budget_ms)
                    res = GameSimulator.run_match(pa, pb, cfg, on_start_a=pa.on_start, on_start_b=pb.on_start)
                    a_seat = "A"
                    st_a, st_b = res.final_state.strikes_a, res.final_state.strikes_b
                else:
                    pa = _PolicyWrapper(a_name, seed + 1, budget_ms)
                    pb = _PolicyWrapper(b_name, seed + 2, budget_ms)
                    res = GameSimulator.run_match(pb, pa, cfg, on_start_a=pb.on_start, on_start_b=pa.on_start)
                    a_seat = "B"
                    st_a, st_b = res.final_state.strikes_b, res.final_state.strikes_a

                stats[a_name].total_turns += res.turns
                stats[b_name].total_turns += res.turns
                stats[a_name].decision_times_ms.extend(pa.times_ms)
                stats[b_name].decision_times_ms.extend(pb.times_ms)
                stats[a_name].timeouts += pa.timeouts
                stats[b_name].timeouts += pb.timeouts
                stats[a_name].strikes += st_a
                stats[b_name].strikes += st_b

                if res.is_draw:
                    d_ab += 1
                    stats[a_name].draws += 1
                    stats[b_name].draws += 1
                elif res.winner == a_seat:
                    w_a += 1
                    stats[a_name].wins += 1
                    stats[b_name].losses += 1
                else:
                    l_a += 1
                    stats[a_name].losses += 1
                    stats[b_name].wins += 1

            pair_results[(a_name, b_name)] = (w_a, d_ab, l_a)

    elapsed_s = time.perf_counter() - t_all
    print(f"Phase 5 Round-Robin Benchmark ({matches_per_pair} matches/pair, budget={budget_ms:.0f}ms, total={elapsed_s:.2f}s)\n")
    print(f"{'Agent':<10} {'W':>4} {'D':>4} {'L':>4} {'WinRate':>8} {'AvgTurn':>8} {'AvgMs':>8} {'MaxMs':>8} {'TO':>4} {'Strk':>5}")
    print("-" * 74)
    for name in agents:
        s = stats[name]
        played = s.wins + s.draws + s.losses
        wr = (s.wins + 0.5 * s.draws) / max(1, played) * 100.0
        avg_t = s.total_turns / max(1, played)
        avg_ms = sum(s.decision_times_ms) / max(1, len(s.decision_times_ms))
        max_ms = max(s.decision_times_ms) if s.decision_times_ms else 0.0
        print(
            f"{name:<10} {s.wins:>4} {s.draws:>4} {s.losses:>4} "
            f"{wr:>7.1f}% {avg_t:>8.1f} {avg_ms:>8.2f} {max_ms:>8.2f} {s.timeouts:>4} {s.strikes:>5}"
        )

    print("\nPairwise Breakdown (W-D-L for row vs col):")
    for (a, b), (w, d, l) in pair_results.items():
        print(f"  {a:<8} vs {b:<8} : {w}-{d}-{l}")

    run_critical_stress_benchmark()


if __name__ == "__main__":
    run_benchmark()
