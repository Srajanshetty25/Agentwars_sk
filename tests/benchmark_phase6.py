"""Phase 6 Champion vs Challenger Benchmark across 6 opponent archetypes.

Champion   : Phase 5 Negamax (joint-action root + alpha-beta)
Challenger : Phase 6 AdaptiveChallengerEngine (Opening + OpponentModel + Negamax/MCTS/Endgame)

Both are evaluated under identical starting conditions and seeds against:
  1. Random
  2. Greedy
  3. Aggressive
  4. Defensive
  5. Bomb-focused
  6. Territorial
Plus direct head-to-head matches between Champion and Challenger.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

from engine.bitboard import BLAST_MASKS, BOARD_SIZE, CENTRE_INDEX, coord_to_index
from engine.bomb_logic import score_bomb_placements
from engine.evaluation import evaluate_board_state
from engine.movegen import blocked_mask, count_legal_moves, legal_move_pairs
from engine.negamax import NegamaxSearch
from engine.search import AdaptiveChallengerEngine, HybridSearchEngine
from engine.territory import analyze_voronoi_bb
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


def _chebyshev(a: int, b: int) -> int:
    return max(abs(a // BOARD_SIZE - b // BOARD_SIZE), abs(a % BOARD_SIZE - b % BOARD_SIZE))


class _AgentPolicy:
    def __init__(self, kind: str, seed: int, budget_ms: float) -> None:
        self.kind = kind
        self.rng = random.Random(seed)
        self.budget_ms = budget_ms
        self.tracker: MatchStateTracker | None = None
        self.negamax = NegamaxSearch()
        self.helper_world_builder = HybridSearchEngine(seed=seed)
        self.challenger = AdaptiveChallengerEngine(seed=seed)
        self.times_ms: list[float] = []
        self.timeouts: int = 0

    def on_start(self, start: StartObservation) -> None:
        self.tracker = MatchStateTracker(start)
        self.challenger.reset_match()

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
        elif self.kind == "champion_negamax":
            world = self.helper_world_builder._build_primary_world(self.tracker, obs)
            act = self.negamax.search(world, max_depth=3, budget_ms=self.budget_ms).action
        elif self.kind == "challenger_phase6":
            act = self.challenger.choose_action(self.tracker, obs, budget_ms=self.budget_ms).action
        elif self.kind == "random":
            act = move_action(self.rng.choice(pairs)[0])
        else:
            act = self._styled_opponent(obs, pairs, opp_idx)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.times_ms.append(dt_ms)
        if dt_ms > 2000.0:
            self.timeouts += 1
        self.tracker.record_action(obs.t, act)
        return act

    def _styled_opponent(
        self,
        obs: AgentObservation,
        pairs: list[tuple[str, int]],
        opp_idx: int,
    ) -> SimAction:
        assert self.tracker is not None
        my_idx = self.tracker.my_idx
        my_bit = 1 << my_idx
        danger_bb = BLAST_MASKS[self.tracker.placed_pos_idx] if self.tracker.placed_pos_idx >= 0 else 0

        # Bomb-focused & Aggressive bots place bombs aggressively when safe
        if obs.has_bomb and self.tracker.placed_pos_idx < 0:
            bevals = score_bomb_placements(
                my_idx=my_idx,
                has_bomb=True,
                obstacles_bb=self.tracker.obstacles_bb,
                trails_bb=self.tracker.observed_trails_bb,
                opp_idx=opp_idx,
                existing_bomb_idx=self.tracker.placed_pos_idx,
            )
            if bevals and bevals[0].is_safe:
                if self.kind == "bomb_focused" and bevals[0].score > -5.0:
                    return bomb_action(bevals[0].countdown)
                if self.kind in ("greedy", "aggressive") and bevals[0].score > 25.0:
                    return bomb_action(bevals[0].countdown)

        anchor_opp = opp_idx if opp_idx >= 0 else coord_to_index(*self.tracker.opp_last_known_pos)
        best_d = pairs[0][0]
        best_score = -1e18

        for d, t_idx in pairs:
            post_trails = self.tracker.observed_trails_bb | my_bit
            post_blk = blocked_mask(self.tracker.obstacles_bb, post_trails, opp_idx=opp_idx, bomb_idx=self.tracker.placed_pos_idx)
            mob = count_legal_moves(t_idx, post_blk)
            in_blast = bool((1 << t_idx) & danger_bb)

            if self.kind == "greedy":
                s = evaluate_board_state(
                    my_idx=t_idx,
                    opp_idx=opp_idx,
                    obstacles_bb=self.tracker.obstacles_bb,
                    trails_bb=post_trails,
                    has_bomb_my=obs.has_bomb,
                    has_bomb_opp=self.tracker.opp_has_bomb_est,
                    pickup_active=obs.pickup,
                    placed_bomb_idx=self.tracker.placed_pos_idx,
                    placed_turn=self.tracker.placed_turn,
                    current_turn=obs.t + 1,
                    known_countdown=self.tracker.placed_cd,
                ).total
            elif self.kind == "aggressive":
                dist = _chebyshev(t_idx, anchor_opp)
                s = mob * 3.5 - dist * 5.0 - (120.0 if in_blast else 0.0) + (18.0 if (obs.pickup and t_idx == CENTRE_INDEX) else 0.0)
            elif self.kind == "defensive":
                dist = _chebyshev(t_idx, anchor_opp)
                s = mob * 6.0 + dist * 4.0 - (150.0 if in_blast else 0.0)
            elif self.kind == "bomb_focused":
                d_cen = _chebyshev(t_idx, CENTRE_INDEX)
                s = mob * 3.5 - (d_cen * 8.0 if (obs.pickup or (3 <= obs.t <= 12 and not obs.has_bomb)) else 0.0) - (130.0 if in_blast else 0.0)
            elif self.kind == "territorial":
                vor = analyze_voronoi_bb(
                    my_idx=t_idx,
                    opp_mask=1 << anchor_opp,
                    obstacles_bb=self.tracker.obstacles_bb,
                    trails_bb=post_trails,
                    placed_bomb_idx=self.tracker.placed_pos_idx,
                )
                s = vor.territory_advantage * 8.0 + mob * 3.0 - (130.0 if in_blast else 0.0)
            else:
                s = float(mob)

            if s > best_score:
                best_score = s
                best_d = d

        return move_action(best_d)  # type: ignore[arg-type]


@dataclass
class MatchupRow:
    opponent: str
    w: int = 0
    d: int = 0
    l: int = 0
    turns: int = 0
    times_ms: list[float] = None  # type: ignore[assignment]
    strikes: int = 0

    def __post_init__(self) -> None:
        if self.times_ms is None:
            self.times_ms = []

    @property
    def win_rate(self) -> float:
        tot = self.w + self.d + self.l
        return (self.w + 0.5 * self.d) / max(1, tot) * 100.0

    @property
    def avg_turns(self) -> float:
        tot = self.w + self.d + self.l
        return self.turns / max(1, tot)

    @property
    def avg_ms(self) -> float:
        return sum(self.times_ms) / max(1, len(self.times_ms))

    @property
    def max_ms(self) -> float:
        return max(self.times_ms) if self.times_ms else 0.0


def _eval_against_suite(
    agent_kind: str,
    opponents: tuple[str, ...],
    matches_per_opp: int,
    budget_ms: float,
) -> dict[str, MatchupRow]:
    rows: dict[str, MatchupRow] = {}
    for opp_idx_i, opp_name in enumerate(opponents):
        row = MatchupRow(opp_name)
        for m in range(matches_per_opp):
            seed = 5000 + opp_idx_i * 101 + m * 19
            cfg = SimConfig(seed=seed)
            ag = _AgentPolicy(agent_kind, seed + 1, budget_ms)
            op = _AgentPolicy(opp_name, seed + 2, budget_ms)
            if m % 2 == 0:
                res = GameSimulator.run_match(ag, op, cfg, on_start_a=ag.on_start, on_start_b=op.on_start)
                ag_seat = "A"
                ag_strikes = res.final_state.strikes_a
            else:
                res = GameSimulator.run_match(op, ag, cfg, on_start_a=op.on_start, on_start_b=ag.on_start)
                ag_seat = "B"
                ag_strikes = res.final_state.strikes_b

            row.turns += res.turns
            row.times_ms.extend(ag.times_ms)
            row.strikes += ag_strikes
            if res.is_draw:
                row.d += 1
            elif res.winner == ag_seat:
                row.w += 1
            else:
                row.l += 1
        rows[opp_name] = row
    return rows


def run_benchmark(matches_per_opp: int = 12, h2h_matches: int = 16, budget_ms: float = 55.0) -> None:
    opponents = ("random", "greedy", "aggressive", "defensive", "bomb_focused", "territorial")
    t0 = time.perf_counter()

    champ_rows = _eval_against_suite("champion_negamax", opponents, matches_per_opp, budget_ms)
    chall_rows = _eval_against_suite("challenger_phase6", opponents, matches_per_opp, budget_ms)

    # Head-to-head Champion vs Challenger
    h2h_c = MatchupRow("challenger_phase6")
    for m in range(h2h_matches):
        seed = 9000 + m * 23
        cfg = SimConfig(seed=seed)
        ch = _AgentPolicy("champion_negamax", seed + 1, budget_ms)
        cl = _AgentPolicy("challenger_phase6", seed + 2, budget_ms)
        if m % 2 == 0:
            res = GameSimulator.run_match(cl, ch, cfg, on_start_a=cl.on_start, on_start_b=ch.on_start)
            cl_seat = "A"
            cl_strikes = res.final_state.strikes_a
        else:
            res = GameSimulator.run_match(ch, cl, cfg, on_start_a=ch.on_start, on_start_b=cl.on_start)
            cl_seat = "B"
            cl_strikes = res.final_state.strikes_b
        h2h_c.turns += res.turns
        h2h_c.times_ms.extend(cl.times_ms)
        h2h_c.strikes += cl_strikes
        if res.is_draw:
            h2h_c.d += 1
        elif res.winner == cl_seat:
            h2h_c.w += 1
        else:
            h2h_c.l += 1

    elapsed_s = time.perf_counter() - t0
    print(f"Phase 6 Champion vs Challenger Benchmark ({matches_per_opp} matches/opp, h2h={h2h_matches}, budget={budget_ms:.0f}ms, time={elapsed_s:.2f}s)\n")
    print(f"{'Opponent':<14} | {'Champion (Negamax)':<26} | {'Challenger (Phase 6)':<26}")
    print("-" * 74)

    c_tot_w = c_tot_d = c_tot_l = 0
    l_tot_w = l_tot_d = l_tot_l = 0
    c_all_ms: list[float] = []
    l_all_ms: list[float] = []
    c_turns = l_turns = 0

    for opp in opponents:
        cr = champ_rows[opp]
        lr = chall_rows[opp]
        c_tot_w += cr.w; c_tot_d += cr.d; c_tot_l += cr.l; c_turns += cr.turns; c_all_ms.extend(cr.times_ms)
        l_tot_w += lr.w; l_tot_d += lr.d; l_tot_l += lr.l; l_turns += lr.turns; l_all_ms.extend(lr.times_ms)
        c_str = f"{cr.w:2d}-{cr.d:2d}-{cr.l:2d} ({cr.win_rate:5.1f}% | {cr.avg_ms:4.1f}ms)"
        l_str = f"{lr.w:2d}-{lr.d:2d}-{lr.l:2d} ({lr.win_rate:5.1f}% | {lr.avg_ms:4.1f}ms)"
        print(f"{opp:<14} | {c_str:<26} | {l_str:<26}")

    c_n = max(1, c_tot_w + c_tot_d + c_tot_l)
    l_n = max(1, l_tot_w + l_tot_d + l_tot_l)
    c_wr = (c_tot_w + 0.5 * c_tot_d) / c_n * 100.0
    l_wr = (l_tot_w + 0.5 * l_tot_d) / l_n * 100.0

    print("-" * 74)
    print(
        f"Overall Suite  | {c_tot_w:2d}-{c_tot_d:2d}-{c_tot_l:2d} ({c_wr:5.1f}% | avgT={c_turns/c_n:4.1f}) "
        f"| {l_tot_w:2d}-{l_tot_d:2d}-{l_tot_l:2d} ({l_wr:5.1f}% | avgT={l_turns/l_n:4.1f})"
    )
    print(
        f"Decision Time  | avg={sum(c_all_ms)/len(c_all_ms):.2f}ms max={max(c_all_ms):.2f}ms      "
        f"| avg={sum(l_all_ms)/len(l_all_ms):.2f}ms max={max(l_all_ms):.2f}ms"
    )
    print(
        f"\nHead-to-Head (Challenger vs Champion): "
        f"{h2h_c.w}W-{h2h_c.d}D-{h2h_c.l}L ({h2h_c.win_rate:.1f}% Challenger score, avgT={h2h_c.avg_turns:.1f}, strikes={h2h_c.strikes})"
    )


if __name__ == "__main__":
    run_benchmark()
