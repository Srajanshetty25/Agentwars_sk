"""Fog-of-War Self-Play Framework & 9-Bot Opponent League for AgentWars.

Strictly isolates agent policies from authoritative ``SimState``: every policy
only sees ``StartObservation`` and 5x5 Fog-of-War ``AgentObservation`` updates
via its own ``MatchStateTracker``.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Any

from engine.bitboard import BLAST_MASKS, BOARD_SIZE, CENTRE_INDEX, coord_to_index
from engine.bomb_logic import evaluate_bomb_placement, score_bomb_placements
from engine.evaluation import EvalBreakdown, evaluate_board_state, evaluate_tracker_state
from engine.movegen import blocked_mask, count_legal_moves, legal_move_pairs
from engine.negamax import NegamaxSearch
from engine.opponent_model import OpponentModel
from engine.search import AdaptiveChallengerEngine, HybridSearchEngine
from engine.territory import analyze_voronoi_bb
from simulator.match_state import MatchStateTracker
from simulator.sim import (
    AgentObservation,
    GameSimulator,
    Seat,
    SimAction,
    SimConfig,
    StartObservation,
    bomb_action,
    move_action,
)
from training.dataset import DecisionSample
from training.rewards import DEFAULT_REWARD_CONFIG, RewardConfig, compute_match_returns, compute_step_reward
from training.rl_agent import FEATURE_NAMES, LinearRLAgent

LEAGUE_OPPONENTS: tuple[str, ...] = (
    "random",
    "greedy",
    "aggressive",
    "defensive",
    "bomb_focused",
    "territorial",
    "champion_negamax",
    "challenger_phase6",
    "experimental_rl",
)


def _chebyshev(a: int, b: int) -> int:
    return max(abs(a // BOARD_SIZE - b // BOARD_SIZE), abs(a % BOARD_SIZE - b % BOARD_SIZE))


def _format_action(act: SimAction) -> str:
    return f"MOVE:{act.dir}" if act.kind == "MOVE" else f"BOMB:{act.cd}"


class LeaguePolicy:
    """Fog-of-War policy wrapper supporting all 9 league archetypes + RL training trace."""

    def __init__(
        self,
        kind: str,
        *,
        seed: int = 42,
        budget_ms: float = 45.0,
        rl_agent: LinearRLAgent | None = None,
        epsilon: float = 0.0,
        collect_trace: bool = False,
        agent_config: Any = None,
    ) -> None:
        if kind not in LEAGUE_OPPONENTS and kind != "configured":
            raise ValueError(f"Unknown league opponent {kind!r}; expected one of {LEAGUE_OPPONENTS}")
        if kind == "configured" and agent_config is None:
            raise ValueError("agent_config must be provided when kind == 'configured'")
        self.kind = kind
        self.rng = random.Random(seed)
        self.budget_ms = budget_ms
        self.rl_agent = rl_agent
        self.epsilon = epsilon
        self.collect_trace = collect_trace
        self.agent_config = agent_config

        self.tracker: MatchStateTracker | None = None
        self.opponent_model = OpponentModel()
        self.negamax = NegamaxSearch()
        self.helper_builder = HybridSearchEngine(seed=seed)
        self.challenger = (
            HybridSearchEngine(seed=seed, config=agent_config)
            if agent_config is not None
            else AdaptiveChallengerEngine(seed=seed)
        )

        self.times_ms: list[float] = []
        self.timeouts: int = 0
        self.turn_records: list[dict[str, Any]] = []
        self._prev_has_bomb: bool = False
        self._prev_strikes: int = 0

    def on_start(self, start: StartObservation) -> None:
        self.tracker = MatchStateTracker(start)
        self.opponent_model = OpponentModel()
        self.challenger.reset_match()
        self.times_ms = []
        self.timeouts = 0
        self.turn_records = []
        self._prev_has_bomb = False
        self._prev_strikes = 0

    def __call__(self, obs: AgentObservation) -> SimAction:
        assert self.tracker is not None
        t0 = time.perf_counter()
        self.tracker.update(obs)
        self.opponent_model.observe(self.tracker, obs)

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
        legal_strs = tuple(f"MOVE:{d}" for d, _ in pairs)

        features: list[float] | None = None
        opp_probs_str: dict[str, float] | None = None
        placed_safe_trap = False
        placed_unsafe_bomb = False

        if not pairs:
            chosen = move_action("N")
        elif self.kind == "experimental_rl":
            assert self.rl_agent is not None, "rl_agent must be supplied for experimental_rl"
            chosen, features, _, legal_acts = self.rl_agent.select_action(
                self.tracker, obs, epsilon=self.epsilon, opponent_model=self.opponent_model
            )
            if legal_acts:
                legal_strs = tuple(_format_action(a) for a in legal_acts)
        elif self.kind == "champion_negamax":
            world = self.helper_builder._build_primary_world(self.tracker, obs)
            chosen = self.negamax.search(world, max_depth=3, budget_ms=self.budget_ms).action
        elif self.kind in ("challenger_phase6", "configured"):
            chosen = self.challenger.choose_action(self.tracker, obs, budget_ms=self.budget_ms).action
            if self.collect_trace:
                world = self.challenger._build_primary_world(self.tracker, obs)
                opp_p = self.challenger.opponent_model.predict_opponent_actions(world)
                opp_probs_str = {_format_action(k): round(v, 4) for k, v in opp_p.items()}
        elif self.kind == "random":
            chosen = move_action(self.rng.choice(pairs)[0])
        else:
            chosen = self._heuristic_opponent(obs, pairs, opp_idx)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.times_ms.append(dt_ms)
        if dt_ms > 2000.0:
            self.timeouts += 1

        if chosen.kind == "BOMB" and chosen.cd is not None:
            bev = evaluate_bomb_placement(
                my_idx=self.tracker.my_idx,
                countdown=int(chosen.cd),
                has_bomb=bool(obs.has_bomb),
                obstacles_bb=self.tracker.obstacles_bb,
                trails_bb=self.tracker.observed_trails_bb,
                opp_idx=opp_idx,
                existing_bomb_idx=self.tracker.placed_pos_idx,
                destroy_obstacles=self.tracker.destroy_obstacles,
            )
            if not bev.is_safe:
                placed_unsafe_bomb = True
            elif bev.opp_trapped_prob >= 0.45:
                placed_safe_trap = True

        if self.collect_trace:
            ev_bd = evaluate_tracker_state(
                self.tracker, has_bomb_my=bool(obs.has_bomb), pickup_active=bool(obs.pickup)
            )
            max_q_here = (
                self.rl_agent.max_q_for_state(self.tracker, obs, opponent_model=self.opponent_model)
                if self.rl_agent is not None
                else 0.0
            )
            danger_bb = BLAST_MASKS[self.tracker.placed_pos_idx] if self.tracker.placed_pos_idx >= 0 else 0
            safe_escapes = sum(1 for _, tidx in pairs if not ((1 << tidx) & danger_bb))
            self.turn_records.append(
                {
                    "obs": obs,
                    "legal_actions": legal_strs,
                    "selected_action": _format_action(chosen),
                    "features": features,
                    "opp_action_probs": opp_probs_str,
                    "eval_bd": ev_bd,
                    "territory_adv": ev_bd.voronoi.territory_advantage,
                    "mobility": len(pairs),
                    "safe_escapes": safe_escapes,
                    "collected_pickup": bool(obs.has_bomb and not self._prev_has_bomb),
                    "placed_safe_trap": placed_safe_trap,
                    "placed_unsafe_bomb": placed_unsafe_bomb,
                    "entered_dead_end": (len(pairs) <= 1),
                    "incurred_strike": (obs.strikes > self._prev_strikes),
                    "max_q": max_q_here,
                }
            )

        self._prev_has_bomb = bool(obs.has_bomb)
        self._prev_strikes = int(obs.strikes)
        self.tracker.record_action(obs.t, chosen)
        return chosen

    def _heuristic_opponent(
        self,
        obs: AgentObservation,
        pairs: list[tuple[str, int]],
        opp_idx: int,
    ) -> SimAction:
        assert self.tracker is not None
        my_idx = self.tracker.my_idx
        my_bit = 1 << my_idx
        danger_bb = BLAST_MASKS[self.tracker.placed_pos_idx] if self.tracker.placed_pos_idx >= 0 else 0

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
            post_blk = blocked_mask(
                self.tracker.obstacles_bb,
                post_trails,
                opp_idx=opp_idx,
                bomb_idx=self.tracker.placed_pos_idx,
            )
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


@dataclass(frozen=True, slots=True)
class SelfPlayConfig:
    """Configuration for reproducible self-play batches."""

    num_matches: int = 20
    base_seed: int = 1000
    alternate_seats: bool = True
    budget_ms: float = 45.0
    destroy_obstacles: bool = False  # Unverified flag kept explicit
    num_obstacles: int | None = None
    bomb_spawn_turn: int | None = None


@dataclass(slots=True)
class MatchTrace:
    """Trace of one simulated match including per-seat rewards & samples."""

    match_id: str
    seed: int
    seat_a_kind: str
    seat_b_kind: str
    winner: Seat | None
    reason: str
    turns: int
    strikes_a: int
    strikes_b: int
    avg_ms_a: float
    avg_ms_b: float
    samples_a: list[DecisionSample] = field(default_factory=list)
    samples_b: list[DecisionSample] = field(default_factory=list)
    features_a: list[list[float]] = field(default_factory=list)
    rewards_a: list[float] = field(default_factory=list)
    returns_a: list[float] = field(default_factory=list)
    next_max_q_a: list[float] = field(default_factory=list)
    features_b: list[list[float]] = field(default_factory=list)
    rewards_b: list[float] = field(default_factory=list)
    returns_b: list[float] = field(default_factory=list)
    next_max_q_b: list[float] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class SelfPlaySummary:
    """Aggregate statistics for Agent A across a batch of matches vs Agent B."""

    agent_a: str
    agent_b: str
    matches: int
    wins_a: int
    draws: int
    losses_a: int
    win_rate_a: float
    avg_turns: float
    avg_territory_adv_a: float
    avg_ms_a: float
    max_ms_a: float
    timeouts_a: int
    strikes_a: int


def _build_seat_outputs(
    *,
    match_id: str,
    seed: int,
    seat: Seat,
    records: list[dict[str, Any]],
    winner: Seat | None,
    reason: str,
    total_turns: int,
    reward_cfg: RewardConfig,
    gamma: float = 0.96,
) -> tuple[list[DecisionSample], list[list[float]], list[float], list[float], list[float]]:
    if not records:
        return [], [], [], [], []

    is_draw = winner is None
    is_win = winner == seat
    is_loss = (winner is not None) and (winner != seat)
    outcome_val = 1.0 if is_win else (0.0 if is_draw else -1.0)
    opp_seat = "B" if seat == "A" else "A"
    opp_blast_elim = reason == f"{opp_seat}_eliminated_by_blast"
    self_blast_elim = reason in (f"{seat}_eliminated_by_blast", "both_eliminated_by_blast")

    n = len(records)
    rewards: list[float] = []
    feats: list[list[float]] = []
    next_max_qs: list[float] = []

    for i, rec in enumerate(records):
        prev_terr = records[i - 1]["territory_adv"] if i > 0 else rec["territory_adv"]
        prev_mob = records[i - 1]["mobility"] if i > 0 else rec["mobility"]
        is_last = i == n - 1
        rb = compute_step_reward(
            prev_territory_adv=prev_terr,
            cur_territory_adv=rec["territory_adv"],
            prev_mobility=prev_mob,
            cur_mobility=rec["mobility"],
            safe_escape_count=rec["safe_escapes"],
            collected_pickup=rec["collected_pickup"],
            placed_safe_trap_bomb=rec["placed_safe_trap"],
            placed_unsafe_bomb=rec["placed_unsafe_bomb"],
            entered_dead_end=rec["entered_dead_end"],
            incurred_strike=rec["incurred_strike"],
            match_done=is_last,
            is_win=is_win,
            is_loss=is_loss,
            is_draw=is_draw,
            eliminated_opp_by_blast=opp_blast_elim,
            self_eliminated_by_blast=self_blast_elim,
            config=reward_cfg,
        )
        rewards.append(rb.total)
        if rec["features"] is not None:
            feats.append(rec["features"])
        next_max_qs.append(records[i + 1]["max_q"] if i + 1 < n else 0.0)

    returns = compute_match_returns(rewards, gamma=gamma)
    samples: list[DecisionSample] = []
    for i, rec in enumerate(records):
        obs: AgentObservation = rec["obs"]
        ev: EvalBreakdown = rec["eval_bd"]
        eval_dict = {
            "mobility": round(ev.mobility, 3),
            "territory": round(ev.territory, 3),
            "safety": round(ev.safety, 3),
            "escape_routes": round(ev.escape_routes, 3),
            "centre_control": round(ev.centre_control, 3),
            "bomb_opportunity": round(ev.bomb_opportunity, 3),
            "trap_potential": round(ev.trap_potential, 3),
            "opponent_pressure": round(ev.opponent_pressure, 3),
            "survival": round(ev.survival, 3),
            "total": round(ev.total, 3),
        }
        samples.append(
            DecisionSample(
                match_id=match_id,
                seed=seed,
                seat=seat,
                turn=int(obs.t),
                pos=obs.pos,
                opp_visible=obs.opp,
                pickup=obs.pickup,
                has_bomb=obs.has_bomb,
                placed=(obs.placed.pos[0], obs.placed.pos[1], obs.placed.pt)
                if obs.placed is not None
                else None,
                legal_actions=rec["legal_actions"],
                selected_action=rec["selected_action"],
                opp_action_probs=rec["opp_action_probs"],
                eval_components=eval_dict,
                territory_advantage=int(rec["territory_adv"]),
                reward=round(rewards[i], 5),
                discounted_return=round(returns[i], 5),
                match_outcome=outcome_val,
                survival_duration=total_turns,
            )
        )
    return samples, feats, rewards, returns, next_max_qs


class SelfPlayRunner:
    """Runs reproducible Fog-of-War self-play matches and aggregates traces."""

    def __init__(self, reward_config: RewardConfig = DEFAULT_REWARD_CONFIG) -> None:
        self.reward_config = reward_config

    def run_single_match(
        self,
        *,
        match_id: str,
        seed: int,
        policy_a: LeaguePolicy,
        policy_b: LeaguePolicy,
        config: SelfPlayConfig,
    ) -> MatchTrace:
        sim_cfg = SimConfig(
            seed=seed,
            num_obstacles=config.num_obstacles,
            bomb_spawn_turn=config.bomb_spawn_turn,
            destroy_obstacles=config.destroy_obstacles,
        )
        res = GameSimulator.run_match(
            policy_a,
            policy_b,
            sim_cfg,
            on_start_a=policy_a.on_start,
            on_start_b=policy_b.on_start,
        )
        s_a, f_a, r_a, g_a, nq_a = _build_seat_outputs(
            match_id=match_id,
            seed=seed,
            seat="A",
            records=policy_a.turn_records,
            winner=res.winner,
            reason=res.reason,
            total_turns=res.turns,
            reward_cfg=self.reward_config,
        )
        s_b, f_b, r_b, g_b, nq_b = _build_seat_outputs(
            match_id=match_id,
            seed=seed,
            seat="B",
            records=policy_b.turn_records,
            winner=res.winner,
            reason=res.reason,
            total_turns=res.turns,
            reward_cfg=self.reward_config,
        )
        avg_a = sum(policy_a.times_ms) / max(1, len(policy_a.times_ms))
        avg_b = sum(policy_b.times_ms) / max(1, len(policy_b.times_ms))
        return MatchTrace(
            match_id=match_id,
            seed=seed,
            seat_a_kind=policy_a.kind,
            seat_b_kind=policy_b.kind,
            winner=res.winner,
            reason=res.reason,
            turns=res.turns,
            strikes_a=res.final_state.strikes_a,
            strikes_b=res.final_state.strikes_b,
            avg_ms_a=avg_a,
            avg_ms_b=avg_b,
            samples_a=s_a,
            samples_b=s_b,
            features_a=f_a,
            rewards_a=r_a,
            returns_a=g_a,
            next_max_q_a=nq_a,
            features_b=f_b,
            rewards_b=r_b,
            returns_b=g_b,
            next_max_q_b=nq_b,
        )

    def run_series(
        self,
        agent_a_kind: str,
        agent_b_kind: str,
        config: SelfPlayConfig,
        *,
        rl_agent_a: LinearRLAgent | None = None,
        rl_agent_b: LinearRLAgent | None = None,
        epsilon_a: float = 0.0,
        epsilon_b: float = 0.0,
        collect_traces: bool = True,
    ) -> tuple[SelfPlaySummary, list[MatchTrace]]:
        wins_a = draws = losses_a = total_turns = timeouts_a = strikes_a = 0
        all_ms_a: list[float] = []
        terr_advs_a: list[int] = []
        traces: list[MatchTrace] = []

        for m in range(config.num_matches):
            seed = config.base_seed + m * 19
            a_is_first = True if not config.alternate_seats else (m % 2 == 0)
            p_a = LeaguePolicy(
                agent_a_kind,
                seed=seed + 1,
                budget_ms=config.budget_ms,
                rl_agent=rl_agent_a,
                epsilon=epsilon_a,
                collect_trace=collect_traces,
            )
            p_b = LeaguePolicy(
                agent_b_kind,
                seed=seed + 2,
                budget_ms=config.budget_ms,
                rl_agent=rl_agent_b,
                epsilon=epsilon_b,
                collect_trace=collect_traces,
            )
            match_id = f"{agent_a_kind}_vs_{agent_b_kind}_m{m}_s{seed}"
            if a_is_first:
                tr = self.run_single_match(
                    match_id=match_id, seed=seed, policy_a=p_a, policy_b=p_b, config=config
                )
                seat_a: Seat = "A"
                st_a = tr.strikes_a
                all_ms_a.extend(p_a.times_ms)
                timeouts_a += p_a.timeouts
                terr_advs_a.extend(s.territory_advantage for s in tr.samples_a)
            else:
                tr = self.run_single_match(
                    match_id=match_id, seed=seed, policy_a=p_b, policy_b=p_a, config=config
                )
                seat_a = "B"
                st_a = tr.strikes_b
                all_ms_a.extend(p_a.times_ms)
                timeouts_a += p_a.timeouts
                terr_advs_a.extend(s.territory_advantage for s in tr.samples_b)

            traces.append(tr)
            total_turns += tr.turns
            strikes_a += st_a
            if tr.winner is None:
                draws += 1
            elif tr.winner == seat_a:
                wins_a += 1
            else:
                losses_a += 1

        n = max(1, config.num_matches)
        wr = (wins_a + 0.5 * draws) / n * 100.0
        avg_terr = sum(terr_advs_a) / max(1, len(terr_advs_a))
        avg_ms = sum(all_ms_a) / max(1, len(all_ms_a))
        max_ms = max(all_ms_a) if all_ms_a else 0.0
        summary = SelfPlaySummary(
            agent_a=agent_a_kind,
            agent_b=agent_b_kind,
            matches=config.num_matches,
            wins_a=wins_a,
            draws=draws,
            losses_a=losses_a,
            win_rate_a=wr,
            avg_turns=total_turns / n,
            avg_territory_adv_a=avg_terr,
            avg_ms_a=avg_ms,
            max_ms_a=max_ms,
            timeouts_a=timeouts_a,
            strikes_a=strikes_a,
        )
        return summary, traces
