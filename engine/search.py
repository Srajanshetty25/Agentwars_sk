"""Adaptive Hybrid Search Controller with strict time-budget management.

Routes each turn dynamically across specialized engines based on tactical
danger, mobility, connectivity, and remaining time measured via
``time.perf_counter()``:

- Forced moves (1 legal move, no safe bomb): immediate return (< 5 ms).
- Low remaining time: instant heuristic fallback (< 10 ms).
- Disconnected endgame: exact/bounded longest-path solver (`EndgameSolver`).
- Close tactical duel / active bomb danger: Joint-Action Negamax / Tactical
  Endgame + bomb safety/trap evaluation.
- Normal interactive play: Hybrid 2-ply Joint Negamax blunder screen +
  Determinized Simultaneous-Move MCTS over ``MatchStateTracker`` worlds.

Guarantees a legal fallback action (never stepping onto obstacles, trails,
visible opponent, or a placed bomb).
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from engine.bitboard import BLAST_MASKS, BOARD_SIZE, CENTRE_INDEX, coord_to_index
from engine.bomb_logic import score_bomb_placements
from engine.config import AgentConfig
from engine.endgame import EndgameSolver
from engine.evaluation import DEFAULT_WEIGHTS, LOSS_SCORE, EvalWeights, fast_eval_bb
from engine.mcts import MCTSSearch, sample_determinized_worlds
from engine.movegen import blocked_mask, count_legal_moves, legal_move_pairs
from engine.negamax import NegamaxSearch, SearchState, step_simultaneous_bb
from engine.opening import OpeningEngine
from engine.opponent_model import OpponentModel, OpponentStyle
from engine.territory import analyze_voronoi_from_tracker
from simulator.sim import SimAction, bomb_action, move_action

if TYPE_CHECKING:
    from simulator.match_state import MatchStateTracker

_STYLE_TO_ROLLOUT: dict[OpponentStyle, int] = {
    OpponentStyle.TERRITORIAL: 0,
    OpponentStyle.AGGRESSIVE: 1,
    OpponentStyle.DEFENSIVE: 2,
    OpponentStyle.BOMB_FOCUSED: 1,
    OpponentStyle.OPPORTUNISTIC: 0,
    OpponentStyle.UNPREDICTABLE: 3,
}


@dataclass(frozen=True, slots=True)
class SearchDecision:
    """Final decision and diagnostics returned by ``HybridSearchEngine``."""

    action: SimAction
    mode: str
    score: float
    elapsed_ms: float
    detail: str


def fast_safe_fallback(
    *,
    my_idx: int,
    obstacles_bb: int,
    trails_bb: int,
    opp_idx: int = -1,
    placed_bomb_idx: int = -1,
) -> SimAction:
    """Instant (< 0.2 ms) legal fallback preferring non-blast squares with high mobility."""
    blk = blocked_mask(obstacles_bb, trails_bb, opp_idx=opp_idx, bomb_idx=placed_bomb_idx)
    pairs = legal_move_pairs(my_idx, blk)
    if not pairs:
        return move_action("N")
    if len(pairs) == 1:
        return move_action(pairs[0][0])

    danger_bb = BLAST_MASKS[placed_bomb_idx] if placed_bomb_idx >= 0 else 0
    my_bit = 1 << my_idx
    best_d = pairs[0][0]
    best_key = (-999, -999)
    for d, t_idx in pairs:
        safe = 0 if ((1 << t_idx) & danger_bb) else 1
        onward = count_legal_moves(t_idx, blk | my_bit)
        key = (safe, onward)
        if key > best_key:
            best_key = key
            best_d = d
    return move_action(best_d)


class HybridSearchEngine:
    """Adaptive search controller respecting the < 3000 ms turn limit."""

    def __init__(
        self,
        *,
        turn_timeout_ms: float = 3000.0,
        critical_budget_ms: float = 1550.0,
        ordinary_budget_ms: float = 900.0,
        reserve_margin_ms: float = 950.0,
        weights: EvalWeights = DEFAULT_WEIGHTS,
        seed: int = 42,
        enable_opening: bool = False,
        enable_opponent_model: bool = False,
        config: AgentConfig | None = None,
    ) -> None:
        self.turn_timeout_ms = turn_timeout_ms
        self.critical_budget_ms = min(critical_budget_ms, max(100.0, turn_timeout_ms - reserve_margin_ms))
        self.ordinary_budget_ms = min(ordinary_budget_ms, self.critical_budget_ms)
        self.reserve_margin_ms = reserve_margin_ms
        self.seed = seed

        if config is not None:
            self.agent_config = config
            self.weights = config.eval_weights
            self.enable_opening = config.enable_opening
            self.enable_opponent_model = config.enable_opponent_model
        else:
            self.agent_config = AgentConfig(
                enable_opening=enable_opening,
                enable_opponent_model=enable_opponent_model,
                eval_weights=weights,
            )
            self.weights = weights
            self.enable_opening = enable_opening
            self.enable_opponent_model = enable_opponent_model

        st_cfg = self.agent_config.search
        op_cfg = self.agent_config.opening
        om_cfg = self.agent_config.opponent_model

        self.rng = random.Random(seed)
        self.negamax = NegamaxSearch(
            weights=self.weights,
            worst_case_far=st_cfg.negamax_worst_weight_far,
        )
        self.mcts = MCTSSearch(
            exploration_c=st_cfg.mcts_exploration_c,
            rollout_depth=st_cfg.mcts_rollout_depth,
            weights=self.weights,
            seed=seed,
        )
        self.opening_engine = OpeningEngine(
            max_opening_turn=op_cfg.max_opening_turn,
            terr_mult=op_cfg.terr_mult,
            mob_mult=op_cfg.mob_mult,
            centre_mult=op_cfg.centre_mult,
            pressure_mult=op_cfg.pressure_mult,
        )
        self.opponent_model = OpponentModel(
            prior_strength=om_cfg.prior_strength,
            decay=om_cfg.decay,
            temp_base=om_cfg.temp_base,
            exploration_floor=om_cfg.exploration_floor,
        )

    def reset_match(self) -> None:
        """Reset per-match opponent model state before a new match."""
        om_cfg = self.agent_config.opponent_model
        self.opponent_model = OpponentModel(
            prior_strength=om_cfg.prior_strength,
            decay=om_cfg.decay,
            temp_base=om_cfg.temp_base,
            exploration_floor=om_cfg.exploration_floor,
        )

    def _build_primary_world(self, tracker: MatchStateTracker, obs: Any) -> SearchState:
        opp_pos = tracker.opp_confirmed_pos
        if opp_pos is not None:
            opp_idx = coord_to_index(opp_pos[0], opp_pos[1])
        else:
            # Pick highest-probability / closest candidate from deductive mask (never fabricate)
            poss = tracker.opp_possible_mask
            if poss:
                best_i = -1
                best_d = 999
                mr, mc = tracker.my_idx // BOARD_SIZE, tracker.my_idx % BOARD_SIZE
                tmp = poss
                while tmp:
                    lsb = tmp & -tmp
                    idx = lsb.bit_length() - 1
                    d = max(abs(idx // BOARD_SIZE - mr), abs(idx % BOARD_SIZE - mc))
                    if d < best_d:
                        best_d = d
                        best_i = idx
                    tmp ^= lsb
                opp_idx = best_i
            else:
                opp_idx = coord_to_index(*tracker.opp_last_known_pos)

        placed_cd = -1
        if tracker.placed_pos_idx >= 0:
            if tracker.placed_cd is not None:
                placed_cd = tracker.placed_cd
            elif tracker.possible_bomb_cds:
                # Conservative: assume earliest possible detonation when evaluating immediate danger
                placed_cd = tracker.possible_bomb_cds[0]
            else:
                placed_cd = 2

        return SearchState(
            turn=int(obs.t),
            my_idx=tracker.my_idx,
            opp_idx=opp_idx,
            obstacles_bb=tracker.obstacles_bb,
            trails_bb=tracker.observed_trails_bb,
            has_bomb_my=bool(obs.has_bomb),
            has_bomb_opp=tracker.opp_has_bomb_est,
            pickup_active=bool(obs.pickup),
            pickup_resolved=tracker.pickup_ever_seen or (int(obs.t) > 12),
            bomb_spawn_turn=8 if not tracker.pickup_ever_seen and int(obs.t) <= 12 else -1,
            placed_idx=tracker.placed_pos_idx,
            placed_pt=tracker.placed_turn,
            placed_cd=placed_cd,
            destroy_obstacles=tracker.destroy_obstacles,
        )

    def choose_action(
        self,
        tracker: MatchStateTracker,
        obs: Any,
        *,
        budget_ms: float | None = None,
    ) -> SearchDecision:
        """Select the best legal action from Fog-of-War ``tracker`` and ``obs``."""
        t0 = time.perf_counter()

        opp_conf_idx = (
            coord_to_index(tracker.opp_confirmed_pos[0], tracker.opp_confirmed_pos[1])
            if tracker.opp_confirmed_pos is not None
            else -1
        )
        fallback = fast_safe_fallback(
            my_idx=tracker.my_idx,
            obstacles_bb=tracker.obstacles_bb,
            trails_bb=tracker.observed_trails_bb,
            opp_idx=opp_conf_idx,
            placed_bomb_idx=tracker.placed_pos_idx,
        )

        blk = blocked_mask(
            tracker.obstacles_bb,
            tracker.observed_trails_bb,
            opp_idx=opp_conf_idx,
            bomb_idx=tracker.placed_pos_idx,
        )
        legal_pairs = legal_move_pairs(tracker.my_idx, blk)
        if not legal_pairs:
            return SearchDecision(fallback, "NO_LEGAL_MOVES", LOSS_SCORE, (time.perf_counter() - t0) * 1000.0, "No moves")

        # Check safe bomb options only when holding bomb
        best_bomb_eval = None
        if obs.has_bomb and tracker.placed_pos_idx < 0:
            bomb_evals = score_bomb_placements(
                my_idx=tracker.my_idx,
                has_bomb=True,
                obstacles_bb=tracker.obstacles_bb,
                trails_bb=tracker.observed_trails_bb,
                opp_idx=opp_conf_idx,
                existing_bomb_idx=tracker.placed_pos_idx,
                destroy_obstacles=tracker.destroy_obstacles,
            )
            if bomb_evals and bomb_evals[0].is_safe:
                best_bomb_eval = bomb_evals[0]

        # 1. Forced move fast path (< 5 ms)
        if len(legal_pairs) == 1 and (best_bomb_eval is None or best_bomb_eval.score < 20.0):
            return SearchDecision(
                move_action(legal_pairs[0][0]),
                "FORCED_MOVE",
                0.0,
                (time.perf_counter() - t0) * 1000.0,
                "Single legal move",
            )

        hard_cap_ms = max(10.0, self.turn_timeout_ms - self.reserve_margin_ms)
        world = self._build_primary_world(tracker, obs)
        vor = analyze_voronoi_from_tracker(tracker)

        op_cfg = self.agent_config.opening
        om_cfg = self.agent_config.opponent_model
        st_cfg = self.agent_config.search

        opp_probs: dict[SimAction, float] | None = None
        opp_rollout_style: int | None = None
        opp_blend = om_cfg.blend_weight if self.enable_opponent_model else 0.0
        if self.enable_opponent_model and opp_blend > 0.0:
            prof = self.opponent_model.observe(tracker, obs)
            opp_probs = self.opponent_model.predict_opponent_actions(world)
            opp_rollout_style = _STYLE_TO_ROLLOUT.get(prof.dominant_style)

        opening_bias: dict[SimAction, float] | None = None
        if self.enable_opening and op_cfg.bias_scale > 0.0 and self.opening_engine.is_opening_phase(tracker, obs):
            op_rec = self.opening_engine.evaluate_opening(
                tracker,
                obs,
                opponent_model=(self.opponent_model if self.enable_opponent_model else None),
            )
            if op_rec.move_scores:
                mean_op = sum(op_rec.move_scores.values()) / len(op_rec.move_scores)
                b_cap = op_cfg.bias_cap
                opening_bias = {
                    a: max(-b_cap, min(b_cap, (sc - mean_op) * op_cfg.bias_scale))
                    for a, sc in op_rec.move_scores.items()
                }

        mr, mc = tracker.my_idx // BOARD_SIZE, tracker.my_idx % BOARD_SIZE
        opr, opc = world.opp_idx // BOARD_SIZE, world.opp_idx % BOARD_SIZE
        dist = max(abs(mr - opr), abs(mc - opc))
        in_blast_zone = tracker.placed_pos_idx >= 0 and bool(
            (1 << tracker.my_idx) & BLAST_MASKS[tracker.placed_pos_idx]
        )

        # Determine adaptive budget
        is_critical = (
            in_blast_zone
            or dist <= 2
            or len(legal_pairs) <= 2
            or bool(obs.has_bomb)
            or bool(obs.pickup and dist <= 3)
        )
        default_budget = self.critical_budget_ms if is_critical else self.ordinary_budget_ms
        eff_budget_ms = min(hard_cap_ms, budget_ms if budget_ms is not None else default_budget)

        # 2. Low remaining time -> fast 1-ply joint evaluation
        elapsed_so_far_ms = (time.perf_counter() - t0) * 1000.0
        rem_budget_ms = eff_budget_ms - elapsed_so_far_ms
        if rem_budget_ms <= 16.0:
            res_1ply = self.negamax.search(
                world,
                max_depth=1,
                budget_ms=max(10.0, rem_budget_ms),
                opp_action_probs=opp_probs,
                opening_bias=opening_bias,
                opp_model_blend=opp_blend,
            )
            chosen = res_1ply.action if self._is_legal_choice(res_1ply.action, legal_pairs, obs.has_bomb, tracker.placed_pos_idx) else fallback
            return SearchDecision(
                chosen,
                "HEURISTIC_FALLBACK",
                res_1ply.score,
                (time.perf_counter() - t0) * 1000.0,
                "Low-budget 1-ply joint eval",
            )

        # 3. Disconnected endgame -> exact/bounded longest-path solver
        if (
            not vor.connected
            and not obs.has_bomb
            and not tracker.opp_has_bomb_est
            and tracker.placed_pos_idx < 0
            and not obs.pickup
        ):
            eg = EndgameSolver.solve_disconnected_endgame(
                world, budget_ms=min(rem_budget_ms * 0.85, 350.0)
            )
            chosen = eg.action if self._is_legal_choice(eg.action, legal_pairs, obs.has_bomb, tracker.placed_pos_idx) else fallback
            return SearchDecision(
                chosen,
                "ENDGAME_DISCONNECTED",
                eg.score,
                (time.perf_counter() - t0) * 1000.0,
                f"{eg.status} len={eg.expected_length}",
            )

        # 4. High-certainty tactical endgame or immediate bomb danger / close duel
        opp_blk = blocked_mask(tracker.obstacles_bb, tracker.observed_trails_bb, opp_idx=tracker.my_idx, bomb_idx=tracker.placed_pos_idx)
        opp_mob = count_legal_moves(world.opp_idx, opp_blk)
        if (vor.my_reachable <= 14 or vor.opp_reachable <= 14) and tracker.opp_confirmed_pos is not None:
            eg_tac = EndgameSolver.solve_tactical_endgame(
                world, max_depth=5, budget_ms=min(rem_budget_ms * 0.85, 450.0)
            )
            if self._is_legal_choice(eg_tac.action, legal_pairs, obs.has_bomb, tracker.placed_pos_idx):
                return SearchDecision(
                    eg_tac.action,
                    "TACTICAL_ENDGAME",
                    eg_tac.score,
                    (time.perf_counter() - t0) * 1000.0,
                    f"{eg_tac.status} d={eg_tac.expected_length}",
                )

        if in_blast_zone or (dist <= 2 and tracker.opp_confirmed_pos is not None) or opp_mob <= 2:
            nm_res = self.negamax.search(
                world,
                max_depth=st_cfg.tactical_negamax_depth,
                budget_ms=min(rem_budget_ms * 0.9, 650.0),
                opp_action_probs=opp_probs,
                opening_bias=opening_bias,
                opp_model_blend=opp_blend,
            )
            chosen = nm_res.action
            if best_bomb_eval is not None and best_bomb_eval.opp_trapped_prob >= 0.95 and nm_res.score < 5000.0:
                chosen = bomb_action(best_bomb_eval.countdown)
            if not self._is_legal_choice(chosen, legal_pairs, obs.has_bomb, tracker.placed_pos_idx):
                chosen = fallback
            return SearchDecision(
                chosen,
                "TACTICAL_NEGAMAX",
                nm_res.score,
                (time.perf_counter() - t0) * 1000.0,
                f"d={nm_res.depth_reached} nodes={nm_res.nodes_searched}",
            )

        # 5. Normal interactive play
        # When opponent modeling is active and remaining budget is below adaptive cutoff,
        # allocate the full budget to Negamax rather than noisy short MCTS.
        if (self.enable_opening or self.enable_opponent_model) and rem_budget_ms < st_cfg.adaptive_cutoff_ms:
            nm_full = self.negamax.search(
                world,
                max_depth=st_cfg.tactical_negamax_depth,
                budget_ms=max(15.0, rem_budget_ms - 5.0),
                opp_action_probs=opp_probs,
                opening_bias=opening_bias,
                opp_model_blend=opp_blend,
            )
            chosen = nm_full.action if self._is_legal_choice(nm_full.action, legal_pairs, obs.has_bomb, tracker.placed_pos_idx) else fallback
            return SearchDecision(
                chosen,
                "ADAPTIVE_NEGAMAX",
                nm_full.score,
                (time.perf_counter() - t0) * 1000.0,
                f"d={nm_full.depth_reached} nodes={nm_full.nodes_searched}",
            )

        neg_budget = min(rem_budget_ms * st_cfg.negamax_time_share, 420.0)
        nm_screen = self.negamax.search(
            world,
            max_depth=st_cfg.negamax_screen_depth,
            budget_ms=neg_budget,
            opp_action_probs=opp_probs,
            opening_bias=opening_bias,
            opp_model_blend=opp_blend,
        )

        # Immediate winning trap / guaranteed bomb trap override
        if nm_screen.score >= 5000.0 and self._is_legal_choice(nm_screen.action, legal_pairs, obs.has_bomb, tracker.placed_pos_idx):
            return SearchDecision(
                nm_screen.action,
                "HYBRID_TACTICAL_WIN",
                nm_screen.score,
                (time.perf_counter() - t0) * 1000.0,
                f"d={nm_screen.depth_reached} forced win",
            )

        used_ms = (time.perf_counter() - t0) * 1000.0
        mcts_budget = max(12.0, eff_budget_ms - used_ms - 10.0)
        n_worlds = max(1, min(4, int(mcts_budget // 20)))
        worlds = sample_determinized_worlds(tracker, obs, num_worlds=n_worlds, rng=self.rng)
        sim_cap = max(80, min(st_cfg.mcts_max_simulations, int(mcts_budget * st_cfg.mcts_sim_multiplier)))
        mcts_res = self.mcts.search_worlds(
            worlds,
            max_simulations=sim_cap,
            budget_ms=mcts_budget,
            opp_action_probs=opp_probs,
            opp_rollout_style=opp_rollout_style,
        )

        # Combine Negamax tactical value with MCTS horizon estimate
        mcts_weight = st_cfg.mcts_blend_high if mcts_res.simulations >= 250 else st_cfg.mcts_blend_low
        nm_weight = 1.0 - mcts_weight
        best_act = nm_screen.action if self._is_legal_choice(nm_screen.action, legal_pairs, obs.has_bomb, tracker.placed_pos_idx) else mcts_res.action
        if mcts_res.action_values:
            non_losing = [
                a
                for a in mcts_res.action_values
                if nm_screen.action_scores.get(a, 0.0) > -4000.0
                and self._is_legal_choice(a, legal_pairs, obs.has_bomb, tracker.placed_pos_idx)
            ]
            if non_losing:
                best_act = max(
                    non_losing,
                    key=lambda a: (
                        nm_weight * math.tanh(nm_screen.action_scores.get(a, 0.0) / 120.0)
                        + mcts_weight * mcts_res.action_values[a]
                    ),
                )

        if not self._is_legal_choice(best_act, legal_pairs, obs.has_bomb, tracker.placed_pos_idx):
            best_act = fallback

        return SearchDecision(
            best_act,
            "HYBRID_NEGAMAX_MCTS",
            mcts_res.win_estimate,
            (time.perf_counter() - t0) * 1000.0,
            f"nm_d={nm_screen.depth_reached} mcts_sims={mcts_res.simulations} worlds={len(worlds)}",
        )

    @staticmethod
    def _is_legal_choice(
        action: SimAction,
        legal_pairs: list[tuple[Any, int]],
        has_bomb: bool,
        placed_pos_idx: int,
    ) -> bool:
        if action.kind == "MOVE":
            return any(d == action.dir for d, _ in legal_pairs)
        if action.kind == "BOMB":
            return bool(has_bomb and placed_pos_idx < 0 and action.cd in (2, 3, 4, 5) and len(legal_pairs) > 0)
        return False


class AdaptiveChallengerEngine(HybridSearchEngine):
    """Phase 6 Challenger combining OpeningEngine, OpponentModel, Negamax, MCTS & Endgame."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("enable_opening", True)
        kwargs.setdefault("enable_opponent_model", True)
        super().__init__(**kwargs)
