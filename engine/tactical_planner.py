"""Adaptive Game Phase detector and Simultaneous-Move Candidate Tactical Planner (Phase 12).

Determines OPENING / MIDGAME / ENDGAME strictly from board connectivity,
reachability, trail density, and tactical pressure (not merely fixed turn numbers).
Evaluates discrete strategic candidate actions using joint simultaneous resolution
and multi-action opponent probability distributions.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from engine.bitboard import BLAST_MASKS, BOARD_SIZE, FULL_BOARD_MASK, NEIGHBOR_MASKS, NUM_CELLS, coord_to_index
from engine.bomb_logic import find_escape_routes, flood_fill_bb
from engine.evaluation import LOSS_SCORE, WIN_SCORE, EvalWeights, fast_eval_bb
from engine.movegen import blocked_mask, count_legal_moves, legal_move_pairs
from engine.negamax import NegamaxSearch, SearchState, generate_candidate_actions, step_simultaneous_bb
from engine.strategic_bombs import (
    MultiBombThreatReport,
    StrategicBombCandidate,
    analyze_bomb_threats,
    evaluate_strategic_bomb_candidates,
)
from engine.territory import TerritoryIntelligence, analyze_territory_intelligence
from simulator.sim import SimAction, move_action

if TYPE_CHECKING:
    from simulator.match_state import MatchStateTracker


class GamePhase(str, Enum):
    OPENING = "OPENING"
    MIDGAME = "MIDGAME"
    ENDGAME = "ENDGAME"


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    """Simultaneous-action tactical assessment for one candidate action."""

    action: SimAction
    role: str
    survival_prob: float
    future_territory: float
    mobility_after: int
    opp_response_worst: float
    tactical_advantage: float
    expected_outcome: float


def detect_game_phase(
    tracker: MatchStateTracker,
    obs: Any,
    *,
    territory_intel: TerritoryIntelligence | None = None,
    endgame_reach_threshold: int = 16,
) -> tuple[GamePhase, str]:
    """Detect game phase from board topology, connectivity, and trail density."""
    if territory_intel is None:
        opp_mask = (
            (1 << coord_to_index(*tracker.opp_confirmed_pos))
            if tracker.opp_confirmed_pos is not None
            else tracker.opp_possible_mask
        )
        if opp_mask.bit_count() > 16:
            opp_mask = 1 << coord_to_index(*tracker.opp_last_known_pos)
        territory_intel = analyze_territory_intelligence(
            my_idx=tracker.my_idx,
            opp_mask=opp_mask,
            obstacles_bb=tracker.obstacles_bb,
            trails_bb=tracker.observed_trails_bb,
            placed_bomb_idx=tracker.placed_pos_idx,
            placed_turn=tracker.placed_turn,
            current_turn=int(obs.t),
            known_countdown=tracker.placed_cd,
            cell_weights=tracker.cell_confidence,
        )

    vor = territory_intel.voronoi
    trails_cnt = tracker.observed_trails_bb.bit_count()
    min_reach = min(vor.my_reachable, max(1, vor.opp_reachable)) if vor.opp_reachable > 0 else vor.my_reachable

    if not vor.connected or min_reach <= endgame_reach_threshold or (trails_cnt >= 28 and min_reach <= 24):
        return (
            GamePhase.ENDGAME,
            f"connected={vor.connected}, min_reach={min_reach}, trails={trails_cnt}",
        )
    if vor.connected and trails_cnt <= 12 and int(obs.t) <= 8 and tracker.placed_pos_idx < 0:
        return (
            GamePhase.OPENING,
            f"open connected board (trails={trails_cnt}, t={int(obs.t)})",
        )
    return (
        GamePhase.MIDGAME,
        f"interactive midgame (reach={vor.my_reachable}/{vor.opp_reachable}, trails={trails_cnt})",
    )


class TacticalPlanner:
    """Evaluates multi-role tactical candidates with simultaneous opponent responses."""

    def __init__(
        self,
        *,
        weights: EvalWeights,
        worst_mix: float = 0.30,
        lookahead_depth: int = 2,
    ) -> None:
        self.weights = weights
        self.worst_mix = min(0.85, max(0.10, float(worst_mix)))
        self.lookahead_depth = max(1, min(3, int(lookahead_depth)))
        self.negamax = NegamaxSearch(weights=weights)

    def evaluate_candidates(
        self,
        *,
        world: SearchState,
        tracker: MatchStateTracker,
        obs: Any,
        champion_action: SimAction,
        opp_probs: dict[SimAction, float] | None,
        territory_intel: TerritoryIntelligence,
        threats: MultiBombThreatReport,
        bomb_candidates: list[StrategicBombCandidate],
        extra_candidates: list[tuple[str, SimAction]] | None = None,
        budget_ms: float = 25.0,
    ) -> tuple[list[CandidateEvaluation], CandidateEvaluation]:
        """Score Champion action alongside up to 8 tactical candidate roles."""
        t0 = time.perf_counter()
        deadline = t0 + max(0.004, budget_ms / 1000.0)

        opp_idx = (
            coord_to_index(*tracker.opp_confirmed_pos)
            if tracker.opp_confirmed_pos is not None
            else -1
        )
        blk = blocked_mask(
            tracker.obstacles_bb,
            tracker.observed_trails_bb,
            opp_idx=opp_idx,
            bomb_idx=tracker.placed_pos_idx,
        )
        legal_pairs = legal_move_pairs(tracker.my_idx, blk)
        if not legal_pairs:
            ev = CandidateEvaluation(champion_action, "CHAMPION", 0.0, 0.0, 0, LOSS_SCORE, LOSS_SCORE, LOSS_SCORE)
            return [ev], ev

        # Collect distinct (action -> best role label) across all tactical roles
        role_by_action: dict[SimAction, str] = {}

        def _register(act: SimAction, role: str) -> None:
            if not self._is_legal(act, legal_pairs, obs.has_bomb, tracker.placed_pos_idx):
                return
            if act not in role_by_action:
                role_by_action[act] = role

        _register(champion_action, "CHAMPION")

        if extra_candidates:
            for r_lbl, act in extra_candidates:
                _register(act, r_lbl)

        # Role heuristics: defensive high-exit move, territory expansion move, escape move, comeback move
        my_bit = 1 << tracker.my_idx
        danger_bb = threats.danger_now_bb | threats.danger_next_bb
        opp_mask = (1 << opp_idx) if opp_idx >= 0 else tracker.opp_possible_mask
        if opp_mask.bit_count() > 16:
            opp_mask = 1 << coord_to_index(*tracker.opp_last_known_pos)

        best_def: tuple[float, SimAction] | None = None
        best_terr: tuple[float, SimAction] | None = None
        best_esc: tuple[float, SimAction] | None = None
        best_trap: tuple[float, SimAction] | None = None

        for d, dest_idx in legal_pairs:
            act = move_action(d)
            post_trails = tracker.observed_trails_bb | my_bit
            post_blk = blocked_mask(tracker.obstacles_bb, post_trails, opp_idx=opp_idx, bomb_idx=tracker.placed_pos_idx)
            onward = count_legal_moves(dest_idx, post_blk)
            in_danger = bool((1 << dest_idx) & danger_bb)
            reach_local = flood_fill_bb(dest_idx, post_blk, max_steps=4).bit_count()

            def_score = onward * 4.0 + reach_local * 0.4 - (120.0 if in_danger else 0.0)
            if best_def is None or def_score > best_def[0]:
                best_def = (def_score, act)

            ti = analyze_territory_intelligence(
                my_idx=dest_idx,
                opp_mask=opp_mask,
                obstacles_bb=tracker.obstacles_bb,
                trails_bb=post_trails,
                placed_bomb_idx=tracker.placed_pos_idx,
                placed_turn=tracker.placed_turn,
                current_turn=int(obs.t) + 1,
                known_countdown=tracker.placed_cd,
            )
            terr_score = ti.voronoi.territory_advantage * 3.0 + ti.future_expansion_score - (100.0 if in_danger else 0.0)
            if best_terr is None or terr_score > best_terr[0]:
                best_terr = (terr_score, act)

            esc_score = (0.0 if in_danger else 60.0) + onward * 5.0 + ti.safe_moves_count * 4.0
            if best_esc is None or esc_score > best_esc[0]:
                best_esc = (esc_score, act)

            if opp_idx >= 0:
                d_opp = max(abs(dest_idx // BOARD_SIZE - opp_idx // BOARD_SIZE), abs(dest_idx % BOARD_SIZE - opp_idx % BOARD_SIZE))
                trap_score = (4 - d_opp) * 6.0 - ti.voronoi.opp_reachable * 2.0 + onward * 2.0 - (120.0 if in_danger else 0.0)
                if best_trap is None or trap_score > best_trap[0]:
                    best_trap = (trap_score, act)

        if best_def:
            _register(best_def[1], "DEFENSIVE")
        if best_terr:
            _register(best_terr[1], "TERRITORY_EXPANSION")
        if best_esc:
            _register(best_esc[1], "EMERGENCY_ESCAPE")
        if best_trap:
            _register(best_trap[1], "OPPONENT_TRAPPING")

        # Strategic / terrain-clearing bomb candidates (top 2 safe bombs + optional last resort)
        for bc in bomb_candidates[:2]:
            role_lbl = (
                "TERRAIN_CLEARING"
                if bc.category in ("TERRAIN_CLEARING", "ESCAPE_CREATION")
                else ("OPPONENT_TRAPPING" if bc.category == "OPPONENT_TRAPPING" else "STRATEGIC_BOMB")
            )
            _register(bc.action, role_lbl)

        # Evaluate each registered candidate jointly against multi-action opponent replies
        opp_actions = generate_candidate_actions(world, for_opponent=True, include_bombs=True)
        if not opp_actions:
            champ_ev = CandidateEvaluation(champion_action, "CHAMPION", 1.0, 40.0, len(legal_pairs), WIN_SCORE, WIN_SCORE, WIN_SCORE)
            return [champ_ev], champ_ev

        # Also get quick depth-2 Negamax matrix scores when budget suffices for positional accuracy
        nm_scores: dict[SimAction, float] = {}
        rem_ms = (deadline - time.perf_counter()) * 1000.0
        if rem_ms >= 6.0:
            nm_res = self.negamax.search(
                world,
                max_depth=self.lookahead_depth,
                budget_ms=max(4.0, rem_ms * 0.55),
                opp_action_probs=opp_probs,
            )
            nm_scores = nm_res.action_scores

        fallback_p = 1.0 / len(opp_actions)
        evals: list[CandidateEvaluation] = []
        champ_eval: CandidateEvaluation | None = None

        # Precompute lookup for strategic bomb bonuses
        bomb_bonus_by_act = {bc.action: bc for bc in bomb_candidates}

        for act, role in role_by_action.items():
            surv_mass = 0.0
            total_w = 0.0
            weighted_val = 0.0
            worst_val = math.inf
            terr_acc = 0.0
            mob_min = 8

            for opp_act in opp_actions:
                p = opp_probs.get(opp_act, fallback_p) if opp_probs else fallback_p
                child, outcome = step_simultaneous_bb(world, act, opp_act)
                if outcome == 1:
                    val = WIN_SCORE - world.turn
                    alive = 1.0
                    terr_here = 40.0
                    mob_here = 8
                elif outcome == -1:
                    val = LOSS_SCORE + world.turn
                    alive = 0.0
                    terr_here = -40.0
                    mob_here = 0
                elif outcome == 0:
                    val = -150.0  # Discourage needless draws when winning/playing normal
                    alive = 0.5
                    terr_here = 0.0
                    mob_here = 1
                else:
                    val = fast_eval_bb(
                        my_idx=child.my_idx,
                        opp_idx=child.opp_idx,
                        obstacles_bb=child.obstacles_bb,
                        trails_bb=child.trails_bb,
                        has_bomb_my=child.has_bomb_my,
                        has_bomb_opp=child.has_bomb_opp,
                        pickup_active=child.pickup_active,
                        placed_bomb_idx=child.placed_idx,
                        placed_turn=child.placed_pt,
                        current_turn=child.turn,
                        known_countdown=child.placed_cd if child.placed_cd >= 0 else None,
                        weights=self.weights,
                    )
                    # Verify bomb escape if we just placed a bomb!
                    alive = 1.0
                    if act.kind == "BOMB" and act.cd is not None:
                        esc = find_escape_routes(
                            start_idx=child.my_idx,
                            bomb_idx=child.my_idx,
                            countdown=int(act.cd),
                            obstacles_bb=child.obstacles_bb,
                            trails_bb=child.trails_bb,
                            opp_idx=child.opp_idx,
                            destroy_obstacles=child.destroy_obstacles,
                        )
                        if not esc.can_escape:
                            alive = 0.0
                            val = min(val, LOSS_SCORE * 0.5)
                    c_blk = blocked_mask(child.obstacles_bb, child.trails_bb, opp_idx=child.opp_idx, bomb_idx=child.placed_idx)
                    mob_here = count_legal_moves(child.my_idx, c_blk)
                    if mob_here == 0:
                        alive = 0.0
                        val = LOSS_SCORE + child.turn
                    terr_here = float(val) * 0.05

                surv_mass += p * alive
                weighted_val += p * val
                total_w += p
                if val < worst_val:
                    worst_val = val
                terr_acc += p * terr_here
                if mob_here < mob_min:
                    mob_min = mob_here

            exp_v = (weighted_val / total_w) if total_w > 0 else worst_val
            surv_prob = (surv_mass / total_w) if total_w > 0 else 0.0

            # Blend simultaneous 1-ply joint evaluation with depth-2/3 Negamax tactical score when available
            joint_blend = self.worst_mix * worst_val + (1.0 - self.worst_mix) * exp_v
            if act in nm_scores:
                blended = 0.55 * nm_scores[act] + 0.45 * joint_blend
            else:
                blended = joint_blend

            # Add strategic bomb terrain-opening / trapping horizon upside not visible in 2-ply eval before detonation
            tact_bonus = 0.0
            if act in bomb_bonus_by_act:
                bc = bomb_bonus_by_act[act]
                if bc.terrain_plan is not None and bc.terrain_plan.is_viable:
                    tact_bonus += bc.terrain_plan.newly_accessible_cells * 6.5
                if bc.opp_trapped_prob >= 0.75:
                    tact_bonus += bc.opp_trapped_prob * 85.0
                elif bc.predictive_hit_prob >= 0.65:
                    tact_bonus += bc.predictive_hit_prob * 40.0

            final_expected = blended + tact_bonus
            ev = CandidateEvaluation(
                action=act,
                role=role,
                survival_prob=surv_prob,
                future_territory=terr_acc,
                mobility_after=mob_min,
                opp_response_worst=worst_val,
                tactical_advantage=tact_bonus,
                expected_outcome=final_expected,
            )
            evals.append(ev)
            if act == champion_action:
                champ_eval = ev

        assert champ_eval is not None
        evals.sort(key=lambda e: e.expected_outcome, reverse=True)
        return evals, champ_eval

    @staticmethod
    def _is_legal(act: SimAction, legal_pairs: list[tuple[Any, int]], has_bomb: bool, placed_idx: int) -> bool:
        if act.kind == "MOVE":
            return any(d == act.dir for d, _ in legal_pairs)
        if act.kind == "BOMB":
            return bool(has_bomb and placed_idx < 0 and act.cd in (2, 3, 4, 5) and len(legal_pairs) > 0)
        return False
