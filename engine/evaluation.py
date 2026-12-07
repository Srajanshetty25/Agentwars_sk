"""Multi-component strategic state evaluation for AgentWars.

Provides both:
1. ``evaluate_board_state`` — full component-decomposed evaluation with ``EvalBreakdown``
   (mobility, territory, safety, escape routes, centre control, bomb opportunity,
   trap potential, opponent pressure, survival).
2. ``fast_eval_bb`` — streamlined scalar evaluation for deep search leaves.
3. ``evaluate_tracker_state`` — Fog-of-War aware root evaluation from ``MatchStateTracker``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from engine.bitboard import (
    BLAST_MASKS,
    BOARD_SIZE,
    CENTRE_BIT,
    CENTRE_INDEX,
    FULL_BOARD_MASK,
    NEIGHBOR_MASKS,
    NUM_CELLS,
)
from engine.bomb_logic import min_distance_bb, possible_countdowns
from engine.movegen import blocked_mask, count_legal_moves, has_legal_move, legal_neighbor_indices
from engine.territory import VoronoiResult, analyze_voronoi_bb, analyze_voronoi_from_tracker

if TYPE_CHECKING:
    from simulator.match_state import MatchStateTracker

WIN_SCORE: float = 10_000.0
LOSS_SCORE: float = -10_000.0


@dataclass(frozen=True, slots=True)
class EvalWeights:
    """Configurable strategic evaluation weights (balanced, non-extreme scale)."""

    territory: float = 10.0
    reachable: float = 3.5
    mobility: float = 4.0
    two_ply_mobility: float = 0.9
    dead_end_penalty: float = 18.0
    bomb_danger_penalty: float = 180.0
    escape_route_bonus: float = 6.0
    centre_pickup_bonus: float = 14.0
    bomb_hold_bonus: float = 32.0
    trap_potential: float = 18.0
    opponent_pressure: float = 2.0
    survival_margin: float = 12.0


DEFAULT_WEIGHTS = EvalWeights()


@dataclass(frozen=True, slots=True)
class EvalBreakdown:
    """Decomposed evaluation components for explainability and tuning."""

    total: float
    mobility: float
    territory: float
    safety: float
    escape_routes: float
    centre_control: float
    bomb_opportunity: float
    trap_potential: float
    opponent_pressure: float
    survival: float
    voronoi: VoronoiResult


def _chebyshev_idx(a: int, b: int) -> int:
    ar, ac = a // BOARD_SIZE, a % BOARD_SIZE
    br, bc = b // BOARD_SIZE, b % BOARD_SIZE
    return max(abs(ar - br), abs(ac - bc))


def fast_eval_bb(
    *,
    my_idx: int,
    opp_idx: int,
    obstacles_bb: int,
    trails_bb: int,
    has_bomb_my: bool = False,
    has_bomb_opp: bool = False,
    pickup_active: bool = False,
    placed_bomb_idx: int = -1,
    placed_turn: int = -1,
    current_turn: int = 0,
    known_countdown: int | None = None,
    weights: EvalWeights = DEFAULT_WEIGHTS,
) -> float:
    """Fast scalar evaluation for Negamax / MCTS leaves (zero heavy breakdown objects)."""
    blk_my = blocked_mask(obstacles_bb, trails_bb, opp_idx=opp_idx, bomb_idx=placed_bomb_idx)
    my_legal_mask = NEIGHBOR_MASKS[my_idx] & ~blk_my
    my_mob = my_legal_mask.bit_count()

    has_opp = 0 <= opp_idx < NUM_CELLS
    if has_opp:
        blk_opp = blocked_mask(obstacles_bb, trails_bb, opp_idx=my_idx, bomb_idx=placed_bomb_idx)
        opp_mob = (NEIGHBOR_MASKS[opp_idx] & ~blk_opp).bit_count()
        if my_mob == 0 and opp_mob == 0:
            return 0.0
        if my_mob == 0:
            return LOSS_SCORE + current_turn
        if opp_mob == 0:
            return WIN_SCORE - current_turn
    else:
        opp_mob = 0
        if my_mob == 0:
            return LOSS_SCORE + current_turn

    opp_mask = (1 << opp_idx) if has_opp else 0
    vor = analyze_voronoi_bb(
        my_idx=my_idx,
        opp_mask=opp_mask,
        obstacles_bb=obstacles_bb,
        trails_bb=trails_bb,
        placed_bomb_idx=placed_bomb_idx,
        placed_turn=placed_turn,
        current_turn=current_turn,
        known_countdown=known_countdown,
    )

    # Disconnected endgame: survival depends purely on reachable territory size
    if has_opp and not vor.connected and not has_bomb_my and not has_bomb_opp and placed_bomb_idx < 0:
        reach_diff = vor.my_reachable - vor.opp_reachable
        return (
            reach_diff * (weights.territory + weights.reachable)
            + (my_mob - opp_mob) * weights.mobility
        )

    score = (
        vor.territory_advantage * weights.territory
        + (vor.my_reachable - vor.opp_reachable) * weights.reachable
        + (my_mob - opp_mob) * weights.mobility
    )

    # Dead-end & low-mobility penalty
    if my_mob == 1:
        score -= weights.dead_end_penalty
    if has_opp and opp_mob == 1:
        score += weights.trap_potential

    # Bomb danger evaluation
    if 0 <= placed_bomb_idx < NUM_CELLS and placed_turn >= 0:
        blast_bb = BLAST_MASKS[placed_bomb_idx]
        if known_countdown is not None:
            rem = (placed_turn + known_countdown) - current_turn
            danger_prob = 1.0 if rem == 0 else (0.55 if rem == 1 else 0.15)
        else:
            cds = possible_countdowns(placed_turn, current_turn)
            rem_list = [(placed_turn + cd) - current_turn for cd in cds]
            if 0 in rem_list:
                danger_prob = 1.0 / max(1, len(rem_list))
            elif 1 in rem_list:
                danger_prob = 0.5 / max(1, len(rem_list))
            else:
                danger_prob = 0.15
        if (1 << my_idx) & blast_bb:
            score -= weights.bomb_danger_penalty * danger_prob
        if has_opp and ((1 << opp_idx) & blast_bb):
            score += weights.bomb_danger_penalty * 0.7 * danger_prob

    # Bomb ownership & centre pickup race
    if has_bomb_my:
        # Bomb is extra valuable when behind in territory (wall-break potential)
        deficit_bonus = 15.0 if vor.territory_advantage < -4 else 0.0
        score += weights.bomb_hold_bonus + deficit_bonus
    if has_bomb_opp:
        score -= weights.bomb_hold_bonus

    if pickup_active and not has_bomb_my and not has_bomb_opp:
        d_my = min_distance_bb(my_idx, CENTRE_BIT, blk_my, max_steps=12)
        if d_my >= 0:
            score += max(0.0, (6 - d_my) * (weights.centre_pickup_bonus / 6.0))
        if has_opp:
            d_opp = min_distance_bb(opp_idx, CENTRE_BIT, blk_opp, max_steps=12)
            if d_opp >= 0:
                score -= max(0.0, (6 - d_opp) * (weights.centre_pickup_bonus / 6.0))

    return score


def evaluate_board_state(
    *,
    my_idx: int,
    opp_idx: int,
    obstacles_bb: int,
    trails_bb: int,
    has_bomb_my: bool = False,
    has_bomb_opp: bool = False,
    pickup_active: bool = False,
    placed_bomb_idx: int = -1,
    placed_turn: int = -1,
    current_turn: int = 0,
    known_countdown: int | None = None,
    voronoi: VoronoiResult | None = None,
    weights: EvalWeights = DEFAULT_WEIGHTS,
) -> EvalBreakdown:
    """Full decomposed strategic evaluation of a concrete board state."""
    blk_my = blocked_mask(obstacles_bb, trails_bb, opp_idx=opp_idx, bomb_idx=placed_bomb_idx)
    my_neighbors = legal_neighbor_indices(my_idx, blk_my)
    my_mob = len(my_neighbors)

    has_opp = 0 <= opp_idx < NUM_CELLS
    if has_opp:
        blk_opp = blocked_mask(obstacles_bb, trails_bb, opp_idx=my_idx, bomb_idx=placed_bomb_idx)
        opp_mob = count_legal_moves(opp_idx, blk_opp)
    else:
        blk_opp = blk_my
        opp_mob = 0

    vor = (
        voronoi
        if voronoi is not None
        else analyze_voronoi_bb(
            my_idx=my_idx,
            opp_mask=(1 << opp_idx) if has_opp else 0,
            obstacles_bb=obstacles_bb,
            trails_bb=trails_bb,
            placed_bomb_idx=placed_bomb_idx,
            placed_turn=placed_turn,
            current_turn=current_turn,
            known_countdown=known_countdown,
        )
    )

    # Terminal checks
    if my_mob == 0 and has_opp and opp_mob == 0:
        return EvalBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, vor)
    if my_mob == 0:
        return EvalBreakdown(
            LOSS_SCORE + current_turn, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, LOSS_SCORE, vor
        )
    if has_opp and opp_mob == 0:
        return EvalBreakdown(
            WIN_SCORE - current_turn, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, WIN_SCORE, vor
        )

    # 1. Mobility (1-ply + 2-ply onward moves)
    my_bit = 1 << my_idx
    my_2ply = sum(count_legal_moves(n, blk_my | my_bit) for n in my_neighbors)
    mobility_comp = (my_mob - opp_mob) * weights.mobility + my_2ply * weights.two_ply_mobility
    if my_mob == 1:
        mobility_comp -= weights.dead_end_penalty

    # 2. Territory
    territory_comp = (
        vor.weighted_advantage * weights.territory
        + (vor.my_reachable - vor.opp_reachable) * weights.reachable
    )

    # 3. Safety & 4. Escape routes around active placed bomb
    safety_comp = 0.0
    escape_comp = 0.0
    if 0 <= placed_bomb_idx < NUM_CELLS and placed_turn >= 0:
        blast_bb = BLAST_MASKS[placed_bomb_idx]
        if known_countdown is not None:
            rem = (placed_turn + known_countdown) - current_turn
            risk = 1.0 if rem == 0 else (0.55 if rem == 1 else 0.2)
            steps_left = max(1, rem + 1)
        else:
            cds = possible_countdowns(placed_turn, current_turn)
            rem_list = [(placed_turn + cd) - current_turn for cd in cds]
            risk = (1.0 / max(1, len(rem_list))) if (0 in rem_list) else 0.4
            steps_left = max(1, min(rem_list) + 1) if rem_list else 1

        if (1 << my_idx) & blast_bb:
            safety_comp -= weights.bomb_danger_penalty * risk
            # Check distance to closest safe tile outside blast_bb
            safe_targets = (~blast_bb) & (~blk_my) & FULL_BOARD_MASK
            d_esc = min_distance_bb(my_idx, safe_targets, blk_my, max_steps=steps_left)
            if d_esc < 0 or d_esc > steps_left:
                safety_comp -= weights.bomb_danger_penalty * 2.0
            else:
                escape_comp += max(0, steps_left - d_esc + 1) * weights.escape_route_bonus
        else:
            safe_neighbors = sum(1 for n in my_neighbors if not ((1 << n) & blast_bb))
            escape_comp += min(safe_neighbors, 4) * (weights.escape_route_bonus * 0.5)
    else:
        # General non-corridor escape options
        non_dead_neighbors = sum(
            1 for n in my_neighbors if count_legal_moves(n, blk_my | my_bit) > 0
        )
        escape_comp += min(non_dead_neighbors, 4) * (weights.escape_route_bonus * 0.5)

    # 5. Centre control (pickup active or pre-spawn window Turns 1..12)
    centre_comp = 0.0
    if pickup_active and not has_bomb_my and not has_bomb_opp:
        d_my = min_distance_bb(my_idx, CENTRE_BIT, blk_my, max_steps=12)
        if d_my >= 0:
            centre_comp += max(0.0, (6 - d_my) * (weights.centre_pickup_bonus / 6.0))
        if has_opp:
            d_opp = min_distance_bb(opp_idx, CENTRE_BIT, blk_opp, max_steps=12)
            if d_opp >= 0:
                centre_comp -= max(0.0, (6 - d_opp) * (weights.centre_pickup_bonus / 6.0))
    elif current_turn <= 12 and not has_bomb_my and not has_bomb_opp and placed_bomb_idx < 0:
        d_my = min_distance_bb(my_idx, CENTRE_BIT, blk_my, max_steps=8)
        if d_my >= 0:
            centre_comp += max(0.0, (4 - d_my) * 1.2)

    # 6. Bomb opportunity
    bomb_comp = 0.0
    if has_bomb_my:
        deficit_bonus = 18.0 if vor.territory_advantage < -3 else 0.0
        bomb_comp += weights.bomb_hold_bonus + deficit_bonus
    if has_bomb_opp:
        bomb_comp -= weights.bomb_hold_bonus

    # 7. Trap potential
    trap_comp = 0.0
    if has_opp:
        if opp_mob == 1:
            trap_comp += weights.trap_potential
        elif opp_mob == 2:
            trap_comp += weights.trap_potential * 0.35
        if 0 <= placed_bomb_idx < NUM_CELLS and ((1 << opp_idx) & BLAST_MASKS[placed_bomb_idx]):
            trap_comp += weights.trap_potential

    # 8. Opponent pressure
    pressure_comp = 0.0
    if has_opp:
        dist = _chebyshev_idx(my_idx, opp_idx)
        if vor.territory_advantage >= 0:
            # When ahead or even, stay close enough to contest space without reckless collision
            pressure_comp += max(0.0, (5 - dist)) * (weights.opponent_pressure * 0.5)
        elif dist <= 2:
            # When behind in territory, avoid cramped close-range traps unless holding bomb
            pressure_comp -= (3 - dist) * weights.opponent_pressure * (0.2 if has_bomb_my else 1.0)

    # 9. Survival margin
    survival_comp = 0.0
    if vor.my_reachable <= 3:
        survival_comp -= weights.survival_margin * (4 - vor.my_reachable)
    elif has_opp and not vor.connected:
        survival_comp += (vor.my_reachable - vor.opp_reachable) * (weights.survival_margin * 0.5)

    total = (
        mobility_comp
        + territory_comp
        + safety_comp
        + escape_comp
        + centre_comp
        + bomb_comp
        + trap_comp
        + pressure_comp
        + survival_comp
    )
    return EvalBreakdown(
        total=total,
        mobility=mobility_comp,
        territory=territory_comp,
        safety=safety_comp,
        escape_routes=escape_comp,
        centre_control=centre_comp,
        bomb_opportunity=bomb_comp,
        trap_potential=trap_comp,
        opponent_pressure=pressure_comp,
        survival=survival_comp,
        voronoi=vor,
    )


def evaluate_tracker_state(
    tracker: MatchStateTracker,
    *,
    has_bomb_my: bool,
    pickup_active: bool,
    weights: EvalWeights = DEFAULT_WEIGHTS,
    opening_bonus: float = 0.0,
    opponent_risk_penalty: float = 0.0,
) -> EvalBreakdown:
    """Evaluate current state from ``MatchStateTracker`` respecting Fog of War."""
    vor = analyze_voronoi_from_tracker(tracker)
    opp_idx = (
        tracker.opp_confirmed_pos[0] * BOARD_SIZE + tracker.opp_confirmed_pos[1]
        if tracker.opp_confirmed_pos is not None
        else -1
    )
    bd = evaluate_board_state(
        my_idx=tracker.my_idx,
        opp_idx=opp_idx,
        obstacles_bb=tracker.obstacles_bb,
        trails_bb=tracker.observed_trails_bb,
        has_bomb_my=has_bomb_my,
        has_bomb_opp=tracker.opp_has_bomb_est,
        pickup_active=pickup_active,
        placed_bomb_idx=tracker.placed_pos_idx,
        placed_turn=tracker.placed_turn,
        current_turn=tracker.turn,
        known_countdown=tracker.placed_cd,
        voronoi=vor,
        weights=weights,
    )
    if opening_bonus == 0.0 and opponent_risk_penalty == 0.0:
        return bd
    return EvalBreakdown(
        total=bd.total + opening_bonus - opponent_risk_penalty,
        mobility=bd.mobility,
        territory=bd.territory,
        safety=bd.safety - opponent_risk_penalty,
        escape_routes=bd.escape_routes,
        centre_control=bd.centre_control + opening_bonus,
        bomb_opportunity=bd.bomb_opportunity,
        trap_potential=bd.trap_potential,
        opponent_pressure=bd.opponent_pressure,
        survival=bd.survival,
        voronoi=bd.voronoi,
    )
