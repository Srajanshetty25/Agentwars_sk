"""Adaptive Opening Strategy Engine for AgentWars (early-game turns 1..6).

Evaluates board-dependent opening choices without hardcoded chess sequences or
hidden-state access. Supports five distinct opening styles:
- BALANCED: safe expansion, mobility, Voronoi territory, central flexibility.
- AGGRESSIVE_TERRITORY: pushes into contested/central seam for space dominance.
- DEFENSIVE_SURVIVAL: maximizes 2-ply mobility, escape routes, and distance.
- CENTRE_ORIENTED: positions 1-2 steps from (4, 4) for the Turn 3..12 bomb pickup.
- OPPONENT_PRESSURE: applies directional pressure when holding mobility advantage.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from engine.bitboard import BOARD_SIZE, CENTRE_BIT, CENTRE_INDEX, NEIGHBOR_MASKS, NUM_CELLS
from engine.bomb_logic import flood_fill_bb, min_distance_bb
from engine.movegen import blocked_mask, count_legal_moves, legal_move_pairs
from engine.territory import analyze_voronoi_bb
from simulator.sim import SimAction, move_action

if TYPE_CHECKING:
    from engine.opponent_model import OpponentModel
    from simulator.match_state import MatchStateTracker


class OpeningStyle(str, Enum):
    BALANCED = "BALANCED"
    AGGRESSIVE_TERRITORY = "AGGRESSIVE_TERRITORY"
    DEFENSIVE_SURVIVAL = "DEFENSIVE_SURVIVAL"
    CENTRE_ORIENTED = "CENTRE_ORIENTED"
    OPPONENT_PRESSURE = "OPPONENT_PRESSURE"


@dataclass(frozen=True, slots=True)
class OpeningMoveBreakdown:
    """Component-level evaluation of one opening move candidate."""

    action: SimAction
    total_score: float
    safe_exits: int
    future_mobility: int
    territory_potential: float
    centre_access: float
    bomb_bonus: float
    opponent_proximity_score: float
    dead_end_penalty: float
    collision_risk_penalty: float


@dataclass(frozen=True, slots=True)
class OpeningRecommendation:
    """Recommended opening action, chosen style, and all legal move scores."""

    action: SimAction
    style: OpeningStyle
    score: float
    move_scores: dict[SimAction, float]
    breakdowns: tuple[OpeningMoveBreakdown, ...]
    is_opening_phase: bool


def _chebyshev(a: int, b: int) -> int:
    return max(abs(a // BOARD_SIZE - b // BOARD_SIZE), abs(a % BOARD_SIZE - b % BOARD_SIZE))


def select_opening_style(
    tracker: MatchStateTracker,
    obs: Any,
    opponent_model: OpponentModel | None = None,
    forced_style: OpeningStyle | None = None,
) -> OpeningStyle:
    """Choose an opening style dynamically from current observations and opponent model."""
    if forced_style is not None:
        return forced_style

    t = int(obs.t)
    my_idx = tracker.my_idx
    opp_idx = (
        tracker.opp_confirmed_pos[0] * BOARD_SIZE + tracker.opp_confirmed_pos[1]
        if tracker.opp_confirmed_pos is not None
        else -1
    )
    blk = blocked_mask(tracker.obstacles_bb, tracker.observed_trails_bb, opp_idx=opp_idx, bomb_idx=tracker.placed_pos_idx)
    my_mob = count_legal_moves(my_idx, blk)

    # Low immediate mobility or obstacle-pinched start -> prioritize survival & space
    if my_mob <= 3:
        return OpeningStyle.DEFENSIVE_SURVIVAL

    # Active bomb pickup or bomb-spawn window -> prioritize centre access
    if obs.pickup or (3 <= t <= 10 and not obs.has_bomb and not tracker.opp_has_bomb_est):
        d_centre = _chebyshev(my_idx, CENTRE_INDEX)
        if d_centre <= 2:
            return OpeningStyle.CENTRE_ORIENTED

    if opponent_model is not None:
        top_style, conf = opponent_model.dominant_style()
        if conf >= 0.30:
            if top_style.value in ("DEFENSIVE", "BOMB_FOCUSED"):
                return OpeningStyle.CENTRE_ORIENTED if t >= 2 else OpeningStyle.AGGRESSIVE_TERRITORY
            if top_style.value == "AGGRESSIVE":
                return OpeningStyle.BALANCED
            if top_style.value == "TERRITORIAL":
                return OpeningStyle.OPPONENT_PRESSURE

    return OpeningStyle.AGGRESSIVE_TERRITORY if t <= 2 else OpeningStyle.BALANCED


class OpeningEngine:
    """Board-aware early-game opening evaluator respecting Fog of War."""

    def __init__(
        self,
        max_opening_turn: int = 6,
        *,
        terr_mult: float = 1.0,
        mob_mult: float = 1.0,
        centre_mult: float = 1.0,
        pressure_mult: float = 1.0,
    ) -> None:
        self.max_opening_turn = max_opening_turn
        self.terr_mult = float(terr_mult)
        self.mob_mult = float(mob_mult)
        self.centre_mult = float(centre_mult)
        self.pressure_mult = float(pressure_mult)

    def is_opening_phase(self, tracker: MatchStateTracker, obs: Any) -> bool:
        """Return True during the early opening window when no active blast threatens."""
        if int(obs.t) > self.max_opening_turn:
            return False
        if tracker.placed_pos_idx >= 0:
            return False
        return True

    def evaluate_opening(
        self,
        tracker: MatchStateTracker,
        obs: Any,
        *,
        opponent_model: OpponentModel | None = None,
        style: OpeningStyle | None = None,
    ) -> OpeningRecommendation:
        """Evaluate all legal opening moves using only observable ``tracker`` & ``obs``."""
        chosen_style = select_opening_style(tracker, obs, opponent_model, forced_style=style)
        my_idx = tracker.my_idx
        opp_idx = (
            tracker.opp_confirmed_pos[0] * BOARD_SIZE + tracker.opp_confirmed_pos[1]
            if tracker.opp_confirmed_pos is not None
            else -1
        )
        blk = blocked_mask(
            tracker.obstacles_bb,
            tracker.observed_trails_bb,
            opp_idx=opp_idx,
            bomb_idx=tracker.placed_pos_idx,
        )
        legal_pairs = legal_move_pairs(my_idx, blk)
        if not legal_pairs:
            fallback = move_action("N")
            return OpeningRecommendation(fallback, chosen_style, -10_000.0, {}, (), False)

        my_bit = 1 << my_idx
        opp_mask = tracker.opp_possible_mask
        t = int(obs.t)

        # Style weight multipliers modulated by configured opening multipliers
        w_terr = 1.0
        w_mob = 1.0
        w_centre = 1.0
        w_press = 0.0
        w_coll_pen = 1.0
        if chosen_style == OpeningStyle.AGGRESSIVE_TERRITORY:
            w_terr, w_mob, w_centre, w_press = 1.45, 0.95, 1.05, 0.8
        elif chosen_style == OpeningStyle.DEFENSIVE_SURVIVAL:
            w_terr, w_mob, w_centre, w_press, w_coll_pen = 0.85, 1.65, 0.55, -0.9, 1.8
        elif chosen_style == OpeningStyle.CENTRE_ORIENTED:
            w_terr, w_mob, w_centre, w_press = 1.0, 1.0, 1.9, 0.2
        elif chosen_style == OpeningStyle.OPPONENT_PRESSURE:
            w_terr, w_mob, w_centre, w_press, w_coll_pen = 1.25, 1.0, 1.1, 1.4, 0.9
        w_terr *= self.terr_mult
        w_mob *= self.mob_mult
        w_centre *= self.centre_mult
        w_press *= self.pressure_mult

        breakdowns: list[OpeningMoveBreakdown] = []
        move_scores: dict[SimAction, float] = {}

        # Cells opponent could simultaneously step onto this turn
        opp_next_mask = 0
        if opp_idx >= 0:
            opp_blk = blocked_mask(tracker.obstacles_bb, tracker.observed_trails_bb, opp_idx=my_idx, bomb_idx=tracker.placed_pos_idx)
            opp_next_mask = NEIGHBOR_MASKS[opp_idx] & ~opp_blk
        elif opp_mask:
            # Conservative: only flag contested cells if opponent has narrow possibility mask
            if opp_mask.bit_count() <= 4:
                tmp = opp_mask
                while tmp:
                    lsb = tmp & -tmp
                    oi = lsb.bit_length() - 1
                    opp_next_mask |= NEIGHBOR_MASKS[oi]
                    tmp ^= lsb

        for d, dest_idx in legal_pairs:
            act = move_action(d)
            post_trails = tracker.observed_trails_bb | my_bit
            post_blk = blocked_mask(
                tracker.obstacles_bb,
                post_trails,
                opp_idx=opp_idx,
                bomb_idx=tracker.placed_pos_idx,
            )

            # 1. Safe exits from destination
            safe_exits = count_legal_moves(dest_idx, post_blk)

            # 2. 2-ply future mobility & 3-step local expansion
            dest_nbr_mask = NEIGHBOR_MASKS[dest_idx] & ~post_blk
            future_mob = 0
            tmp = dest_nbr_mask
            dest_bit = 1 << dest_idx
            while tmp:
                lsb = tmp & -tmp
                ni = lsb.bit_length() - 1
                future_mob += count_legal_moves(ni, post_blk | dest_bit)
                tmp ^= lsb

            local_reach_3 = flood_fill_bb(dest_idx, post_blk, max_steps=3).bit_count()

            # 3. Voronoi territory potential (discounting unexplored cells via cell_confidence)
            vor = analyze_voronoi_bb(
                my_idx=dest_idx,
                opp_mask=(1 << opp_idx) if opp_idx >= 0 else opp_mask,
                obstacles_bb=tracker.obstacles_bb,
                trails_bb=post_trails,
                placed_bomb_idx=tracker.placed_pos_idx,
                placed_turn=tracker.placed_turn,
                current_turn=t + 1,
                known_countdown=tracker.placed_cd,
                cell_weights=tracker.cell_confidence,
            )
            terr_pot = vor.weighted_advantage * 1.6 + local_reach_3 * 0.65

            # 4. Centre access (pickup & Turns 3..12 readiness)
            d_cen = min_distance_bb(dest_idx, CENTRE_BIT, post_blk, max_steps=8)
            if d_cen < 0:
                centre_acc = -6.0
            elif obs.pickup and dest_idx == CENTRE_INDEX:
                centre_acc = 26.0
            elif obs.pickup:
                centre_acc = max(0.0, (5 - d_cen) * 3.5)
            elif 2 <= t <= 12 and not obs.has_bomb and not tracker.opp_has_bomb_est:
                # Stay 1-2 steps from (4,4) without needlessly burning (4,4) on Turn 1 unless pickup active
                centre_acc = max(0.0, (4 - d_cen) * 2.2) - (3.5 if (t <= 2 and dest_idx == CENTRE_INDEX) else 0.0)
            else:
                centre_acc = max(0.0, (4 - d_cen) * 0.8)

            # 5. Bomb availability awareness
            bomb_b = 4.0 if obs.has_bomb else (8.0 if (obs.pickup and dest_idx == CENTRE_INDEX) else 0.0)

            # 6. Opponent proximity & pressure
            opp_prox = 0.0
            if opp_idx >= 0:
                d_opp = _chebyshev(dest_idx, opp_idx)
                opp_prox = (4 - d_opp) * 2.0 if d_opp <= 4 else 0.0

            # 7. Dead-end risk & simultaneous collision penalty
            dead_pen = 0.0
            if safe_exits == 0:
                dead_pen = 500.0
            elif safe_exits == 1:
                dead_pen = 40.0
            elif safe_exits <= 2 and future_mob <= 4:
                dead_pen = 16.0

            coll_pen = 0.0
            if (1 << dest_idx) & opp_next_mask:
                # Stepping onto a cell opponent can also enter this turn risks collision
                if obs.pickup and dest_idx == CENTRE_INDEX:
                    coll_pen = 4.5  # Contesting pickup can be worth the risk, unless defensive
                elif t <= 2:
                    coll_pen = 8.0
                else:
                    coll_pen = 5.0

            total = (
                w_mob * (safe_exits * 3.2 + future_mob * 0.45)
                + w_terr * terr_pot
                + w_centre * centre_acc
                + bomb_b
                + w_press * opp_prox
                - dead_pen
                - w_coll_pen * coll_pen
            )
            bd = OpeningMoveBreakdown(
                action=act,
                total_score=total,
                safe_exits=safe_exits,
                future_mobility=future_mob,
                territory_potential=terr_pot,
                centre_access=centre_acc,
                bomb_bonus=bomb_b,
                opponent_proximity_score=w_press * opp_prox,
                dead_end_penalty=dead_pen,
                collision_risk_penalty=w_coll_pen * coll_pen,
            )
            breakdowns.append(bd)
            move_scores[act] = total

        breakdowns.sort(key=lambda b: b.total_score, reverse=True)
        best = breakdowns[0]
        return OpeningRecommendation(
            action=best.action,
            style=chosen_style,
            score=best.total_score,
            move_scores=move_scores,
            breakdowns=tuple(breakdowns),
            is_opening_phase=self.is_opening_phase(tracker, obs),
        )
