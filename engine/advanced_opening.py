"""Chess-inspired board-adaptive opening intelligence (Phase 12).

Translates core Chess opening principles into Isolation Arena geometry without
hardcoded coordinate sequences:
- Centre Control: high-option central squares (3..5, 3..5) & Voronoi access.
- Development: moving out of the starting pocket toward unexplored quadrants
  while preserving 2-ply movement options and avoiding wasteful early bombs.
- Safety: multiple onward escape routes, low dead-end exposure, blast safety.
- Tempo Advantage: seizing space that restricts opponent expansion/mobility.

Supports six dynamically switching styles:
1. CENTRAL_EXPANSION
2. DEFENSIVE_EXPANSION
3. AGGRESSIVE_TERRITORY
4. CORRIDOR_CONTROL
5. BOMB_PREPARATION
6. ADAPTIVE_OPENING
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from engine.bitboard import (
    BLAST_MASKS,
    BOARD_SIZE,
    CENTRE_BIT,
    CENTRE_INDEX,
    FULL_BOARD_MASK,
    NEIGHBOR_MASKS,
    coord_to_index,
)
from engine.bomb_logic import flood_fill_bb, min_distance_bb
from engine.movegen import blocked_mask, count_legal_moves, legal_move_pairs
from engine.territory import analyze_territory_intelligence
from simulator.sim import SimAction, move_action

if TYPE_CHECKING:
    from simulator.match_state import MatchStateTracker


class AdvancedOpeningStyle(str, Enum):
    CENTRAL_EXPANSION = "CENTRAL_EXPANSION"
    DEFENSIVE_EXPANSION = "DEFENSIVE_EXPANSION"
    AGGRESSIVE_TERRITORY = "AGGRESSIVE_TERRITORY"
    CORRIDOR_CONTROL = "CORRIDOR_CONTROL"
    BOMB_PREPARATION = "BOMB_PREPARATION"
    ADAPTIVE_OPENING = "ADAPTIVE_OPENING"


# Precomputed central 3x3 zone (rows 3..5, cols 3..5)
_CENTRAL_3X3_MASK: int = 0
for _r in range(3, 6):
    for _c in range(3, 6):
        _CENTRAL_3X3_MASK |= 1 << (_r * BOARD_SIZE + _c)


@dataclass(frozen=True, slots=True)
class AdvancedOpeningMoveEval:
    action: SimAction
    dest_idx: int
    total_score: float
    centre_control: float
    development: float
    safety: float
    tempo_advantage: float
    corridor_control: float


@dataclass(frozen=True, slots=True)
class AdvancedOpeningDecision:
    style: AdvancedOpeningStyle
    best_action: SimAction
    best_score: float
    move_scores: dict[SimAction, float]
    breakdowns: tuple[AdvancedOpeningMoveEval, ...]
    style_reason: str


def _cheb(a: int, b: int) -> int:
    return max(abs(a // BOARD_SIZE - b // BOARD_SIZE), abs(a % BOARD_SIZE - b % BOARD_SIZE))


def choose_advanced_opening_style(
    tracker: MatchStateTracker,
    obs: Any,
    *,
    dominant_opp_style: str | None = None,
    opp_confidence: float = 0.0,
) -> tuple[AdvancedOpeningStyle, str]:
    """Dynamically pick one of 6 opening styles strictly from current board & model state."""
    t = int(obs.t)
    my_idx = tracker.my_idx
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
    my_mob = count_legal_moves(my_idx, blk)

    opp_mask = (1 << opp_idx) if opp_idx >= 0 else tracker.opp_possible_mask
    if opp_mask.bit_count() > 16:
        opp_mask = 1 << coord_to_index(*tracker.opp_last_known_pos)
    tinfo = analyze_territory_intelligence(
        my_idx=my_idx,
        opp_mask=opp_mask,
        obstacles_bb=tracker.obstacles_bb,
        trails_bb=tracker.observed_trails_bb,
        placed_bomb_idx=tracker.placed_pos_idx,
        placed_turn=tracker.placed_turn,
        current_turn=t,
        known_countdown=tracker.placed_cd,
        cell_weights=tracker.cell_confidence,
    )

    # 1. Safety / cramped start -> DEFENSIVE_EXPANSION
    if my_mob <= 3 or tinfo.safe_moves_count <= 1 or tracker.placed_pos_idx >= 0:
        return (
            AdvancedOpeningStyle.DEFENSIVE_EXPANSION,
            f"Cramped/threatened position (mob={my_mob}, safe={tinfo.safe_moves_count})",
        )

    # 2. Pickup active or bomb-spawn window when close to (4, 4) -> BOMB_PREPARATION
    d_cen = min_distance_bb(my_idx, CENTRE_BIT, blk, max_steps=6)
    if (obs.pickup or (3 <= t <= 11 and not obs.has_bomb and not tracker.opp_has_bomb_est)) and 0 <= d_cen <= 2:
        return (
            AdvancedOpeningStyle.BOMB_PREPARATION,
            f"Centre bomb window (pickup={obs.pickup}, d_centre={d_cen})",
        )

    # 3. Map topology has bottlenecks/choke corridors -> CORRIDOR_CONTROL
    if tinfo.bottleneck_count >= 1 or (tinfo.my_corridors + tinfo.opp_corridors) >= 6:
        return (
            AdvancedOpeningStyle.CORRIDOR_CONTROL,
            f"Pinched map topology (bottlenecks={tinfo.bottleneck_count})",
        )

    # 4. Adapt when opponent behavior profile clarifies
    if opp_confidence >= 0.28 and dominant_opp_style is not None:
        if dominant_opp_style == "AGGRESSIVE":
            return AdvancedOpeningStyle.ADAPTIVE_OPENING, "Adapting with safety + counter-tempo vs aggressive foe"
        if dominant_opp_style in ("DEFENSIVE", "TERRITORIAL"):
            return AdvancedOpeningStyle.AGGRESSIVE_TERRITORY, f"Contesting space vs {dominant_opp_style}"
        if dominant_opp_style == "BOMB_FOCUSED" and not obs.has_bomb:
            return AdvancedOpeningStyle.CENTRAL_EXPANSION, "Contesting central lanes against bomb collector"

    # 5. Open board early expansion -> CENTRAL_EXPANSION vs AGGRESSIVE_TERRITORY
    if t <= 3:
        return AdvancedOpeningStyle.CENTRAL_EXPANSION, "Early Chess-style centre development"
    return AdvancedOpeningStyle.AGGRESSIVE_TERRITORY, "Contested space & tempo expansion"


class AdvancedOpeningEngine:
    """Chess-inspired opening evaluator (non-fixed-coordinate, Fog-of-War pure)."""

    def __init__(self, max_opening_turns: int = 8) -> None:
        self.max_opening_turns = max_opening_turns

    def evaluate(
        self,
        tracker: MatchStateTracker,
        obs: Any,
        *,
        dominant_opp_style: str | None = None,
        opp_confidence: float = 0.0,
    ) -> AdvancedOpeningDecision:
        style, reason = choose_advanced_opening_style(
            tracker,
            obs,
            dominant_opp_style=dominant_opp_style,
            opp_confidence=opp_confidence,
        )
        t = int(obs.t)
        my_idx = tracker.my_idx
        my_bit = 1 << my_idx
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
        pairs = legal_move_pairs(my_idx, blk)
        if not pairs:
            fb = move_action("N")
            return AdvancedOpeningDecision(style, fb, -10_000.0, {}, (), reason)

        # Style weight profiles across the 5 Chess principles
        weights = {
            AdvancedOpeningStyle.CENTRAL_EXPANSION: (1.40, 1.15, 1.00, 1.10, 0.85),
            AdvancedOpeningStyle.DEFENSIVE_EXPANSION: (0.75, 1.10, 1.85, 0.70, 0.80),
            AdvancedOpeningStyle.AGGRESSIVE_TERRITORY: (1.15, 1.10, 0.90, 1.55, 1.05),
            AdvancedOpeningStyle.CORRIDOR_CONTROL: (1.05, 1.00, 1.05, 1.15, 1.80),
            AdvancedOpeningStyle.BOMB_PREPARATION: (1.75, 0.90, 1.10, 0.95, 0.90),
            AdvancedOpeningStyle.ADAPTIVE_OPENING: (1.20, 1.25, 1.25, 1.20, 1.15),
        }[style]
        w_cen, w_dev, w_saf, w_tmp, w_cor = weights

        unexplored = tracker.unexplored_mask()
        opp_mask = (1 << opp_idx) if opp_idx >= 0 else tracker.opp_possible_mask
        if opp_mask.bit_count() > 16:
            opp_mask = 1 << coord_to_index(*tracker.opp_last_known_pos)

        start_idx = coord_to_index(*getattr(tracker, "opp_start", (4, 3)))
        _ = start_idx
        anchor_opp = opp_idx if opp_idx >= 0 else coord_to_index(*tracker.opp_last_known_pos)
        danger_bb = BLAST_MASKS[tracker.placed_pos_idx] if tracker.placed_pos_idx >= 0 else 0

        breakdowns: list[AdvancedOpeningMoveEval] = []
        move_scores: dict[SimAction, float] = {}

        for d, dest_idx in pairs:
            act = move_action(d)
            post_trails = tracker.observed_trails_bb | my_bit
            post_blk = blocked_mask(
                tracker.obstacles_bb,
                post_trails,
                opp_idx=opp_idx,
                bomb_idx=tracker.placed_pos_idx,
            )

            # A. Centre control: safe central access + high onward branching from central nodes
            d_cen = min_distance_bb(dest_idx, CENTRE_BIT, post_blk, max_steps=7)
            in_c3 = bool((1 << dest_idx) & _CENTRAL_3X3_MASK)
            exits_1 = count_legal_moves(dest_idx, post_blk)
            centre_ctrl = 0.0
            if d_cen >= 0:
                centre_ctrl += max(0.0, (5 - d_cen) * 2.2)
            if in_c3 and exits_1 >= 4:
                centre_ctrl += 4.0
            if obs.pickup and dest_idx == CENTRE_INDEX:
                centre_ctrl += 18.0
            elif (1 <= t <= 2) and dest_idx == CENTRE_INDEX and not obs.pickup:
                # Don't burn (4, 4) permanently before Turn 3 bomb spawn!
                centre_ctrl -= 7.0
            if (1 << dest_idx) & danger_bb:
                centre_ctrl -= 35.0

            # B. Development: reach unexplored sectors & maintain 2-ply mobility
            local_3 = flood_fill_bb(dest_idx, post_blk, max_steps=3)
            unexplored_reach = (local_3 & unexplored).bit_count()
            two_ply = 0
            dest_bit = 1 << dest_idx
            nbr_mask = NEIGHBOR_MASKS[dest_idx] & ~post_blk
            tmp = nbr_mask
            while tmp:
                lsb = tmp & -tmp
                ni = lsb.bit_length() - 1
                two_ply += count_legal_moves(ni, post_blk | dest_bit)
                tmp ^= lsb
            development = local_3.bit_count() * 0.45 + unexplored_reach * 0.85 + two_ply * 0.35

            # C. Safety: multiple safe exits, avoiding dead ends & tight blast risk
            tinfo = analyze_territory_intelligence(
                my_idx=dest_idx,
                opp_mask=opp_mask,
                obstacles_bb=tracker.obstacles_bb,
                trails_bb=post_trails,
                placed_bomb_idx=tracker.placed_pos_idx,
                placed_turn=tracker.placed_turn,
                current_turn=t + 1,
                known_countdown=tracker.placed_cd,
                cell_weights=tracker.cell_confidence,
            )
            safety = exits_1 * 2.5 + tinfo.safe_moves_count * 2.2 - tinfo.my_dead_ends * 2.5
            if exits_1 <= 1:
                safety -= 45.0
            elif exits_1 == 2 and two_ply <= 4:
                safety -= 12.0
            if (1 << dest_idx) & danger_bb:
                safety -= 60.0

            # D. Tempo advantage: Voronoi space + contested frontier + opponent restriction
            tempo_adv = (
                tinfo.voronoi.weighted_advantage * 1.45
                + tinfo.future_expansion_score * 0.18
                - tinfo.voronoi.opp_reachable * 0.10
            )
            if opp_idx >= 0 and _cheb(dest_idx, anchor_opp) == 0:
                tempo_adv -= 25.0

            # E. Corridor & bottleneck ownership
            corridor_ctrl = tinfo.corridor_ownership * 1.4 - tinfo.bottleneck_count * 1.8

            total = (
                w_cen * centre_ctrl
                + w_dev * development
                + w_saf * safety
                + w_tmp * tempo_adv
                + w_cor * corridor_ctrl
            )
            bd = AdvancedOpeningMoveEval(
                action=act,
                dest_idx=dest_idx,
                total_score=total,
                centre_control=centre_ctrl,
                development=development,
                safety=safety,
                tempo_advantage=tempo_adv,
                corridor_control=corridor_ctrl,
            )
            breakdowns.append(bd)
            move_scores[act] = total

        breakdowns.sort(key=lambda b: b.total_score, reverse=True)
        best = breakdowns[0]
        return AdvancedOpeningDecision(
            style=style,
            best_action=best.action,
            best_score=best.total_score,
            move_scores=move_scores,
            breakdowns=tuple(breakdowns),
            style_reason=reason,
        )
