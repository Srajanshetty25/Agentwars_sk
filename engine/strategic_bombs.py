"""Strategic Bomb Intelligence & Terrain-Clearing Engine (Phase 12).

Verified Rule Enforcement:
- Official PDF Rulebook (p. 5) states bombs clear trails in a 3x3 blast mask
  and do NOT destroy fixed obstacles (live-server obstacle destruction remains
  unverified).
- Trail-clearing bombs are always enabled.
- Fixed-obstacle terrain clearing is STRICTLY gated behind
  ``allow_obstacle_clearing=True`` (False by default).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from engine.bitboard import BLAST_MASKS, BOARD_SIZE, FULL_BOARD_MASK, NEIGHBOR_MASKS, NUM_CELLS
from engine.bomb_logic import (
    BOMB_COUNTDOWNS,
    EscapeAnalysis,
    apply_explosion,
    evaluate_bomb_placement,
    find_escape_routes,
    flood_fill_bb,
    possible_countdowns,
)
from engine.movegen import blocked_mask, count_legal_moves
from engine.territory import analyze_territory_intelligence
from simulator.sim import SimAction, bomb_action


@dataclass(frozen=True, slots=True)
class TerrainClearingPlan:
    """10-step evaluation of a terrain-clearing bomb at ``bomb_idx``."""

    bomb_idx: int
    countdown: int
    obstacle_clearing_enabled: bool
    trails_cleared_count: int
    obstacles_cleared_count: int
    my_reachable_before: int
    my_reachable_after: int
    newly_accessible_cells: int
    opened_disconnected_region: bool
    territory_delta: int
    escape: EscapeAnalysis
    opp_can_interfere: bool
    net_value: float
    is_viable: bool
    summary: str


@dataclass(frozen=True, slots=True)
class StrategicBombCandidate:
    """Evaluated strategic bomb option across all tactical bomb roles."""

    action: SimAction
    countdown: int
    category: str  # TERRAIN_CLEARING | OPPONENT_TRAPPING | PREDICTIVE_BOMBING | CORRIDOR_DENIAL | ESCAPE_CREATION | LAST_RESORT
    is_legal: bool
    is_safe: bool
    last_resort: bool
    score: float
    opp_trapped_prob: float
    predictive_hit_prob: float
    territory_delta: int
    newly_accessible: int
    escape: EscapeAnalysis
    terrain_plan: TerrainClearingPlan | None
    reason: str


@dataclass(frozen=True, slots=True)
class MultiBombThreatReport:
    """Assessment of imminent and next-turn blast threats plus opponent bomb threat."""

    active_bomb_present: bool
    danger_now_bb: int
    danger_next_bb: int
    my_in_danger_now: bool
    my_in_danger_next: bool
    opp_can_place_threat: bool
    safe_adjacent_count: int


def analyze_bomb_threats(
    *,
    my_idx: int,
    opp_idx: int,
    obstacles_bb: int,
    trails_bb: int,
    placed_bomb_idx: int,
    placed_turn: int,
    current_turn: int,
    known_countdown: int | None,
    has_bomb_opp: bool,
) -> MultiBombThreatReport:
    """Evaluate active bomb countdown uncertainty + opponent held-bomb proximity threat."""
    danger_now = 0
    danger_next = 0
    if 0 <= placed_bomb_idx < NUM_CELLS and placed_turn >= 0:
        blast = BLAST_MASKS[placed_bomb_idx]
        cds = (
            (known_countdown,)
            if known_countdown is not None
            else possible_countdowns(placed_turn, current_turn)
        )
        rems = [(placed_turn + cd) - current_turn for cd in cds]
        if 0 in rems:
            danger_now |= blast
        if 1 in rems:
            danger_next |= blast

    opp_threat = False
    if has_bomb_opp and placed_bomb_idx < 0 and 0 <= opp_idx < NUM_CELLS:
        # If opponent places cd=2 right next to us, blast hits on turn+2
        if (1 << my_idx) & BLAST_MASKS[opp_idx]:
            opp_threat = True

    blk = blocked_mask(obstacles_bb, trails_bb, opp_idx=opp_idx, bomb_idx=placed_bomb_idx)
    nbrs = NEIGHBOR_MASKS[my_idx] & ~blk
    safe_adj = (nbrs & ~danger_now & ~danger_next).bit_count()

    return MultiBombThreatReport(
        active_bomb_present=(0 <= placed_bomb_idx < NUM_CELLS),
        danger_now_bb=danger_now,
        danger_next_bb=danger_next,
        my_in_danger_now=bool((1 << my_idx) & danger_now),
        my_in_danger_next=bool((1 << my_idx) & danger_next),
        opp_can_place_threat=opp_threat,
        safe_adjacent_count=safe_adj,
    )


def analyze_terrain_clearing(
    *,
    my_idx: int,
    opp_idx: int,
    countdown: int,
    obstacles_bb: int,
    trails_bb: int,
    allow_obstacle_clearing: bool = False,
) -> TerrainClearingPlan:
    """10-step evaluation of clearing blocked trails (and obstacles ONLY if allowed)."""
    esc = find_escape_routes(
        start_idx=my_idx,
        bomb_idx=my_idx,
        countdown=countdown,
        obstacles_bb=obstacles_bb,
        trails_bb=trails_bb,
        opp_idx=opp_idx,
        destroy_obstacles=allow_obstacle_clearing,
    )
    blk_before = blocked_mask(obstacles_bb, trails_bb, opp_idx=opp_idx, bomb_idx=my_idx)
    reach_before_bb = flood_fill_bb(my_idx, blk_before)
    reach_before = reach_before_bb.bit_count()

    blast_bb = BLAST_MASKS[my_idx]
    trails_cleared = (trails_bb & blast_bb).bit_count()
    obs_in_blast = (obstacles_bb & blast_bb).bit_count()
    obs_cleared = obs_in_blast if allow_obstacle_clearing else 0

    new_trails, new_obs, _, _ = apply_explosion(
        bomb_idx=my_idx,
        trails_bb=trails_bb,
        obstacles_bb=obstacles_bb,
        my_idx=my_idx,
        opp_idx=opp_idx,
        destroy_obstacles=allow_obstacle_clearing,
    )
    # Pick best safe escape landing cell outside blast to evaluate post-blast connectivity
    post_anchor = my_idx
    if esc.can_escape and esc.safe_dest_mask:
        best_mob = -1
        blk_safe_anchor = blocked_mask(new_obs, new_trails, opp_idx=opp_idx, bomb_idx=-1)
        tmp = esc.safe_dest_mask
        while tmp:
            lsb = tmp & -tmp
            c = lsb.bit_length() - 1
            m = count_legal_moves(c, blk_safe_anchor)
            if m > best_mob:
                best_mob = m
                post_anchor = c
            tmp ^= lsb

    blk_after = blocked_mask(new_obs, new_trails, opp_idx=opp_idx, bomb_idx=-1)
    reach_after_bb = flood_fill_bb(post_anchor, blk_after)
    reach_after = reach_after_bb.bit_count()
    newly_accessible = (reach_after_bb & ~reach_before_bb).bit_count()

    opp_mask = (1 << opp_idx) if 0 <= opp_idx < NUM_CELLS else 0
    vor_before = analyze_territory_intelligence(
        my_idx=my_idx,
        opp_mask=opp_mask,
        obstacles_bb=obstacles_bb,
        trails_bb=trails_bb,
        placed_bomb_idx=-1,
    ).voronoi
    vor_after = analyze_territory_intelligence(
        my_idx=post_anchor,
        opp_mask=opp_mask,
        obstacles_bb=new_obs,
        trails_bb=new_trails,
        placed_bomb_idx=-1,
    ).voronoi
    terr_delta = vor_after.territory_advantage - vor_before.territory_advantage
    opened_region = (not vor_before.connected and vor_after.connected) or newly_accessible >= 5

    opp_interfere = False
    if 0 <= opp_idx < NUM_CELLS:
        d_opp = max(abs(opp_idx // BOARD_SIZE - my_idx // BOARD_SIZE), abs(opp_idx % BOARD_SIZE - my_idx % BOARD_SIZE))
        opp_interfere = d_opp <= 2 and esc.uncontested_safe_cells <= 1

    # Also check opponent did NOT benefit more from cleared trails/obstacles than we did
    opp_gain = vor_after.opp_reachable - vor_before.opp_reachable
    net_val = (
        newly_accessible * 3.8
        + terr_delta * 2.5
        + esc.post_blast_mobility_max * 2.0
        - max(0, opp_gain - newly_accessible) * 2.2
        - (28.0 if opp_interfere else 0.0)
    )
    if not esc.can_escape:
        net_val -= 400.0
    elif (trails_cleared + obs_cleared) == 0:
        net_val -= 20.0

    viable = bool(
        esc.can_escape
        and (trails_cleared > 0 or obs_cleared > 0)
        and (newly_accessible >= 4 or (terr_delta >= 3 and reach_after > reach_before))
        and not opp_interfere
        and net_val >= 14.0
    )

    note = "trail+obs" if allow_obstacle_clearing else "trail-only (obstacles preserved per PDF p.5)"
    summary = (
        f"cd={countdown} {note}: new_cells={newly_accessible}, terr_delta={terr_delta:+d}, "
        f"escape_mob={esc.post_blast_mobility_max}, viable={viable}"
    )
    return TerrainClearingPlan(
        bomb_idx=my_idx,
        countdown=countdown,
        obstacle_clearing_enabled=allow_obstacle_clearing,
        trails_cleared_count=trails_cleared,
        obstacles_cleared_count=obs_cleared,
        my_reachable_before=reach_before,
        my_reachable_after=reach_after,
        newly_accessible_cells=newly_accessible,
        opened_disconnected_region=opened_region,
        territory_delta=terr_delta,
        escape=esc,
        opp_can_interfere=opp_interfere,
        net_value=net_val,
        is_viable=viable,
        summary=summary,
    )


def evaluate_strategic_bomb_candidates(
    *,
    my_idx: int,
    has_bomb: bool,
    obstacles_bb: int,
    trails_bb: int,
    opp_idx: int = -1,
    existing_bomb_idx: int = -1,
    opp_action_probs: dict[SimAction, float] | None = None,
    allow_obstacle_clearing: bool = False,
    allow_last_resort: bool = False,
) -> list[StrategicBombCandidate]:
    """Evaluate all legal countdowns across predictive, corridor, trapping, defensive, and terrain-clearing roles."""
    if not has_bomb or existing_bomb_idx >= 0:
        return []

    opp_mask = (1 << opp_idx) if 0 <= opp_idx < NUM_CELLS else 0
    tinfo = analyze_territory_intelligence(
        my_idx=my_idx,
        opp_mask=opp_mask,
        obstacles_bb=obstacles_bb,
        trails_bb=trails_bb,
    )

    out: list[StrategicBombCandidate] = []
    for cd in BOMB_COUNTDOWNS:
        base_eval = evaluate_bomb_placement(
            my_idx=my_idx,
            countdown=cd,
            has_bomb=has_bomb,
            obstacles_bb=obstacles_bb,
            trails_bb=trails_bb,
            opp_idx=opp_idx,
            existing_bomb_idx=existing_bomb_idx,
            destroy_obstacles=allow_obstacle_clearing,
        )
        if not base_eval.is_legal:
            continue

        clear_plan = analyze_terrain_clearing(
            my_idx=my_idx,
            opp_idx=opp_idx,
            countdown=cd,
            obstacles_bb=obstacles_bb,
            trails_bb=trails_bb,
            allow_obstacle_clearing=allow_obstacle_clearing,
        )

        # Predictive bombing probability: how likely opponent enters/stays in 3x3 zone weighted by action dist
        pred_hit = 0.0
        if 0 <= opp_idx < NUM_CELLS:
            if opp_action_probs:
                orow, ocol = opp_idx // BOARD_SIZE, opp_idx % BOARD_SIZE
                for act, p in opp_action_probs.items():
                    if act.kind == "MOVE" and act.dir is not None:
                        dr_dc = {
                            "N": (-1, 0), "NE": (-1, 1), "E": (0, 1), "SE": (1, 1),
                            "S": (1, 0), "SW": (1, -1), "W": (0, -1), "NW": (-1, -1),
                        }.get(act.dir)
                        if dr_dc is not None:
                            nr, nc = orow + dr_dc[0], ocol + dr_dc[1]
                            if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                                n_idx = nr * BOARD_SIZE + nc
                                if (1 << n_idx) & BLAST_MASKS[my_idx]:
                                    pred_hit += p
                    elif (1 << opp_idx) & BLAST_MASKS[my_idx]:
                        pred_hit += p
            elif (1 << opp_idx) & BLAST_MASKS[my_idx]:
                pred_hit = 0.50

        # Corridor denial bonus if bomb sits in/adjacent to bottleneck/corridor while opponent shares chamber
        corridor_bonus = 0.0
        in_corridor = bool((1 << my_idx) & tinfo.corridor_cells_bb) or tinfo.bottleneck_count > 0
        if in_corridor and base_eval.opp_trapped_prob >= 0.35:
            corridor_bonus = 18.0

        # Defensive / escape-creation value when boxed in (`my_reachable` low and clearing opens exits)
        escape_create = (
            clear_plan.newly_accessible_cells >= 4
            and tinfo.voronoi.my_reachable <= 14
            and base_eval.is_safe
        )

        # Classify primary strategic bomb category
        if not base_eval.is_safe and allow_last_resort:
            category = "LAST_RESORT"
        elif clear_plan.is_viable and (escape_create or clear_plan.net_value >= base_eval.score):
            category = "ESCAPE_CREATION" if escape_create else "TERRAIN_CLEARING"
        elif base_eval.opp_trapped_prob >= 0.65:
            category = "OPPONENT_TRAPPING"
        elif pred_hit >= 0.55 and ((1 << opp_idx) & BLAST_MASKS[my_idx] if opp_idx >= 0 else False):
            category = "PREDICTIVE_BOMBING"
        elif corridor_bonus > 0.0:
            category = "CORRIDOR_DENIAL"
        elif clear_plan.is_viable:
            category = "TERRAIN_CLEARING"
        else:
            category = "TACTICAL_BOMB"

        combined_score = (
            base_eval.score
            + max(0.0, clear_plan.net_value) * (0.85 if clear_plan.is_viable else 0.20)
            + pred_hit * 24.0
            + corridor_bonus
        )

        # Enforce safety rule: unsafe bombs only considered under explicit last_resort
        if not base_eval.is_safe and not allow_last_resort:
            continue

        out.append(
            StrategicBombCandidate(
                action=bomb_action(cd),
                countdown=cd,
                category=category,
                is_legal=True,
                is_safe=base_eval.is_safe,
                last_resort=(not base_eval.is_safe),
                score=combined_score,
                opp_trapped_prob=base_eval.opp_trapped_prob,
                predictive_hit_prob=pred_hit,
                territory_delta=clear_plan.territory_delta,
                newly_accessible=clear_plan.newly_accessible_cells,
                escape=base_eval.escape,
                terrain_plan=clear_plan if clear_plan.is_viable else None,
                reason=f"{category}: {base_eval.reason}; {clear_plan.summary}",
            )
        )

    out.sort(key=lambda c: c.score, reverse=True)
    return out
