"""Bitboard 8-way Voronoi territory and reachability analysis for AgentWars.

Computes exact Chebyshev-distance territory ownership on the 9x9 board using
parallel bitwise frontier expansion (`expand_neighbors`), accounting for:
- Fixed obstacles and trails.
- Active placed bombs (treated as impassable tiles and imminent blast hazards).
- Partial observability (`MatchStateTracker`): never assumes unexplored cells
  are confirmed empty; discounts territory by cell confidence / trail risk and
  supports uncertain opponent position masks (`opp_possible_mask`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from engine.bitboard import (
    BLAST_MASKS,
    FULL_BOARD_MASK,
    NEIGHBOR_MASKS,
    NUM_CELLS,
    expand_neighbors,
)
from engine.bomb_logic import possible_countdowns

if TYPE_CHECKING:
    from simulator.match_state import MatchStateTracker


@dataclass(frozen=True, slots=True)
class VoronoiResult:
    """Detailed Voronoi territory and reachability breakdown."""

    my_reachable: int
    opp_reachable: int
    my_territory: int
    opp_territory: int
    contested: int
    territory_advantage: int
    weighted_my_territory: float
    weighted_opp_territory: float
    weighted_advantage: float
    connected: bool
    my_reach_bb: int
    opp_reach_bb: int
    my_voronoi_bb: int
    opp_voronoi_bb: int
    contested_bb: int
    my_safe_territory: int


def analyze_voronoi_bb(
    *,
    my_idx: int,
    opp_mask: int,
    obstacles_bb: int,
    trails_bb: int,
    placed_bomb_idx: int = -1,
    placed_turn: int = -1,
    current_turn: int = 0,
    known_countdown: int | None = None,
    cell_weights: list[float] | None = None,
) -> VoronoiResult:
    """Compute simultaneous 8-way BFS Voronoi territory using pure bitboard shifts.

    ``opp_mask`` may be a single-bit mask (known opponent) or a multi-bit mask
    (uncertain opponent positions from ``MatchStateTracker.opp_possible_mask``).
    """
    static_blk = (obstacles_bb | trails_bb) & FULL_BOARD_MASK
    if 0 <= placed_bomb_idx < NUM_CELLS:
        static_blk |= 1 << placed_bomb_idx

    passable = (~static_blk) & FULL_BOARD_MASK
    my_bit = 1 << my_idx
    opp_bits = opp_mask & FULL_BOARD_MASK & ~my_bit

    # Imminent blast mask and feasible detonation turn offsets (0 = explodes this turn)
    danger_bb = 0
    danger_offsets: tuple[int, ...] = ()
    if 0 <= placed_bomb_idx < NUM_CELLS and placed_turn >= 0:
        danger_bb = BLAST_MASKS[placed_bomb_idx]
        if known_countdown is not None:
            rem = (placed_turn + known_countdown) - current_turn
            if rem >= 0:
                danger_offsets = (rem,)
        else:
            cds = possible_countdowns(placed_turn, current_turn)
            danger_offsets = tuple((placed_turn + cd) - current_turn for cd in cds)

    my_visited = my_bit
    opp_visited = opp_bits

    my_frontier = NEIGHBOR_MASKS[my_idx] & passable & ~opp_bits
    opp_frontier = (expand_neighbors(opp_bits) & passable & ~my_bit) if opp_bits else 0

    my_only_bb = 0
    opp_only_bb = 0
    contested_bb = 0
    my_safe_cnt = 0

    step = 1
    while my_frontier or opp_frontier:
        # Both agents reaching a cell at the exact same BFS wave -> equidistant (contested)
        both = my_frontier & opp_frontier
        my_new = my_frontier & ~both
        opp_new = opp_frontier & ~both

        my_only_bb |= my_new
        opp_only_bb |= opp_new
        contested_bb |= both

        if danger_bb and (step - 1) in danger_offsets:
            my_safe_cnt += (my_new & ~danger_bb).bit_count()
        else:
            my_safe_cnt += my_new.bit_count()

        my_visited |= my_frontier
        opp_visited |= opp_frontier

        # Advance both frontiers simultaneously over unvisited passable cells
        all_claimed = my_visited | opp_visited
        my_frontier = expand_neighbors(my_frontier) & passable & ~all_claimed
        opp_frontier = expand_neighbors(opp_frontier) & passable & ~all_claimed
        step += 1

    # Complete individual reachability (without opponent blocking wave) for chamber sizes
    my_full_reach = my_visited
    f_my = expand_neighbors(my_visited) & passable & ~my_full_reach
    while f_my:
        my_full_reach |= f_my
        f_my = expand_neighbors(f_my) & passable & ~my_full_reach

    opp_full_reach = opp_visited
    f_opp = expand_neighbors(opp_visited) & passable & ~opp_full_reach
    while f_opp:
        opp_full_reach |= f_opp
        f_opp = expand_neighbors(f_opp) & passable & ~opp_full_reach

    my_reach_cnt = (my_full_reach & ~my_bit).bit_count()
    opp_reach_cnt = (opp_full_reach & ~opp_bits).bit_count()
    my_terr_cnt = my_only_bb.bit_count()
    opp_terr_cnt = opp_only_bb.bit_count()
    cont_cnt = contested_bb.bit_count()

    # Check whether the two reachable components actually touch/overlap
    connected = bool(
        (my_full_reach & opp_full_reach)
        or (expand_neighbors(my_full_reach) & opp_bits)
        or (expand_neighbors(opp_full_reach) & my_bit)
    )

    if cell_weights is None:
        w_my = float(my_terr_cnt)
        w_opp = float(opp_terr_cnt)
    else:
        w_my = 0.0
        tmp = my_only_bb
        while tmp:
            lsb = tmp & -tmp
            w_my += cell_weights[lsb.bit_length() - 1]
            tmp ^= lsb
        w_opp = 0.0
        tmp = opp_only_bb
        while tmp:
            lsb = tmp & -tmp
            w_opp += cell_weights[lsb.bit_length() - 1]
            tmp ^= lsb

    return VoronoiResult(
        my_reachable=my_reach_cnt,
        opp_reachable=opp_reach_cnt,
        my_territory=my_terr_cnt,
        opp_territory=opp_terr_cnt,
        contested=cont_cnt,
        territory_advantage=my_terr_cnt - opp_terr_cnt,
        weighted_my_territory=w_my,
        weighted_opp_territory=w_opp,
        weighted_advantage=w_my - w_opp,
        connected=connected,
        my_reach_bb=my_full_reach,
        opp_reach_bb=opp_full_reach,
        my_voronoi_bb=my_only_bb,
        opp_voronoi_bb=opp_only_bb,
        contested_bb=contested_bb,
        my_safe_territory=my_safe_cnt,
    )


def analyze_voronoi_from_tracker(tracker: MatchStateTracker) -> VoronoiResult:
    """Run Voronoi analysis using ``MatchStateTracker`` without assuming unexplored cells are empty.

    Confirmed open cells carry weight 1.0; remembered cells carry weight
    ``0.35 + 0.65 * confidence``; never-seen cells carry discounted weight ``0.45``
    (penalized by ``cell_trail_prob``) so the agent prefers proven open territory.
    """
    weights: list[float] = [0.0] * NUM_CELLS
    vis_mask = tracker.visible_mask
    for i in range(NUM_CELLS):
        if (vis_mask >> i) & 1:
            weights[i] = 1.0
        elif tracker.last_seen_turn[i] < 0:
            # Unexplored cell: never assume confirmed empty
            weights[i] = max(0.25, 1.0 - tracker.cell_trail_prob[i]) * 0.6
        else:
            # Remembered non-trail cell decayed by confidence & trail risk
            weights[i] = max(0.25, tracker.cell_confidence[i] * (1.0 - 0.5 * tracker.cell_trail_prob[i]))

    opp_mask = tracker.opp_possible_mask
    if opp_mask.bit_count() > 16:
        # When opponent is widely uncertain across many cells, anchor multi-source
        # wave on the highest-probability frontier / last known position so Voronoi
        # does not artificially starve the entire far board.
        lk_r, lk_c = tracker.opp_last_known_pos
        opp_mask = 1 << (lk_r * 9 + lk_c)

    return analyze_voronoi_bb(
        my_idx=tracker.my_idx,
        opp_mask=opp_mask,
        obstacles_bb=tracker.obstacles_bb,
        trails_bb=tracker.observed_trails_bb,
        placed_bomb_idx=tracker.placed_pos_idx,
        placed_turn=tracker.placed_turn,
        current_turn=tracker.turn,
        known_countdown=tracker.placed_cd,
        cell_weights=weights,
    )


@dataclass(frozen=True, slots=True)
class TerritoryIntelligence:
    """Structural territory evaluation beyond raw cell counts."""

    voronoi: VoronoiResult
    dead_end_cells_bb: int
    corridor_cells_bb: int
    my_corridors: int
    opp_corridors: int
    corridor_ownership: int
    my_dead_ends: int
    opp_dead_ends: int
    bottleneck_count: int
    future_expansion_score: float
    safe_moves_count: int


def analyze_territory_intelligence(
    *,
    my_idx: int,
    opp_mask: int,
    obstacles_bb: int,
    trails_bb: int,
    placed_bomb_idx: int = -1,
    placed_turn: int = -1,
    current_turn: int = 0,
    known_countdown: int | None = None,
    voronoi: VoronoiResult | None = None,
    cell_weights: list[float] | None = None,
) -> TerritoryIntelligence:
    """Analyze corridors, dead-ends, bottlenecks, and future expansion on top of Voronoi BFS."""
    vor = (
        voronoi
        if voronoi is not None
        else analyze_voronoi_bb(
            my_idx=my_idx,
            opp_mask=opp_mask,
            obstacles_bb=obstacles_bb,
            trails_bb=trails_bb,
            placed_bomb_idx=placed_bomb_idx,
            placed_turn=placed_turn,
            current_turn=current_turn,
            known_countdown=known_countdown,
            cell_weights=cell_weights,
        )
    )

    static_blk = (obstacles_bb | trails_bb) & FULL_BOARD_MASK
    if 0 <= placed_bomb_idx < NUM_CELLS:
        static_blk |= 1 << placed_bomb_idx
    passable = (~static_blk) & FULL_BOARD_MASK

    danger_bb = 0
    if 0 <= placed_bomb_idx < NUM_CELLS and placed_turn >= 0:
        cds = (
            (known_countdown,)
            if known_countdown is not None
            else possible_countdowns(placed_turn, current_turn)
        )
        if any((placed_turn + cd) - current_turn <= 1 for cd in cds):
            danger_bb = BLAST_MASKS[placed_bomb_idx]

    dead_ends_bb = 0
    corridors_bb = 0
    my_future_exp = 0.0

    # Inspect reachable owned & contested cells for structural topology
    inspect_bb = (vor.my_voronoi_bb | vor.opp_voronoi_bb | vor.contested_bb) & passable
    tmp = inspect_bb
    while tmp:
        lsb = tmp & -tmp
        idx = lsb.bit_length() - 1
        deg = (NEIGHBOR_MASKS[idx] & passable).bit_count()
        if deg <= 1:
            dead_ends_bb |= lsb
        elif deg <= 3:
            corridors_bb |= lsb
        if (vor.my_voronoi_bb >> idx) & 1:
            conf = cell_weights[idx] if cell_weights is not None else 1.0
            if deg >= 4:
                my_future_exp += 1.2 * conf
            elif deg == 3:
                my_future_exp += 0.9 * conf
            elif deg == 2:
                my_future_exp += 0.4 * conf
        tmp ^= lsb

    my_corridors = (corridors_bb & vor.my_voronoi_bb).bit_count()
    opp_corridors = (corridors_bb & vor.opp_voronoi_bb).bit_count()
    my_dead_ends = (dead_ends_bb & vor.my_voronoi_bb).bit_count()
    opp_dead_ends = (dead_ends_bb & vor.opp_voronoi_bb).bit_count()

    # Check local neighbors for safe exits and strategic bottlenecks (cells whose blocking splits >= 4 cells)
    my_bit = 1 << my_idx
    my_nbrs = NEIGHBOR_MASKS[my_idx] & passable & ~(opp_mask if opp_mask.bit_count() == 1 else 0)
    safe_moves = 0
    bottlenecks = 0
    base_reach = max(1, vor.my_reachable)
    tmp = my_nbrs
    while tmp:
        lsb = tmp & -tmp
        n_idx = lsb.bit_length() - 1
        onward = (NEIGHBOR_MASKS[n_idx] & passable & ~my_bit).bit_count()
        if not ((1 << n_idx) & danger_bb) and onward >= 2:
            safe_moves += 1
        if onward <= 5 and base_reach >= 6:
            # Test whether blocking n_idx creates a significant partition bottleneck
            f = NEIGHBOR_MASKS[my_idx] & passable & ~lsb
            reach_without = f
            while f:
                nxt = expand_neighbors(f) & passable & ~lsb & ~reach_without & ~my_bit
                if not nxt:
                    break
                reach_without |= nxt
                f = nxt
            if (vor.my_reachable - reach_without.bit_count()) >= 4:
                bottlenecks += 1
        tmp ^= lsb

    return TerritoryIntelligence(
        voronoi=vor,
        dead_end_cells_bb=dead_ends_bb,
        corridor_cells_bb=corridors_bb,
        my_corridors=my_corridors,
        opp_corridors=opp_corridors,
        corridor_ownership=my_corridors - opp_corridors,
        my_dead_ends=my_dead_ends,
        opp_dead_ends=opp_dead_ends,
        bottleneck_count=bottlenecks,
        future_expansion_score=my_future_exp,
        safe_moves_count=safe_moves,
    )

