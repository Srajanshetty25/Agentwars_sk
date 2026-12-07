"""Bomb validation, countdown simulation, escape-route analysis, and trap evaluation.

Follows the verified Isolation Arena rules:
- Valid fuse countdowns: 2, 3, 4, or 5 turns.
- Placing a bomb on turn T keeps the owner on their square (no new trail added)
  and blocks that square until detonation.
- If a bomb is placed on turn T with countdown c, it detonates on turn T + c
  at Step 5 (Blast), *after* Step 3 (Move).
- Blast affects the 3x3 area centered on the bomb square (clipped to 0..8),
  eliminates any agent inside, removes trails, and ends the bomb.
- By default ``destroy_obstacles=False`` per the official PDF rulebook (p. 5:
  "It removes trails, but not fixed obstacles. Obstacles do not stop a blast.");
  a parameter allows toggling if live practice testing reveals otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass

from engine.bitboard import (
    BLAST_MASKS,
    FULL_BOARD_MASK,
    NEIGHBOR_MASKS,
    NUM_CELLS,
    expand_neighbors,
)
from engine.movegen import blocked_mask, count_legal_moves, has_legal_move, legal_neighbor_indices

BOMB_COUNTDOWNS: tuple[int, ...] = (2, 3, 4, 5)


@dataclass(frozen=True, slots=True)
class BombValidation:
    """Result of validating a bomb placement request."""

    is_valid: bool
    reason: str


@dataclass(frozen=True, slots=True)
class BombStepResult:
    """State transition result after resolving movement and blast on a single turn."""

    active: bool
    detonated: bool
    remaining_turns: int
    blast_bb: int
    new_trails_bb: int
    new_obstacles_bb: int
    my_eliminated: bool
    opp_eliminated: bool


@dataclass(frozen=True, slots=True)
class ExplosionConsequences:
    """Tactical impact assessment of a bomb exploding at ``bomb_idx``."""

    blast_bb: int
    my_in_blast: bool
    opp_in_blast: bool
    trails_cleared_count: int
    obstacles_in_blast_count: int
    my_reachable_before: int
    my_reachable_after: int
    opp_reachable_before: int
    opp_reachable_after: int
    territory_delta: int


@dataclass(frozen=True, slots=True)
class EscapeAnalysis:
    """Bitboard escape-route analysis over a bomb's fuse duration."""

    can_escape: bool
    min_escape_steps: int
    safe_terminal_cells: int
    uncontested_safe_cells: int
    post_blast_mobility_max: int
    safe_dest_mask: int


@dataclass(frozen=True, slots=True)
class MobilityProfile:
    """Mobility and forced-movement analysis for an agent position."""

    legal_moves: int
    safe_moves: int
    reachable_cells: int
    corridor_moves: int
    is_dead_end: bool
    is_narrow_corridor: bool
    single_viable_route: bool
    reachable_bb: int


@dataclass(frozen=True, slots=True)
class BombEvaluation:
    """Combined tactical evaluation of placing a bomb with ``countdown``."""

    countdown: int
    is_legal: bool
    is_safe: bool
    score: float
    escape: EscapeAnalysis
    opp_trapped_prob: float
    territory_gain: int
    reason: str


# ---------------------------------------------------------------------------
# Fast Bitboard Reachability Helpers
# ---------------------------------------------------------------------------


def flood_fill_bb(start_idx: int, blocked_bb: int, max_steps: int = NUM_CELLS) -> int:
    """Return bitboard of cells reachable from ``start_idx`` (excluding ``start_idx``).

    Operates purely on 81-bit integers with zero object allocation.
    """
    passable = (~blocked_bb) & FULL_BOARD_MASK
    frontier = NEIGHBOR_MASKS[start_idx] & passable
    visited = frontier
    steps = 1
    while frontier and steps < max_steps:
        nxt = expand_neighbors(frontier) & passable & ~visited
        if not nxt:
            break
        visited |= nxt
        frontier = nxt
        steps += 1
    return visited


def min_distance_bb(src_idx: int, target_mask: int, blocked_bb: int, max_steps: int = NUM_CELLS) -> int:
    """Return minimum Chebyshev step distance from ``src_idx`` to any bit in ``target_mask``, or -1."""
    if not target_mask:
        return -1
    if (1 << src_idx) & target_mask:
        return 0
    passable = (~blocked_bb) & FULL_BOARD_MASK
    frontier = NEIGHBOR_MASKS[src_idx] & passable
    visited = frontier | (1 << src_idx)
    steps = 1
    while frontier and steps <= max_steps:
        if frontier & target_mask:
            return steps
        frontier = expand_neighbors(frontier) & passable & ~visited
        visited |= frontier
        steps += 1
    return -1


# ---------------------------------------------------------------------------
# A. Bomb Placement Validation
# ---------------------------------------------------------------------------


def validate_bomb_placement(
    *,
    has_bomb: bool,
    pos_idx: int,
    countdown: int,
    obstacles_bb: int,
    trails_bb: int,
    opp_idx: int = -1,
    existing_bomb_idx: int = -1,
) -> BombValidation:
    """Validate whether placing a bomb is legal under official Isolation Arena rules."""
    if not has_bomb:
        return BombValidation(False, "Agent does not possess a bomb")
    if countdown not in BOMB_COUNTDOWNS:
        return BombValidation(False, f"Invalid countdown {countdown}; expected 2, 3, 4, or 5")
    if not (0 <= pos_idx < NUM_CELLS):
        return BombValidation(False, f"Position index {pos_idx} out of bounds")
    if existing_bomb_idx >= 0:
        return BombValidation(False, "An active bomb is already placed on the board")

    pos_bit = 1 << pos_idx
    if obstacles_bb & pos_bit:
        return BombValidation(False, "Cannot place bomb on a fixed obstacle")
    if trails_bb & pos_bit:
        return BombValidation(False, "Cannot place bomb on a trail")
    if 0 <= opp_idx < NUM_CELLS and pos_idx == opp_idx:
        return BombValidation(False, "Cannot place bomb on opponent's square")

    # Rulebook Step 1: an agent with 0 normal moves loses at turn start before Place.
    blk = blocked_mask(obstacles_bb, trails_bb, opp_idx=opp_idx, bomb_idx=existing_bomb_idx)
    if not has_legal_move(pos_idx, blk):
        return BombValidation(False, "Agent has no legal normal move at start of turn")

    return BombValidation(True, "Valid bomb placement")


# ---------------------------------------------------------------------------
# B & C. Bomb Countdown Simulation & Blast Geometry
# ---------------------------------------------------------------------------


def detonation_turn(placed_turn: int, countdown: int) -> int:
    """Return the exact turn index when a bomb placed on ``placed_turn`` explodes."""
    if countdown not in BOMB_COUNTDOWNS:
        raise ValueError(f"Invalid countdown {countdown}; expected 2..5")
    return placed_turn + countdown


def remaining_fuse(placed_turn: int, countdown: int, current_turn: int) -> int:
    """Return remaining turns until blast after movement on ``current_turn`` (0 = explodes now)."""
    return (placed_turn + countdown) - current_turn


def possible_countdowns(placed_turn: int, current_turn: int) -> tuple[int, ...]:
    """Return all countdowns in ``(2, 3, 4, 5)`` still feasible if bomb exists at ``current_turn``."""
    elapsed = current_turn - placed_turn
    return tuple(cd for cd in BOMB_COUNTDOWNS if cd >= elapsed)


def active_danger_mask(
    bomb_idx: int,
    placed_turn: int,
    current_turn: int,
    known_countdown: int | None = None,
) -> int:
    """Return ``BLAST_MASKS[bomb_idx]`` if detonation is possible on ``current_turn``, else ``0``."""
    if not (0 <= bomb_idx < NUM_CELLS):
        return 0
    if known_countdown is not None:
        return BLAST_MASKS[bomb_idx] if current_turn == placed_turn + known_countdown else 0
    elapsed = current_turn - placed_turn
    return BLAST_MASKS[bomb_idx] if elapsed in BOMB_COUNTDOWNS else 0


def apply_explosion(
    bomb_idx: int,
    trails_bb: int,
    obstacles_bb: int,
    my_idx: int,
    opp_idx: int = -1,
    *,
    destroy_obstacles: bool = False,
) -> tuple[int, int, bool, bool]:
    """Apply 3x3 blast effects on trails, (optionally) obstacles, and agent survival."""
    blast_bb = BLAST_MASKS[bomb_idx]
    new_trails_bb = trails_bb & ~blast_bb & FULL_BOARD_MASK
    new_obstacles_bb = (
        (obstacles_bb & ~blast_bb & FULL_BOARD_MASK) if destroy_obstacles else obstacles_bb
    )
    my_elim = 0 <= my_idx < NUM_CELLS and bool((1 << my_idx) & blast_bb)
    opp_elim = 0 <= opp_idx < NUM_CELLS and bool((1 << opp_idx) & blast_bb)
    return new_trails_bb, new_obstacles_bb, my_elim, opp_elim


def simulate_bomb_turn(
    *,
    bomb_idx: int,
    placed_turn: int,
    countdown: int,
    current_turn: int,
    trails_bb: int,
    obstacles_bb: int,
    my_idx_after_move: int,
    opp_idx_after_move: int = -1,
    destroy_obstacles: bool = False,
) -> BombStepResult:
    """Simulate a single turn's Step 5 (Blast) progression for an active bomb."""
    rem = (placed_turn + countdown) - current_turn
    blast_bb = BLAST_MASKS[bomb_idx]
    if rem > 0:
        return BombStepResult(
            active=True,
            detonated=False,
            remaining_turns=rem,
            blast_bb=blast_bb,
            new_trails_bb=trails_bb,
            new_obstacles_bb=obstacles_bb,
            my_eliminated=False,
            opp_eliminated=False,
        )
    if rem == 0:
        new_trails, new_obs, my_elim, opp_elim = apply_explosion(
            bomb_idx,
            trails_bb,
            obstacles_bb,
            my_idx_after_move,
            opp_idx_after_move,
            destroy_obstacles=destroy_obstacles,
        )
        return BombStepResult(
            active=False,
            detonated=True,
            remaining_turns=0,
            blast_bb=blast_bb,
            new_trails_bb=new_trails,
            new_obstacles_bb=new_obs,
            my_eliminated=my_elim,
            opp_eliminated=opp_elim,
        )
    # Already expired prior to current_turn
    return BombStepResult(
        active=False,
        detonated=False,
        remaining_turns=rem,
        blast_bb=0,
        new_trails_bb=trails_bb,
        new_obstacles_bb=obstacles_bb,
        my_eliminated=False,
        opp_eliminated=False,
    )


def evaluate_explosion_consequences(
    *,
    bomb_idx: int,
    obstacles_bb: int,
    trails_bb: int,
    my_idx: int,
    opp_idx: int = -1,
    destroy_obstacles: bool = False,
) -> ExplosionConsequences:
    """Evaluate blast impact on trails, elimination, and reachable territory."""
    blast_bb = BLAST_MASKS[bomb_idx]
    trails_cleared = (trails_bb & blast_bb).bit_count()
    obs_in_blast = (obstacles_bb & blast_bb).bit_count()

    blk_before = blocked_mask(obstacles_bb, trails_bb, opp_idx=opp_idx, bomb_idx=bomb_idx)
    my_before = flood_fill_bb(my_idx, blk_before).bit_count()
    opp_before = (
        flood_fill_bb(opp_idx, blocked_mask(obstacles_bb, trails_bb, opp_idx=my_idx, bomb_idx=bomb_idx)).bit_count()
        if 0 <= opp_idx < NUM_CELLS
        else 0
    )

    new_trails, new_obs, my_in, opp_in = apply_explosion(
        bomb_idx, trails_bb, obstacles_bb, my_idx, opp_idx, destroy_obstacles=destroy_obstacles
    )
    blk_after_my = blocked_mask(new_obs, new_trails, opp_idx=opp_idx, bomb_idx=-1)
    my_after = 0 if my_in else flood_fill_bb(my_idx, blk_after_my).bit_count()

    if 0 <= opp_idx < NUM_CELLS and not opp_in:
        blk_after_opp = blocked_mask(new_obs, new_trails, opp_idx=my_idx, bomb_idx=-1)
        opp_after = flood_fill_bb(opp_idx, blk_after_opp).bit_count()
    else:
        opp_after = 0

    delta = (my_after - my_before) - (opp_after - opp_before)
    return ExplosionConsequences(
        blast_bb=blast_bb,
        my_in_blast=my_in,
        opp_in_blast=opp_in,
        trails_cleared_count=trails_cleared,
        obstacles_in_blast_count=obs_in_blast,
        my_reachable_before=my_before,
        my_reachable_after=my_after,
        opp_reachable_before=opp_before,
        opp_reachable_after=opp_after,
        territory_delta=delta,
    )


# ---------------------------------------------------------------------------
# 3. Escape-Route Detection
# ---------------------------------------------------------------------------


def find_escape_routes(
    *,
    start_idx: int,
    bomb_idx: int,
    countdown: int,
    obstacles_bb: int,
    trails_bb: int,
    opp_idx: int = -1,
    destroy_obstacles: bool = False,
) -> EscapeAnalysis:
    """Check whether an agent at ``start_idx`` can survive ``countdown`` moves and detonation.

    Simulates step-by-step simple-path reachability from ``start_idx`` over
    ``countdown`` movement turns (since moving leaves a trail behind you),
    checking both:
    1. Being outside ``BLAST_MASKS[bomb_idx]`` at the end of turn ``T + countdown``.
    2. Retaining at least 1 legal move on turn ``T + countdown + 1`` after the
       blast clears trails inside ``BLAST_MASKS[bomb_idx]``.
    """
    if countdown not in BOMB_COUNTDOWNS:
        return EscapeAnalysis(False, -1, 0, 0, 0, 0)

    blast_bb = BLAST_MASKS[bomb_idx]
    static_blk = obstacles_bb | trails_bb | (1 << bomb_idx)
    if 0 <= opp_idx < NUM_CELLS:
        static_blk |= 1 << opp_idx

    # Exact bitboard-state DFS over short horizon (cd <= 5, branching <= 8).
    # We track (current_idx, visited_trail_mask, steps_taken).
    # Using a compact memo set of (cur_idx, visited_mask) keeps worst-case fast.
    safe_endpoints_bb = 0
    best_post_mobility = 0
    min_exit_step = 99

    post_trails_base = trails_bb & ~blast_bb & FULL_BOARD_MASK
    post_obs = (obstacles_bb & ~blast_bb & FULL_BOARD_MASK) if destroy_obstacles else obstacles_bb

    # First check optimistic simple-path existence via DFS
    seen_states: set[tuple[int, int]] = set()

    def _dfs(cur: int, step: int, added_trails: int, exited_at: int) -> None:
        nonlocal safe_endpoints_bb, best_post_mobility, min_exit_step
        cur_bit = 1 << cur
        new_exited = exited_at
        if new_exited == 99 and not (cur_bit & blast_bb):
            new_exited = step

        if step == countdown:
            if not (cur_bit & blast_bb):
                # Must also have >= 1 legal move on turn T + countdown + 1
                final_trails = (post_trails_base | (added_trails & ~blast_bb)) & FULL_BOARD_MASK
                post_blk = post_obs | final_trails
                if 0 <= opp_idx < NUM_CELLS:
                    # Conservative: opponent might not have moved off opp_idx, or moved nearby
                    post_blk |= 1 << opp_idx
                mob = count_legal_moves(cur, post_blk)
                if mob > 0:
                    safe_endpoints_bb |= cur_bit
                    if mob > best_post_mobility:
                        best_post_mobility = mob
                    if new_exited < min_exit_step:
                        min_exit_step = new_exited
            return

        # Bound pruning: if remaining steps cannot reach outside blast_bb, prune
        # Simple lower bound: distance outside blast_bb via bitboard? Max blast radius is 1 from bomb_idx.
        state_key = (cur, added_trails)
        if state_key in seen_states:
            return
        seen_states.add(state_key)

        blk = static_blk | added_trails
        next_trails = added_trails | cur_bit
        for nxt in legal_neighbor_indices(cur, blk):
            _dfs(nxt, step + 1, next_trails, new_exited)

    _dfs(start_idx, 0, 0, 99)

    if safe_endpoints_bb == 0:
        return EscapeAnalysis(False, -1, 0, 0, 0, 0)

    # Check how many safe endpoints are uncontested by opponent within `countdown` steps
    uncontested_bb = safe_endpoints_bb
    if 0 <= opp_idx < NUM_CELLS:
        opp_blk = obstacles_bb | trails_bb | (1 << bomb_idx)
        opp_reach = flood_fill_bb(opp_idx, opp_blk, max_steps=countdown) | (1 << opp_idx)
        uncontested_bb = safe_endpoints_bb & ~opp_reach

    return EscapeAnalysis(
        can_escape=True,
        min_escape_steps=min_exit_step if min_exit_step < 99 else -1,
        safe_terminal_cells=safe_endpoints_bb.bit_count(),
        uncontested_safe_cells=uncontested_bb.bit_count(),
        post_blast_mobility_max=best_post_mobility,
        safe_dest_mask=safe_endpoints_bb,
    )


def has_safe_escape(
    *,
    start_idx: int,
    bomb_idx: int,
    countdown: int,
    obstacles_bb: int,
    trails_bb: int,
    opp_idx: int = -1,
    destroy_obstacles: bool = False,
) -> bool:
    """Fast boolean check returning True if at least one survivable escape route exists."""
    return find_escape_routes(
        start_idx=start_idx,
        bomb_idx=bomb_idx,
        countdown=countdown,
        obstacles_bb=obstacles_bb,
        trails_bb=trails_bb,
        opp_idx=opp_idx,
        destroy_obstacles=destroy_obstacles,
    ).can_escape


# ---------------------------------------------------------------------------
# 4. Forced-Movement Detection
# ---------------------------------------------------------------------------


def analyze_mobility(
    *,
    pos_idx: int,
    obstacles_bb: int,
    trails_bb: int,
    other_idx: int = -1,
    placed_bomb_idx: int = -1,
    placed_turn: int = -1,
    current_turn: int = 0,
    known_countdown: int | None = None,
) -> MobilityProfile:
    """Analyze legal moves, safe moves, corridor structure, and reachable space."""
    blk = blocked_mask(obstacles_bb, trails_bb, opp_idx=other_idx, bomb_idx=placed_bomb_idx)
    legal_neighbors = legal_neighbor_indices(pos_idx, blk)
    legal_cnt = len(legal_neighbors)

    danger_bb = (
        active_danger_mask(placed_bomb_idx, placed_turn, current_turn, known_countdown)
        if placed_bomb_idx >= 0 and placed_turn >= 0
        else 0
    )

    safe_cnt = 0
    corridor_cnt = 0
    pos_bit = 1 << pos_idx
    for nxt in legal_neighbors:
        if not ((1 << nxt) & danger_bb):
            safe_cnt += 1
        # Next turn's mobility from nxt (accounting for pos_idx becoming a trail)
        onward = count_legal_moves(nxt, blk | pos_bit)
        if onward <= 1:
            corridor_cnt += 1

    reach_bb = flood_fill_bb(pos_idx, blk)
    reach_cnt = reach_bb.bit_count()

    return MobilityProfile(
        legal_moves=legal_cnt,
        safe_moves=safe_cnt,
        reachable_cells=reach_cnt,
        corridor_moves=corridor_cnt,
        is_dead_end=(legal_cnt <= 1 or reach_cnt <= 2),
        is_narrow_corridor=(legal_cnt > 0 and corridor_cnt == legal_cnt),
        single_viable_route=(safe_cnt <= 1),
        reachable_bb=reach_bb,
    )


def can_escape_bomb_zone(
    *,
    agent_idx: int,
    bomb_idx: int,
    countdown: int,
    obstacles_bb: int,
    trails_bb: int,
    other_idx: int = -1,
) -> bool:
    """Return True if an agent at ``agent_idx`` has any ``countdown``-step escape out of ``BLAST_MASKS[bomb_idx]``."""
    return has_safe_escape(
        start_idx=agent_idx,
        bomb_idx=bomb_idx,
        countdown=countdown,
        obstacles_bb=obstacles_bb,
        trails_bb=trails_bb,
        opp_idx=other_idx,
    )


# ---------------------------------------------------------------------------
# 5. Bomb Trap & Tactical Placement Evaluation
# ---------------------------------------------------------------------------


def evaluate_bomb_placement(
    *,
    my_idx: int,
    countdown: int,
    has_bomb: bool,
    obstacles_bb: int,
    trails_bb: int,
    opp_idx: int = -1,
    existing_bomb_idx: int = -1,
    destroy_obstacles: bool = False,
) -> BombEvaluation:
    """Score placing a bomb on ``my_idx`` with ``countdown`` turns until detonation.

    - Rejects invalid placements and any placement with no self-escape route.
    - Never fabricates opponent location when ``opp_idx == -1`` (outside FOV).
    - Evaluates opponent trap probability using actual countdown & escape timing.
    """
    val = validate_bomb_placement(
        has_bomb=has_bomb,
        pos_idx=my_idx,
        countdown=countdown,
        obstacles_bb=obstacles_bb,
        trails_bb=trails_bb,
        opp_idx=opp_idx,
        existing_bomb_idx=existing_bomb_idx,
    )
    if not val.is_valid:
        return BombEvaluation(
            countdown=countdown,
            is_legal=False,
            is_safe=False,
            score=-10_000.0,
            escape=EscapeAnalysis(False, -1, 0, 0, 0, 0),
            opp_trapped_prob=0.0,
            territory_gain=0,
            reason=val.reason,
        )

    escape = find_escape_routes(
        start_idx=my_idx,
        bomb_idx=my_idx,
        countdown=countdown,
        obstacles_bb=obstacles_bb,
        trails_bb=trails_bb,
        opp_idx=opp_idx,
        destroy_obstacles=destroy_obstacles,
    )
    if not escape.can_escape:
        return BombEvaluation(
            countdown=countdown,
            is_legal=True,
            is_safe=False,
            score=-9_000.0,
            escape=escape,
            opp_trapped_prob=0.0,
            territory_gain=-100,
            reason="Self-elimination risk: no survivable escape route",
        )

    # Evaluate territory change from clearing trails inside 3x3 blast
    conseq = evaluate_explosion_consequences(
        bomb_idx=my_idx,
        obstacles_bb=obstacles_bb,
        trails_bb=trails_bb,
        my_idx=my_idx,
        opp_idx=opp_idx,
        destroy_obstacles=destroy_obstacles,
    )
    # Note: conseq.my_in_blast is True because my_idx == bomb_idx right now;
    # compute post-blast space from our best safe endpoint instead.
    blast_bb = BLAST_MASKS[my_idx]
    post_trails = trails_bb & ~blast_bb & FULL_BOARD_MASK
    post_obs = (obstacles_bb & ~blast_bb & FULL_BOARD_MASK) if destroy_obstacles else obstacles_bb
    blk_before = blocked_mask(obstacles_bb, trails_bb, opp_idx=opp_idx)
    my_space_before = flood_fill_bb(my_idx, blk_before).bit_count()

    # Estimate post-blast reachable territory from safe endpoints
    safe_mask = escape.safe_dest_mask
    best_post_space = 0
    tmp = safe_mask
    while tmp:
        lsb = tmp & -tmp
        ep_idx = lsb.bit_length() - 1
        ep_space = flood_fill_bb(
            ep_idx,
            blocked_mask(post_obs, post_trails, opp_idx=opp_idx),
        ).bit_count()
        if ep_space > best_post_space:
            best_post_space = ep_space
        tmp ^= lsb
    territory_gain = best_post_space - my_space_before

    # Opponent trap probability (ONLY when opp_idx is known!)
    opp_trapped_prob = 0.0
    if 0 <= opp_idx < NUM_CELLS:
        # Can opponent escape the 3x3 blast zone in `countdown` steps?
        opp_escape = find_escape_routes(
            start_idx=opp_idx,
            bomb_idx=my_idx,
            countdown=countdown,
            obstacles_bb=obstacles_bb,
            trails_bb=trails_bb,
            opp_idx=my_idx,
            destroy_obstacles=destroy_obstacles,
        )
        if not opp_escape.can_escape:
            # Verify opponent can't trivially outrun a non-adjacent bomb: if they have
            # zero survivable paths outside blast_bb at step `countdown`, high trap!
            opp_trapped_prob = 1.0
        else:
            # Partial trap pressure if opponent has very few safe endpoints
            if opp_escape.safe_terminal_cells == 1:
                opp_trapped_prob = 0.45
            elif opp_escape.safe_terminal_cells <= 3:
                opp_trapped_prob = 0.20

    # Risk penalty if our escape relies exclusively on opponent-contested cells
    risk_penalty = 0.0
    if escape.uncontested_safe_cells == 0:
        risk_penalty += 25.0
    if escape.safe_terminal_cells == 1:
        risk_penalty += 12.0
    if escape.post_blast_mobility_max <= 1:
        risk_penalty += 15.0

    score = (
        opp_trapped_prob * 120.0
        + territory_gain * 4.0
        + conseq.trails_cleared_count * 2.0
        + min(escape.uncontested_safe_cells, 8) * 1.5
        - risk_penalty
        - 8.0  # Opportunity cost of spending the one-time bomb & staying in place 1 turn
    )

    reason = (
        f"safe_cells={escape.safe_terminal_cells}, uncontested={escape.uncontested_safe_cells}, "
        f"opp_trap={opp_trapped_prob:.2f}, territory_gain={territory_gain}"
    )
    return BombEvaluation(
        countdown=countdown,
        is_legal=True,
        is_safe=True,
        score=score,
        escape=escape,
        opp_trapped_prob=opp_trapped_prob,
        territory_gain=territory_gain,
        reason=reason,
    )


def score_bomb_placements(
    *,
    my_idx: int,
    has_bomb: bool,
    obstacles_bb: int,
    trails_bb: int,
    opp_idx: int = -1,
    existing_bomb_idx: int = -1,
    destroy_obstacles: bool = False,
) -> list[BombEvaluation]:
    """Evaluate all four valid countdowns ``(2, 3, 4, 5)`` and sort best-first."""
    evals = [
        evaluate_bomb_placement(
            my_idx=my_idx,
            countdown=cd,
            has_bomb=has_bomb,
            obstacles_bb=obstacles_bb,
            trails_bb=trails_bb,
            opp_idx=opp_idx,
            existing_bomb_idx=existing_bomb_idx,
            destroy_obstacles=destroy_obstacles,
        )
        for cd in BOMB_COUNTDOWNS
    ]
    evals.sort(key=lambda e: e.score, reverse=True)
    return evals
