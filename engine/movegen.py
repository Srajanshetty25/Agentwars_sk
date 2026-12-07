"""High-performance bitboard legal move generation for AgentWars.

Fixes the known SDK quirk in ``client.board.simulate_move()`` where
``state.placed.pos`` (an active placed bomb) is not filtered out. All functions
here explicitly treat obstacle, trail, opponent, and placed-bomb positions as
impassable.
"""

from __future__ import annotations

from typing import Any

from engine.bitboard import (
    BOARD_SIZE,
    DIR_DELTAS,
    DIRECTIONS,
    FULL_BOARD_MASK,
    NEIGHBOR_MASKS,
    NUM_CELLS,
    Coord,
    Direction,
    coord_to_index,
    coords_to_bitboard,
)

# Precomputed per-cell neighbor tuples: (direction_index, direction_name, target_idx, target_bit)
_NeighborEntry = tuple[int, Direction, int, int]

NEIGHBOR_TRANSITIONS: tuple[tuple[_NeighborEntry, ...], ...] = tuple(
    tuple(
        (
            dir_idx,
            direction,
            (idx // BOARD_SIZE + DIR_DELTAS[direction][0]) * BOARD_SIZE
            + (idx % BOARD_SIZE + DIR_DELTAS[direction][1]),
            1
            << (
                (idx // BOARD_SIZE + DIR_DELTAS[direction][0]) * BOARD_SIZE
                + (idx % BOARD_SIZE + DIR_DELTAS[direction][1])
            ),
        )
        for dir_idx, direction in enumerate(DIRECTIONS)
        if 0 <= (idx // BOARD_SIZE + DIR_DELTAS[direction][0]) < BOARD_SIZE
        and 0 <= (idx % BOARD_SIZE + DIR_DELTAS[direction][1]) < BOARD_SIZE
    )
    for idx in range(NUM_CELLS)
)

# Direct (idx, dir_idx) -> target_idx (-1 if out of bounds)
DIR_TO_INDEX: dict[Direction, int] = {d: i for i, d in enumerate(DIRECTIONS)}

STEP_INDEX_TABLE: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        (
            (idx // BOARD_SIZE + DIR_DELTAS[d][0]) * BOARD_SIZE
            + (idx % BOARD_SIZE + DIR_DELTAS[d][1])
        )
        if (
            0 <= (idx // BOARD_SIZE + DIR_DELTAS[d][0]) < BOARD_SIZE
            and 0 <= (idx % BOARD_SIZE + DIR_DELTAS[d][1]) < BOARD_SIZE
        )
        else -1
        for d in DIRECTIONS
    )
    for idx in range(NUM_CELLS)
)


def blocked_mask(
    obstacles_bb: int,
    trails_bb: int,
    opp_idx: int = -1,
    bomb_idx: int = -1,
) -> int:
    """Combine obstacles, trails, opponent, and placed bomb into one 81-bit mask."""
    bb = (obstacles_bb | trails_bb) & FULL_BOARD_MASK
    if 0 <= opp_idx < NUM_CELLS:
        bb |= 1 << opp_idx
    if 0 <= bomb_idx < NUM_CELLS:
        bb |= 1 << bomb_idx
    return bb


def legal_dest_mask(pos_idx: int, blocked_bb: int) -> int:
    """Return an 81-bit mask of all legal neighboring destination cells from ``pos_idx``."""
    return NEIGHBOR_MASKS[pos_idx] & ~blocked_bb & FULL_BOARD_MASK


def has_legal_move(pos_idx: int, blocked_bb: int) -> bool:
    """Return True if at least one legal movement destination exists from ``pos_idx``."""
    return (NEIGHBOR_MASKS[pos_idx] & ~blocked_bb) != 0


def count_legal_moves(pos_idx: int, blocked_bb: int) -> int:
    """Count legal movement directions from ``pos_idx`` in O(1)."""
    return (NEIGHBOR_MASKS[pos_idx] & ~blocked_bb).bit_count()


def neighbor_indices(pos_idx: int) -> list[int]:
    """Return all in-bounds neighboring bit indices (ignoring blockers)."""
    return [t_idx for _, _, t_idx, _ in NEIGHBOR_TRANSITIONS[pos_idx]]


def neighbor_coords(row: int, col: int) -> list[Coord]:
    """Return all in-bounds neighboring ``(row, col)`` positions."""
    idx = coord_to_index(row, col)
    return [(t_idx // BOARD_SIZE, t_idx % BOARD_SIZE) for _, _, t_idx, _ in NEIGHBOR_TRANSITIONS[idx]]


def is_legal_move_idx(pos_idx: int, direction: Direction, blocked_bb: int) -> int:
    """Return target bit index ``0..80`` if ``direction`` is legal, else ``-1``."""
    dir_idx = DIR_TO_INDEX.get(direction)
    if dir_idx is None:
        return -1
    target_idx = STEP_INDEX_TABLE[pos_idx][dir_idx]
    if target_idx < 0:
        return -1
    if (blocked_bb >> target_idx) & 1:
        return -1
    return target_idx


def legal_neighbor_indices(pos_idx: int, blocked_bb: int) -> list[int]:
    """Return legal neighboring bit indices from ``pos_idx`` given ``blocked_bb``."""
    return [
        t_idx
        for _, _, t_idx, t_bit in NEIGHBOR_TRANSITIONS[pos_idx]
        if not (blocked_bb & t_bit)
    ]


def legal_move_directions(pos_idx: int, blocked_bb: int) -> list[Direction]:
    """Return legal compass directions from ``pos_idx`` in canonical ``DIRECTIONS`` order."""
    return [
        direction
        for _, direction, _, t_bit in NEIGHBOR_TRANSITIONS[pos_idx]
        if not (blocked_bb & t_bit)
    ]


def legal_move_pairs(pos_idx: int, blocked_bb: int) -> list[tuple[Direction, int]]:
    """Return ``(direction, target_idx)`` pairs for all legal moves from ``pos_idx``."""
    return [
        (direction, t_idx)
        for _, direction, t_idx, t_bit in NEIGHBOR_TRANSITIONS[pos_idx]
        if not (blocked_bb & t_bit)
    ]


def legal_moves_from_coords(
    pos: Coord,
    obstacles_bb: int,
    trails_bb: int,
    opp_pos: Coord | None = None,
    placed_bomb_pos: Coord | None = None,
) -> list[Direction]:
    """Compute legal move directions using coordinates and bitboard layers."""
    pos_idx = coord_to_index(pos[0], pos[1])
    opp_idx = coord_to_index(opp_pos[0], opp_pos[1]) if opp_pos is not None else -1
    bomb_idx = (
        coord_to_index(placed_bomb_pos[0], placed_bomb_pos[1])
        if placed_bomb_pos is not None
        else -1
    )
    blk = blocked_mask(obstacles_bb, trails_bb, opp_idx=opp_idx, bomb_idx=bomb_idx)
    return legal_move_directions(pos_idx, blk)


def legal_moves_from_board_state(board: Any) -> list[Direction]:
    """Safe drop-in replacement for ``client.board.BoardState.legal_moves()``.

    Explicitly blocks ``board.placed.pos`` in addition to obstacles, trails,
    bounds, and visible opponent position.
    """
    obstacles_bb = coords_to_bitboard(board.obstacles)
    trails_bb = coords_to_bitboard(board.trails)
    placed_pos = board.placed.pos if getattr(board, "placed", None) is not None else None
    return legal_moves_from_coords(
        pos=board.pos,
        obstacles_bb=obstacles_bb,
        trails_bb=trails_bb,
        opp_pos=board.opp,
        placed_bomb_pos=placed_pos,
    )
