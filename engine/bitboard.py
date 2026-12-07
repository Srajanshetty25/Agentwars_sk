"""Pure-Python 81-bit bitboard foundation for AgentWars: Isolation Arena.

Board layout (9 rows x 9 columns = 81 cells):
    index = row * 9 + col,  bit = 1 << index
    - row 0 is the northernmost row; row 8 is the southernmost row.
    - col 0 is the westernmost col; col 8 is the easternmost col.
    - Centre (4, 4) corresponds to index 40 (bit 1 << 40).

All masks and shifts are bounded strictly within the 81-bit board mask
``FULL_BOARD_MASK = (1 << 81) - 1`` with explicit column masks to guarantee
no horizontal or diagonal row/column wrapping.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Literal

Coord = tuple[int, int]
Direction = Literal["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

BOARD_SIZE: int = 9
NUM_CELLS: int = BOARD_SIZE * BOARD_SIZE  # 81
CENTRE: Coord = (4, 4)
FULL_BOARD_MASK: int = (1 << NUM_CELLS) - 1

DIRECTIONS: tuple[Direction, ...] = (
    "N",
    "NE",
    "E",
    "SE",
    "S",
    "SW",
    "W",
    "NW",
)

DIR_DELTAS: dict[Direction, tuple[int, int]] = {
    "N": (-1, 0),
    "NE": (-1, 1),
    "E": (0, 1),
    "SE": (1, 1),
    "S": (1, 0),
    "SW": (1, -1),
    "W": (0, -1),
    "NW": (-1, -1),
}

CENTRE_INDEX: int = CENTRE[0] * BOARD_SIZE + CENTRE[1]  # 40
CENTRE_BIT: int = 1 << CENTRE_INDEX


def _build_col_mask(col: int) -> int:
    mask = 0
    for r in range(BOARD_SIZE):
        mask |= 1 << (r * BOARD_SIZE + col)
    return mask


COL_0_MASK: int = _build_col_mask(0)
COL_8_MASK: int = _build_col_mask(BOARD_SIZE - 1)
ROW_0_MASK: int = (1 << BOARD_SIZE) - 1
ROW_8_MASK: int = ROW_0_MASK << ((BOARD_SIZE - 1) * BOARD_SIZE)

NOT_COL_0_MASK: int = FULL_BOARD_MASK ^ COL_0_MASK
NOT_COL_8_MASK: int = FULL_BOARD_MASK ^ COL_8_MASK


# ---------------------------------------------------------------------------
# Coordinate <-> Bit Index / Bitmask Conversions
# ---------------------------------------------------------------------------


def in_bounds(row: int, col: int) -> bool:
    """Return True if ``(row, col)`` is inside the 9x9 board."""
    return 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE


def coord_to_index(row: int, col: int) -> int:
    """Convert ``(row, col)`` to a flat bit index in ``0..80``."""
    if not (0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE):
        raise ValueError(f"Coordinate ({row}, {col}) is out of 9x9 bounds")
    return row * BOARD_SIZE + col


def index_to_coord(index: int) -> Coord:
    """Convert a flat bit index in ``0..80`` back to ``(row, col)``."""
    if not (0 <= index < NUM_CELLS):
        raise ValueError(f"Bit index {index} is out of 0..80 bounds")
    return (index // BOARD_SIZE, index % BOARD_SIZE)


def coord_to_bit(row: int, col: int) -> int:
    """Convert ``(row, col)`` into a single-bit 81-bit integer mask."""
    return 1 << coord_to_index(row, col)


def bit_to_index(bit: int) -> int:
    """Convert a non-zero single-bit mask into its flat bit index ``0..80``."""
    if bit <= 0 or (bit & (bit - 1)) != 0 or bit > FULL_BOARD_MASK:
        raise ValueError(f"Expected a single-bit 81-bit mask, got {bit!r}")
    return bit.bit_length() - 1


def bit_to_coord(bit: int) -> Coord:
    """Convert a non-zero single-bit mask back into ``(row, col)``."""
    return index_to_coord(bit_to_index(bit))


def coords_to_bitboard(coords: Iterable[Coord]) -> int:
    """Build an 81-bit bitboard from an iterable of ``(row, col)`` coordinates."""
    bb = 0
    for r, c in coords:
        bb |= 1 << coord_to_index(r, c)
    return bb


def bitboard_to_coords(bb: int) -> list[Coord]:
    """Extract all occupied ``(row, col)`` coordinates from a bitboard."""
    masked = bb & FULL_BOARD_MASK
    coords: list[Coord] = []
    while masked:
        lsb = masked & -masked
        idx = lsb.bit_length() - 1
        coords.append((idx // BOARD_SIZE, idx % BOARD_SIZE))
        masked ^= lsb
    return coords


def iter_bits(bb: int) -> Iterator[int]:
    """Yield each individual set bit ``(1 << idx)`` in ascending index order."""
    masked = bb & FULL_BOARD_MASK
    while masked:
        lsb = masked & -masked
        yield lsb
        masked ^= lsb


def iter_indices(bb: int) -> Iterator[int]:
    """Yield each set bit index ``0..80`` in ascending order."""
    masked = bb & FULL_BOARD_MASK
    while masked:
        lsb = masked & -masked
        yield lsb.bit_length() - 1
        masked ^= lsb


# ---------------------------------------------------------------------------
# Basic Bitboard Cell & Set Operations
# ---------------------------------------------------------------------------


def set_cell(bb: int, row: int, col: int) -> int:
    """Return a bitboard with ``(row, col)`` marked occupied."""
    return (bb & FULL_BOARD_MASK) | (1 << coord_to_index(row, col))


def clear_cell(bb: int, row: int, col: int) -> int:
    """Return a bitboard with ``(row, col)`` cleared."""
    return (bb & FULL_BOARD_MASK) & ~(1 << coord_to_index(row, col))


def is_occupied(bb: int, row: int, col: int) -> bool:
    """Return True if ``(row, col)`` is set in ``bb``."""
    return bool((bb & FULL_BOARD_MASK) & (1 << coord_to_index(row, col)))


def combine_boards(bb_a: int, bb_b: int) -> int:
    """Return the bitwise union of two 81-bit bitboards."""
    return (bb_a | bb_b) & FULL_BOARD_MASK


def intersect_boards(bb_a: int, bb_b: int) -> int:
    """Return the bitwise intersection of two 81-bit bitboards."""
    return (bb_a & bb_b) & FULL_BOARD_MASK


def empty_cells(occupied_bb: int) -> int:
    """Return a bitboard of all unoccupied cells on the 9x9 board."""
    return FULL_BOARD_MASK ^ (occupied_bb & FULL_BOARD_MASK)


def count_cells(bb: int) -> int:
    """Count the number of set cells in ``bb`` within the 81-bit board."""
    return (bb & FULL_BOARD_MASK).bit_count()


# ---------------------------------------------------------------------------
# Directional Bitwise Shift Operations (8 Compass Directions)
# ---------------------------------------------------------------------------


def shift_north(bb: int) -> int:
    """Shift all bits one row North (row - 1); clips row 0."""
    return (bb & FULL_BOARD_MASK) >> BOARD_SIZE


def shift_south(bb: int) -> int:
    """Shift all bits one row South (row + 1); clips row 8."""
    return ((bb & FULL_BOARD_MASK) << BOARD_SIZE) & FULL_BOARD_MASK


def shift_east(bb: int) -> int:
    """Shift all bits one column East (col + 1); prevents col 8 -> col 0 wrap."""
    return ((bb & NOT_COL_8_MASK) << 1) & FULL_BOARD_MASK


def shift_west(bb: int) -> int:
    """Shift all bits one column West (col - 1); prevents col 0 -> col 8 wrap."""
    return (bb & NOT_COL_0_MASK) >> 1


def shift_north_east(bb: int) -> int:
    """Shift all bits one step North-East (row - 1, col + 1) without wrapping."""
    return (bb & NOT_COL_8_MASK) >> (BOARD_SIZE - 1)


def shift_north_west(bb: int) -> int:
    """Shift all bits one step North-West (row - 1, col - 1) without wrapping."""
    return (bb & NOT_COL_0_MASK) >> (BOARD_SIZE + 1)


def shift_south_east(bb: int) -> int:
    """Shift all bits one step South-East (row + 1, col + 1) without wrapping."""
    return ((bb & NOT_COL_8_MASK) << (BOARD_SIZE + 1)) & FULL_BOARD_MASK


def shift_south_west(bb: int) -> int:
    """Shift all bits one step South-West (row + 1, col - 1) without wrapping."""
    return ((bb & NOT_COL_0_MASK) << (BOARD_SIZE - 1)) & FULL_BOARD_MASK


SHIFT_FN_BY_DIR: dict[Direction, Callable[[int], int]] = {
    "N": shift_north,
    "NE": shift_north_east,
    "E": shift_east,
    "SE": shift_south_east,
    "S": shift_south,
    "SW": shift_south_west,
    "W": shift_west,
    "NW": shift_north_west,
}


def shift_direction(bb: int, direction: Direction) -> int:
    """Shift all bits in ``bb`` one cell in the given compass ``direction``."""
    fn = SHIFT_FN_BY_DIR.get(direction)
    if fn is None:
        raise ValueError(f"Invalid direction {direction!r}; expected one of {DIRECTIONS}")
    return fn(bb)


def expand_neighbors(bb: int) -> int:
    """Return a bitboard of all cells adjacent (8-way) to any cell in ``bb``.

    Note: If ``bb`` contains multiple adjacent cells, a cell in ``bb`` may also
    be adjacent to another cell in ``bb`` and therefore appear in the output.
    For a single-cell mask ``b``, ``expand_neighbors(b)`` contains strictly the
    3, 5, or 8 neighboring cells around ``b``.
    """
    masked = bb & FULL_BOARD_MASK
    east = (masked & NOT_COL_8_MASK) << 1
    west = (masked & NOT_COL_0_MASK) >> 1
    horiz_span = masked | east | west
    north_row = horiz_span >> BOARD_SIZE
    south_row = (horiz_span << BOARD_SIZE) & FULL_BOARD_MASK
    return (east | west | north_row | south_row) & FULL_BOARD_MASK


def step_coord(row: int, col: int, direction: Direction) -> Coord | None:
    """Return ``(nr, nc)`` one step in ``direction`` if inside bounds, else ``None``."""
    delta = DIR_DELTAS.get(direction)
    if delta is None:
        raise ValueError(f"Invalid direction {direction!r}; expected one of {DIRECTIONS}")
    nr = row + delta[0]
    nc = col + delta[1]
    if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
        return (nr, nc)
    return None


# ---------------------------------------------------------------------------
# Precomputed Masks (8-Neighbors, 5x5 Vision Window, 3x3 Bomb Blast Area)
# ---------------------------------------------------------------------------


def _build_square_mask(center_row: int, center_col: int, radius: int, include_center: bool) -> int:
    mask = 0
    r_min = max(0, center_row - radius)
    r_max = min(BOARD_SIZE - 1, center_row + radius)
    c_min = max(0, center_col - radius)
    c_max = min(BOARD_SIZE - 1, center_col + radius)
    for r in range(r_min, r_max + 1):
        for c in range(c_min, c_max + 1):
            if not include_center and r == center_row and c == center_col:
                continue
            mask |= 1 << (r * BOARD_SIZE + c)
    return mask


NEIGHBOR_MASKS: tuple[int, ...] = tuple(
    _build_square_mask(idx // BOARD_SIZE, idx % BOARD_SIZE, radius=1, include_center=False)
    for idx in range(NUM_CELLS)
)

VISION_MASKS: tuple[int, ...] = tuple(
    _build_square_mask(idx // BOARD_SIZE, idx % BOARD_SIZE, radius=2, include_center=True)
    for idx in range(NUM_CELLS)
)

BLAST_MASKS: tuple[int, ...] = tuple(
    _build_square_mask(idx // BOARD_SIZE, idx % BOARD_SIZE, radius=1, include_center=True)
    for idx in range(NUM_CELLS)
)


def neighbors_mask(row: int, col: int) -> int:
    """Return the precomputed 8-neighbor bitmask for ``(row, col)``."""
    return NEIGHBOR_MASKS[coord_to_index(row, col)]


def vision_mask_index(index: int) -> int:
    """Return the 5x5 vision window mask (``|dr| <= 2, |dc| <= 2``) for ``index``."""
    if not (0 <= index < NUM_CELLS):
        raise ValueError(f"Bit index {index} is out of 0..80 bounds")
    return VISION_MASKS[index]


def vision_mask(row: int, col: int) -> int:
    """Return the 5x5 vision window mask centered at ``(row, col)``."""
    return VISION_MASKS[coord_to_index(row, col)]


def blast_mask_index(index: int) -> int:
    """Return the 3x3 bomb blast mask (``|dr| <= 1, |dc| <= 1``) for ``index``."""
    if not (0 <= index < NUM_CELLS):
        raise ValueError(f"Bit index {index} is out of 0..80 bounds")
    return BLAST_MASKS[index]


def blast_mask(row: int, col: int) -> int:
    """Return the 3x3 bomb blast mask centered at ``(row, col)``."""
    return BLAST_MASKS[coord_to_index(row, col)]


# ---------------------------------------------------------------------------
# Human-Readable 9x9 Formatting
# ---------------------------------------------------------------------------


def format_board(
    occupied_bb: int = 0,
    *,
    obstacles_bb: int = 0,
    trails_bb: int = 0,
    agent_a: Coord | None = None,
    agent_b: Coord | None = None,
    placed_bomb: Coord | None = None,
    pickup_active: bool = False,
) -> str:
    """Render a readable 9x9 ASCII board diagram.

    Precedence per square when multiple layers are supplied:
    ``A`` / ``B`` > ``*`` (placed bomb) > ``#`` (obstacle) > ``x`` (trail) >
    ``o`` (generic occupied bit) > ``P`` (centre bomb pickup) > ``.`` (empty).
    """
    occ = occupied_bb & FULL_BOARD_MASK
    obs = obstacles_bb & FULL_BOARD_MASK
    trl = trails_bb & FULL_BOARD_MASK

    lines = ["  0 1 2 3 4 5 6 7 8"]
    for r in range(BOARD_SIZE):
        row_chars: list[str] = []
        for c in range(BOARD_SIZE):
            coord = (r, c)
            bit = 1 << (r * BOARD_SIZE + c)
            if agent_a == coord and agent_b == coord:
                ch = "&"
            elif agent_a == coord:
                ch = "A"
            elif agent_b == coord:
                ch = "B"
            elif placed_bomb == coord:
                ch = "*"
            elif obs & bit:
                ch = "#"
            elif trl & bit:
                ch = "x"
            elif occ & bit:
                ch = "o"
            elif pickup_active and coord == CENTRE:
                ch = "P"
            else:
                ch = "."
            row_chars.append(ch)
        lines.append(f"{r} " + " ".join(row_chars))
    return "\n".join(lines)
