"""Comprehensive unit tests for the 81-bit bitboard engine."""

from __future__ import annotations

import random
import unittest

from engine.bitboard import (
    BLAST_MASKS,
    BOARD_SIZE,
    CENTRE,
    CENTRE_BIT,
    CENTRE_INDEX,
    COL_0_MASK,
    COL_8_MASK,
    DIR_DELTAS,
    DIRECTIONS,
    FULL_BOARD_MASK,
    NEIGHBOR_MASKS,
    NUM_CELLS,
    ROW_0_MASK,
    ROW_8_MASK,
    VISION_MASKS,
    Coord,
    bit_to_coord,
    bit_to_index,
    bitboard_to_coords,
    blast_mask,
    blast_mask_index,
    clear_cell,
    combine_boards,
    coord_to_bit,
    coord_to_index,
    coords_to_bitboard,
    count_cells,
    empty_cells,
    expand_neighbors,
    format_board,
    in_bounds,
    index_to_coord,
    intersect_boards,
    is_occupied,
    iter_bits,
    iter_indices,
    neighbors_mask,
    set_cell,
    shift_direction,
    shift_east,
    shift_north,
    shift_north_east,
    shift_north_west,
    shift_south,
    shift_south_east,
    shift_south_west,
    shift_west,
    step_coord,
    vision_mask,
    vision_mask_index,
)


def _reference_shift(coords: set[Coord], dr: int, dc: int) -> set[Coord]:
    out: set[Coord] = set()
    for r, c in coords:
        nr, nc = r + dr, c + dc
        if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
            out.add((nr, nc))
    return out


class TestCoordinateAndBitConversions(unittest.TestCase):
    def test_all_81_coordinates_roundtrip(self) -> None:
        seen_indices: set[int] = set()
        seen_bits: set[int] = set()
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                self.assertTrue(in_bounds(r, c))
                idx = coord_to_index(r, c)
                self.assertEqual(idx, r * 9 + c)
                self.assertNotIn(idx, seen_indices)
                seen_indices.add(idx)

                self.assertEqual(index_to_coord(idx), (r, c))

                bit = coord_to_bit(r, c)
                self.assertNotIn(bit, seen_bits)
                seen_bits.add(bit)
                self.assertEqual(bit_to_index(bit), idx)
                self.assertEqual(bit_to_coord(bit), (r, c))

        self.assertEqual(len(seen_indices), 81)
        self.assertEqual(sum(seen_bits), FULL_BOARD_MASK)

    def test_corners_edges_and_centre(self) -> None:
        self.assertEqual(coord_to_index(0, 0), 0)
        self.assertEqual(coord_to_index(0, 8), 8)
        self.assertEqual(coord_to_index(8, 0), 72)
        self.assertEqual(coord_to_index(8, 8), 80)

        self.assertEqual(CENTRE, (4, 4))
        self.assertEqual(coord_to_index(*CENTRE), CENTRE_INDEX)
        self.assertEqual(CENTRE_INDEX, 40)
        self.assertEqual(coord_to_bit(*CENTRE), CENTRE_BIT)

    def test_out_of_bounds_raises(self) -> None:
        invalid_coords = [(-1, 0), (0, -1), (9, 0), (0, 9), (9, 9), (-5, 12)]
        for r, c in invalid_coords:
            self.assertFalse(in_bounds(r, c))
            with self.assertRaises(ValueError):
                coord_to_index(r, c)
            with self.assertRaises(ValueError):
                coord_to_bit(r, c)

        for idx in (-1, 81, 100):
            with self.assertRaises(ValueError):
                index_to_coord(idx)

        for bad_bit in (0, -1, 0b11, 1 << 81):
            with self.assertRaises(ValueError):
                bit_to_index(bad_bit)


class TestBasicBitboardOperations(unittest.TestCase):
    def test_set_clear_and_is_occupied(self) -> None:
        bb = 0
        for corner in ((0, 0), (0, 8), (8, 0), (8, 8)):
            self.assertFalse(is_occupied(bb, *corner))
            bb = set_cell(bb, *corner)
            self.assertTrue(is_occupied(bb, *corner))
        self.assertEqual(count_cells(bb), 4)

        # Idempotent set
        bb2 = set_cell(bb, 0, 0)
        self.assertEqual(bb2, bb)

        # Clear cell
        bb = clear_cell(bb, 0, 8)
        self.assertFalse(is_occupied(bb, 0, 8))
        self.assertTrue(is_occupied(bb, 0, 0))
        self.assertEqual(count_cells(bb), 3)

        # Clearing already empty cell is safe
        self.assertEqual(clear_cell(bb, 4, 4), bb)

    def test_combine_intersect_empty_and_count(self) -> None:
        a = coords_to_bitboard([(0, 0), (4, 4), (2, 3)])
        b = coords_to_bitboard([(4, 4), (8, 8), (2, 3)])

        combined = combine_boards(a, b)
        self.assertEqual(
            set(bitboard_to_coords(combined)),
            {(0, 0), (2, 3), (4, 4), (8, 8)},
        )
        self.assertEqual(count_cells(combined), 4)

        common = intersect_boards(a, b)
        self.assertEqual(set(bitboard_to_coords(common)), {(2, 3), (4, 4)})
        self.assertEqual(count_cells(common), 2)

        empty = empty_cells(combined)
        self.assertEqual(count_cells(empty), 81 - 4)
        self.assertEqual(intersect_boards(empty, combined), 0)
        self.assertEqual(combine_boards(empty, combined), FULL_BOARD_MASK)

    def test_boundary_mask_clips_overflow_bits(self) -> None:
        overflow = (1 << 85) | (1 << 81) | coord_to_bit(4, 4)
        self.assertEqual(count_cells(overflow), 1)
        self.assertEqual(bitboard_to_coords(overflow), [(4, 4)])
        self.assertEqual(count_cells(empty_cells(overflow)), 80)

    def test_iterators(self) -> None:
        coords = [(8, 8), (0, 0), (4, 4)]
        bb = coords_to_bitboard(coords)
        self.assertEqual(list(iter_indices(bb)), [0, 40, 80])
        self.assertEqual(list(iter_bits(bb)), [1 << 0, 1 << 40, 1 << 80])

    def test_format_board_output(self) -> None:
        obs = coords_to_bitboard([(1, 1)])
        trails = coords_to_bitboard([(4, 3)])
        text = format_board(
            obstacles_bb=obs,
            trails_bb=trails,
            agent_a=(4, 2),
            agent_b=(4, 6),
            placed_bomb=(3, 4),
            pickup_active=True,
        )
        lines = text.splitlines()
        self.assertEqual(len(lines), 10)
        self.assertIn("#", lines[2])  # row 1
        self.assertIn("*", lines[4])  # row 3 placed bomb
        self.assertIn("A x P . B", lines[5])  # row 4


class TestDirectionalShifts(unittest.TestCase):
    def _assert_dir_matches_reference(self, direction: str, dr: int, dc: int) -> None:
        # Test every single cell individually against coordinate reference
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                bb = coord_to_bit(r, c)
                shifted = shift_direction(bb, direction)  # type: ignore[arg-type]
                expected = _reference_shift({(r, c)}, dr, dc)
                self.assertEqual(
                    set(bitboard_to_coords(shifted)),
                    expected,
                    f"Mismatch for {direction} from ({r}, {c})",
                )
                stepped = step_coord(r, c, direction)  # type: ignore[arg-type]
                if expected:
                    self.assertEqual({stepped}, expected)
                else:
                    self.assertIsNone(stepped)

    def test_north(self) -> None:
        self._assert_dir_matches_reference("N", -1, 0)
        self.assertEqual(shift_north(ROW_0_MASK), 0)
        self.assertEqual(shift_north(coord_to_bit(4, 4)), coord_to_bit(3, 4))

    def test_south(self) -> None:
        self._assert_dir_matches_reference("S", 1, 0)
        self.assertEqual(shift_south(ROW_8_MASK), 0)
        self.assertEqual(shift_south(coord_to_bit(4, 4)), coord_to_bit(5, 4))

    def test_east(self) -> None:
        self._assert_dir_matches_reference("E", 0, 1)
        self.assertEqual(shift_east(COL_8_MASK), 0)
        self.assertEqual(shift_east(coord_to_bit(0, 8)), 0)  # No wrap to (1, 0)
        self.assertEqual(shift_east(coord_to_bit(4, 4)), coord_to_bit(4, 5))

    def test_west(self) -> None:
        self._assert_dir_matches_reference("W", 0, -1)
        self.assertEqual(shift_west(COL_0_MASK), 0)
        self.assertEqual(shift_west(coord_to_bit(1, 0)), 0)  # No wrap to (0, 8)
        self.assertEqual(shift_west(coord_to_bit(4, 4)), coord_to_bit(4, 3))

    def test_north_east(self) -> None:
        self._assert_dir_matches_reference("NE", -1, 1)
        self.assertEqual(shift_north_east(ROW_0_MASK | COL_8_MASK), 0)
        self.assertEqual(shift_north_east(coord_to_bit(4, 4)), coord_to_bit(3, 5))

    def test_north_west(self) -> None:
        self._assert_dir_matches_reference("NW", -1, -1)
        self.assertEqual(shift_north_west(ROW_0_MASK | COL_0_MASK), 0)
        self.assertEqual(shift_north_west(coord_to_bit(4, 4)), coord_to_bit(3, 3))

    def test_south_east(self) -> None:
        self._assert_dir_matches_reference("SE", 1, 1)
        self.assertEqual(shift_south_east(ROW_8_MASK | COL_8_MASK), 0)
        self.assertEqual(shift_south_east(coord_to_bit(4, 4)), coord_to_bit(5, 5))

    def test_south_west(self) -> None:
        self._assert_dir_matches_reference("SW", 1, -1)
        self.assertEqual(shift_south_west(ROW_8_MASK | COL_0_MASK), 0)
        self.assertEqual(shift_south_west(coord_to_bit(4, 4)), coord_to_bit(5, 3))

    def test_invalid_direction_raises(self) -> None:
        with self.assertRaises(ValueError):
            shift_direction(CENTRE_BIT, "UP")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            step_coord(4, 4, "UP")  # type: ignore[arg-type]

    def test_expand_neighbors_matches_precomputed_masks(self) -> None:
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                bit = coord_to_bit(r, c)
                n_mask = neighbors_mask(r, c)
                self.assertEqual(expand_neighbors(bit), n_mask)
                self.assertEqual(n_mask, NEIGHBOR_MASKS[r * BOARD_SIZE + c])

                # Check exact neighbor count for corners, edges, interior
                is_edge_r = r in (0, 8)
                is_edge_c = c in (0, 8)
                if is_edge_r and is_edge_c:
                    self.assertEqual(count_cells(n_mask), 3)
                elif is_edge_r or is_edge_c:
                    self.assertEqual(count_cells(n_mask), 5)
                else:
                    self.assertEqual(count_cells(n_mask), 8)


class TestBoardMasks(unittest.TestCase):
    def test_full_board_mask(self) -> None:
        self.assertEqual(count_cells(FULL_BOARD_MASK), NUM_CELLS)
        self.assertEqual(len(bitboard_to_coords(FULL_BOARD_MASK)), 81)

    def test_vision_5x5_masks(self) -> None:
        self.assertEqual(len(VISION_MASKS), 81)
        # Centre (4, 4) sees full 5x5 = 25 squares
        centre_fov = vision_mask(4, 4)
        self.assertEqual(count_cells(centre_fov), 25)
        self.assertEqual(centre_fov, vision_mask_index(40))
        self.assertTrue(is_occupied(centre_fov, 2, 2))
        self.assertTrue(is_occupied(centre_fov, 6, 6))
        self.assertFalse(is_occupied(centre_fov, 1, 4))

        # Corner (0, 0) sees 3x3 = 9 squares
        self.assertEqual(count_cells(vision_mask(0, 0)), 9)
        # (1, 1) sees 4x4 = 16 squares
        self.assertEqual(count_cells(vision_mask(1, 1)), 16)
        # Edge-centre (0, 4) sees 3x5 = 15 squares
        self.assertEqual(count_cells(vision_mask(0, 4)), 15)

        # Verify every single cell against |dr| <= 2, |dc| <= 2
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                expected = {
                    (rr, cc)
                    for rr in range(BOARD_SIZE)
                    for cc in range(BOARD_SIZE)
                    if abs(rr - r) <= 2 and abs(cc - c) <= 2
                }
                self.assertEqual(set(bitboard_to_coords(vision_mask(r, c))), expected)

    def test_blast_3x3_masks(self) -> None:
        self.assertEqual(len(BLAST_MASKS), 81)
        self.assertEqual(count_cells(blast_mask(4, 4)), 9)
        self.assertEqual(blast_mask(4, 4), blast_mask_index(40))
        self.assertEqual(count_cells(blast_mask(0, 0)), 4)
        self.assertEqual(count_cells(blast_mask(0, 4)), 6)
        self.assertEqual(count_cells(blast_mask(8, 8)), 4)

        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                expected = {
                    (rr, cc)
                    for rr in range(BOARD_SIZE)
                    for cc in range(BOARD_SIZE)
                    if abs(rr - r) <= 1 and abs(cc - c) <= 1
                }
                self.assertEqual(set(bitboard_to_coords(blast_mask(r, c))), expected)


class TestRandomizedBitboardProperties(unittest.TestCase):
    def test_randomized_operations_match_set_reference(self) -> None:
        rng = random.Random(20261207)
        all_coords = [(r, c) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)]

        for _ in range(250):
            k1 = rng.randint(0, 81)
            k2 = rng.randint(0, 81)
            s1 = set(rng.sample(all_coords, k1))
            s2 = set(rng.sample(all_coords, k2))

            b1 = coords_to_bitboard(s1)
            b2 = coords_to_bitboard(s2)

            self.assertEqual(count_cells(b1), len(s1))
            self.assertEqual(set(bitboard_to_coords(b1)), s1)
            self.assertEqual(set(bitboard_to_coords(combine_boards(b1, b2))), s1 | s2)
            self.assertEqual(set(bitboard_to_coords(intersect_boards(b1, b2))), s1 & s2)
            self.assertEqual(
                set(bitboard_to_coords(empty_cells(b1))),
                set(all_coords) - s1,
            )

            for d in DIRECTIONS:
                dr, dc = DIR_DELTAS[d]
                self.assertEqual(
                    set(bitboard_to_coords(shift_direction(b1, d))),
                    _reference_shift(s1, dr, dc),
                )

            expected_neighbors = set()
            for r, c in s1:
                for dr, dc in DIR_DELTAS.values():
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                        expected_neighbors.add((nr, nc))
            self.assertEqual(set(bitboard_to_coords(expand_neighbors(b1))), expected_neighbors)


if __name__ == "__main__":
    unittest.main()
