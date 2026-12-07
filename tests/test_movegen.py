"""Unit tests for bitboard legal move generation (engine/movegen.py)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from engine.bitboard import (
    BOARD_SIZE,
    DIR_DELTAS,
    DIRECTIONS,
    coord_to_bit,
    coord_to_index,
    coords_to_bitboard,
)
from engine.movegen import (
    blocked_mask,
    count_legal_moves,
    has_legal_move,
    is_legal_move_idx,
    legal_dest_mask,
    legal_move_directions,
    legal_move_pairs,
    legal_moves_from_board_state,
    legal_moves_from_coords,
    legal_neighbor_indices,
    neighbor_coords,
    neighbor_indices,
)


class TestMoveGeneration(unittest.TestCase):
    def test_all_eight_directions_from_center(self) -> None:
        pos = (4, 4)
        idx = coord_to_index(*pos)
        dirs = legal_moves_from_coords(pos, obstacles_bb=0, trails_bb=0)
        self.assertEqual(dirs, list(DIRECTIONS))
        self.assertEqual(count_legal_moves(idx, 0), 8)
        self.assertTrue(has_legal_move(idx, 0))

        pairs = legal_move_pairs(idx, 0)
        for d, target_idx in pairs:
            dr, dc = DIR_DELTAS[d]
            self.assertEqual(target_idx, coord_to_index(4 + dr, 4 + dc))
            self.assertEqual(is_legal_move_idx(idx, d, 0), target_idx)

    def test_board_boundaries_corners_and_edges(self) -> None:
        self.assertEqual(
            legal_moves_from_coords((0, 0), 0, 0),
            ["E", "SE", "S"],
        )
        self.assertEqual(
            legal_moves_from_coords((0, 8), 0, 0),
            ["S", "SW", "W"],
        )
        self.assertEqual(
            legal_moves_from_coords((8, 0), 0, 0),
            ["N", "NE", "E"],
        )
        self.assertEqual(
            legal_moves_from_coords((8, 8), 0, 0),
            ["N", "W", "NW"],
        )
        self.assertEqual(
            legal_moves_from_coords((0, 4), 0, 0),
            ["E", "SE", "S", "SW", "W"],
        )
        self.assertEqual(
            legal_moves_from_coords((4, 0), 0, 0),
            ["N", "NE", "E", "SE", "S"],
        )

        # Out-of-bounds direction check returns -1
        self.assertEqual(is_legal_move_idx(coord_to_index(0, 0), "N", 0), -1)
        self.assertEqual(is_legal_move_idx(coord_to_index(0, 0), "NW", 0), -1)
        self.assertEqual(is_legal_move_idx(coord_to_index(8, 8), "SE", 0), -1)

    def test_neighbor_helpers(self) -> None:
        self.assertEqual(len(neighbor_coords(0, 0)), 3)
        self.assertEqual(len(neighbor_coords(0, 4)), 5)
        self.assertEqual(len(neighbor_coords(4, 4)), 8)
        self.assertEqual(len(neighbor_indices(coord_to_index(4, 4))), 8)

    def test_obstacle_blocking(self) -> None:
        obs = coords_to_bitboard([(3, 4), (3, 5), (4, 5)])  # N, NE, E
        dirs = legal_moves_from_coords((4, 4), obstacles_bb=obs, trails_bb=0)
        self.assertEqual(dirs, ["SE", "S", "SW", "W", "NW"])
        self.assertEqual(is_legal_move_idx(coord_to_index(4, 4), "N", obs), -1)

    def test_trail_blocking(self) -> None:
        trails = coords_to_bitboard([(5, 4), (5, 3), (4, 3)])  # S, SW, W
        dirs = legal_moves_from_coords((4, 4), obstacles_bb=0, trails_bb=trails)
        self.assertEqual(dirs, ["N", "NE", "E", "SE", "NW"])

    def test_opponent_blocking(self) -> None:
        dirs = legal_moves_from_coords(
            (4, 4),
            obstacles_bb=0,
            trails_bb=0,
            opp_pos=(4, 5),  # E
        )
        self.assertNotIn("E", dirs)
        self.assertEqual(len(dirs), 7)

    def test_placed_bomb_blocking(self) -> None:
        # Placed bomb at (3, 4) (North) must be rejected
        dirs = legal_moves_from_coords(
            (4, 4),
            obstacles_bb=0,
            trails_bb=0,
            placed_bomb_pos=(3, 4),
        )
        self.assertNotIn("N", dirs)
        self.assertEqual(len(dirs), 7)

        # Compatibility wrapper for BoardState-like objects also blocks placed.pos
        mock_board = SimpleNamespace(
            pos=(4, 4),
            opp=(4, 5),
            obstacles={(3, 3)},
            trails={(5, 5)},
            placed=SimpleNamespace(pos=(3, 4), pt=5, cd=None),
        )
        safe_dirs = legal_moves_from_board_state(mock_board)
        self.assertEqual(safe_dirs, ["NE", "S", "SW", "W"])

    def test_zero_legal_moves_when_completely_surrounded(self) -> None:
        idx = coord_to_index(4, 4)
        surrounding = coords_to_bitboard(neighbor_coords(4, 4))
        self.assertFalse(has_legal_move(idx, surrounding))
        self.assertEqual(count_legal_moves(idx, surrounding), 0)
        self.assertEqual(legal_dest_mask(idx, surrounding), 0)
        self.assertEqual(legal_neighbor_indices(idx, surrounding), [])
        self.assertEqual(legal_move_directions(idx, surrounding), [])

    def test_blocked_mask_combines_all_layers(self) -> None:
        obs = coord_to_bit(0, 1)
        trl = coord_to_bit(1, 0)
        blk = blocked_mask(obs, trl, opp_idx=coord_to_index(1, 1), bomb_idx=coord_to_index(2, 2))
        for coord in ((0, 1), (1, 0), (1, 1), (2, 2)):
            self.assertTrue((blk >> coord_to_index(*coord)) & 1)
        self.assertEqual(blk.bit_count(), 4)
        self.assertEqual(legal_move_directions(coord_to_index(0, 0), blk), [])

    def test_all_eight_directions_individually_blocked(self) -> None:
        center = (4, 4)
        center_idx = coord_to_index(*center)
        for d in DIRECTIONS:
            dr, dc = DIR_DELTAS[d]
            blocker = (4 + dr, 4 + dc)
            dirs = legal_moves_from_coords(center, obstacles_bb=0, trails_bb=0, placed_bomb_pos=blocker)
            self.assertNotIn(d, dirs)
            self.assertEqual(len(dirs), 7)
            self.assertEqual(
                is_legal_move_idx(center_idx, d, coord_to_bit(*blocker)),
                -1,
            )


if __name__ == "__main__":
    unittest.main()
