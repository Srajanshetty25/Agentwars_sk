"""Unit tests for Voronoi territory analysis (engine/territory.py)."""

from __future__ import annotations

import unittest

from engine.bitboard import coord_to_index, coords_to_bitboard
from engine.territory import analyze_voronoi_bb, analyze_voronoi_from_tracker
from simulator.match_state import MatchStateTracker
from simulator.sim import AgentObservation, StartObservation


class TestTerritory(unittest.TestCase):
    def test_symmetric_board_equal_voronoi(self) -> None:
        # A at (4, 2), B at (4, 6), no obstacles: col 4 is equidistant (9 cells),
        # cols 0..3 belong to A (36 - 1 = 35), cols 5..8 belong to B (35).
        vor = analyze_voronoi_bb(
            my_idx=coord_to_index(4, 2),
            opp_mask=1 << coord_to_index(4, 6),
            obstacles_bb=0,
            trails_bb=0,
        )
        self.assertTrue(vor.connected)
        self.assertEqual(vor.contested, 21)
        self.assertEqual(vor.my_territory, 29)
        self.assertEqual(vor.opp_territory, 29)
        self.assertEqual(vor.territory_advantage, 0)
        self.assertEqual(vor.my_reachable, 80)
        self.assertEqual(vor.opp_reachable, 80)

    def test_disconnected_chambers_detect_separation_and_advantage(self) -> None:
        # Full vertical trail wall down col 3 disconnects A (left: cols 0..2 = 27 cells)
        # from B (right: cols 4..8 = 45 cells)
        wall = coords_to_bitboard([(r, 3) for r in range(9)])
        vor = analyze_voronoi_bb(
            my_idx=coord_to_index(4, 1),
            opp_mask=1 << coord_to_index(4, 6),
            obstacles_bb=0,
            trails_bb=wall,
        )
        self.assertFalse(vor.connected)
        self.assertEqual(vor.my_reachable, 26)
        self.assertEqual(vor.opp_reachable, 44)
        self.assertLess(vor.territory_advantage, 0)

    def test_bomb_danger_reduces_safe_territory(self) -> None:
        # Bomb placed at (4, 3) about to explode this turn -> 3x3 cells excluded from my_safe_territory
        bomb_idx = coord_to_index(4, 3)
        vor = analyze_voronoi_bb(
            my_idx=coord_to_index(4, 1),
            opp_mask=1 << coord_to_index(4, 7),
            obstacles_bb=0,
            trails_bb=0,
            placed_bomb_idx=bomb_idx,
            placed_turn=4,
            current_turn=6,
            known_countdown=2,
        )
        self.assertLess(vor.my_safe_territory, vor.my_territory)

    def test_tracker_voronoi_discounts_unexplored_cells(self) -> None:
        start = StartObservation(
            you="A",
            size=9,
            pos=(0, 0),
            opp_start=(8, 8),
            obstacles=(),
        )
        tracker = MatchStateTracker(start)
        tracker.update(
            AgentObservation(
                t=1, you="A", pos=(0, 0), opp=None, trails=(),
                pickup=False, has_bomb=False, placed=None, strikes=0,
            )
        )
        vor = analyze_voronoi_from_tracker(tracker)
        # Unexplored cells must be discounted (< 1.0 weight per cell)
        self.assertLess(vor.weighted_my_territory, float(vor.my_territory))


if __name__ == "__main__":
    unittest.main()
