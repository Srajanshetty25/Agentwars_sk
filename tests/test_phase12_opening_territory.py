"""Unit tests for Phase 12 Advanced Opening Intelligence and Territory Intelligence."""

from __future__ import annotations

import unittest

from engine.advanced_opening import (
    AdvancedOpeningEngine,
    AdvancedOpeningStyle,
    choose_advanced_opening_style,
)
from engine.bitboard import coord_to_index, coords_to_bitboard
from engine.territory import analyze_territory_intelligence
from simulator.match_state import MatchStateTracker
from simulator.sim import AgentObservation, StartObservation


class TestPhase12OpeningAndTerritory(unittest.TestCase):
    def test_territory_intelligence_detects_dead_ends_corridors_and_bottlenecks(self) -> None:
        # Build a pinched board with obstacles forming a narrow bridge from left pocket to right open area
        obstacles = ((1, 3), (2, 3), (3, 3), (5, 3), (6, 3), (7, 3), (0, 3), (8, 3))
        obs_bb = coords_to_bitboard(obstacles)
        trails_bb = coords_to_bitboard(((3, 0), (3, 1)))
        my_idx = coord_to_index(4, 2)
        opp_idx = coord_to_index(4, 6)

        ti = analyze_territory_intelligence(
            my_idx=my_idx,
            opp_mask=1 << opp_idx,
            obstacles_bb=obs_bb,
            trails_bb=trails_bb,
        )
        self.assertGreater(ti.my_corridors + ti.opp_corridors, 0)
        self.assertGreater(ti.future_expansion_score, 0.0)
        self.assertGreater(ti.safe_moves_count, 0)

    def test_opening_engine_dynamically_switches_among_six_styles(self) -> None:
        engine = AdvancedOpeningEngine()

        # Case 1: Cramped start (<= 3 exits) -> DEFENSIVE_EXPANSION
        s_cramp = StartObservation("A", 9, (0, 1), (8, 8), ((1, 0), (1, 1), (1, 2), (0, 2)))
        t_cramp = MatchStateTracker(s_cramp)
        o_cramp = AgentObservation(1, "A", (0, 1), None, (), False, False, None, 0)
        t_cramp.update(o_cramp)
        dec_cramp = engine.evaluate(t_cramp, o_cramp)
        self.assertEqual(dec_cramp.style, AdvancedOpeningStyle.DEFENSIVE_EXPANSION)
        self.assertEqual(dec_cramp.best_action.kind, "MOVE")

        # Case 2: Centre pickup window close to (4, 4) -> BOMB_PREPARATION
        s_bomb = StartObservation("A", 9, (4, 3), (4, 7), ((1, 1), (7, 7)))
        t_bomb = MatchStateTracker(s_bomb)
        o_bomb = AgentObservation(4, "A", (4, 3), None, (), True, False, None, 0)
        t_bomb.update(o_bomb)
        dec_bomb = engine.evaluate(t_bomb, o_bomb)
        self.assertEqual(dec_bomb.style, AdvancedOpeningStyle.BOMB_PREPARATION)
        # Prefers stepping directly onto (4, 4) = East to claim active pickup
        self.assertEqual(dec_bomb.best_action.dir, "E")

        # Case 3: Corridor-dominated board -> CORRIDOR_CONTROL
        obs_corr = ((0, 3), (1, 3), (2, 3), (3, 3), (5, 3), (6, 3), (7, 3), (8, 3))
        s_corr = StartObservation("A", 9, (4, 2), (4, 6), obs_corr)
        t_corr = MatchStateTracker(s_corr)
        o_corr = AgentObservation(2, "A", (4, 2), None, (), False, False, None, 0)
        t_corr.update(o_corr)
        st_corr, _ = choose_advanced_opening_style(t_corr, o_corr)
        self.assertEqual(st_corr, AdvancedOpeningStyle.CORRIDOR_CONTROL)

        # Case 4: Aggressive foe -> ADAPTIVE_OPENING; Defensive foe -> AGGRESSIVE_TERRITORY; Early open -> CENTRAL_EXPANSION
        s_open = StartObservation("A", 9, (2, 2), (6, 6), ())
        t_open = MatchStateTracker(s_open)
        o_open = AgentObservation(2, "A", (2, 2), None, (), False, False, None, 0)
        t_open.update(o_open)
        self.assertEqual(
            choose_advanced_opening_style(t_open, o_open)[0],
            AdvancedOpeningStyle.CENTRAL_EXPANSION,
        )
        self.assertEqual(
            choose_advanced_opening_style(t_open, o_open, dominant_opp_style="AGGRESSIVE", opp_confidence=0.6)[0],
            AdvancedOpeningStyle.ADAPTIVE_OPENING,
        )
        self.assertEqual(
            choose_advanced_opening_style(t_open, o_open, dominant_opp_style="DEFENSIVE", opp_confidence=0.6)[0],
            AdvancedOpeningStyle.AGGRESSIVE_TERRITORY,
        )


if __name__ == "__main__":
    unittest.main()
