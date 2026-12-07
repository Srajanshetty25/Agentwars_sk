"""Unit & scenario tests for Strategic Bombs, Predictive Opponent, Game Phases, Clutch Engine & Selector."""

from __future__ import annotations

import unittest

from engine.bitboard import coord_to_index, coords_to_bitboard
from engine.clutch_engine import ClutchCategory, assess_clutch_triggers
from engine.config import AgentConfig, StrategicPhase12Config
from engine.predictive_opponent import PredictiveOpponentEngine
from engine.strategic_bombs import (
    analyze_bomb_threats,
    analyze_terrain_clearing,
    evaluate_strategic_bomb_candidates,
)
from engine.strategic_selector import StrategicSelector
from engine.tactical_planner import GamePhase, detect_game_phase
from engine.territory import analyze_territory_intelligence
from simulator.match_state import MatchStateTracker
from simulator.sim import AgentObservation, SimPlacedBombView, StartObservation


def _run_scenario_turn(
    *,
    my_pos: tuple[int, int],
    opp_start: tuple[int, int],
    opp_vis: tuple[int, int] | None,
    obstacles: tuple[tuple[int, int], ...],
    trails: tuple[tuple[int, int], ...],
    turn: int = 8,
    pickup: bool = False,
    has_bomb: bool = False,
    placed: SimPlacedBombView | None = None,
    cfg: StrategicPhase12Config | None = None,
) -> tuple[StrategicSelector, object, MatchStateTracker]:
    start = StartObservation("A", 9, my_pos, opp_start, obstacles)
    tracker = MatchStateTracker(start, destroy_obstacles=(cfg.allow_obstacle_clearing if cfg else False))
    obs = AgentObservation(turn, "A", my_pos, opp_vis, trails, pickup, has_bomb, placed, 0)
    tracker.update(obs)
    sel = StrategicSelector(config=cfg)
    dec = sel.choose_action(tracker, obs, budget_ms=60.0)
    return sel, dec, tracker


class TestPhase12Intelligence(unittest.TestCase):
    def test_terrain_clearing_respects_pdf_rule_and_gates_obstacle_clearing(self) -> None:
        # Left compartment (cols 0..2) sealed from right open board by vertical wall along col 3!
        # Bomb at (4, 2) has escape path (4, 2)->(4, 1)->(4, 0) outside 3x3 blast while clearing col 3!
        obstacles = tuple((r, 3) for r in range(9))
        obs_bb = coords_to_bitboard(obstacles)
        my_idx = coord_to_index(4, 2)
        opp_idx = coord_to_index(4, 7)

        # Default (allow_obstacle_clearing=False): must NOT assume fixed obstacles can be broken!
        plan_disabled = analyze_terrain_clearing(
            my_idx=my_idx,
            opp_idx=opp_idx,
            countdown=2,
            obstacles_bb=obs_bb,
            trails_bb=0,
            allow_obstacle_clearing=False,
        )
        self.assertFalse(plan_disabled.obstacle_clearing_enabled)
        self.assertEqual(plan_disabled.obstacles_cleared_count, 0)
        self.assertFalse(plan_disabled.is_viable)

        # Explicitly enabled when verified: detects breaking obstacle wall opens board!
        plan_enabled = analyze_terrain_clearing(
            my_idx=my_idx,
            opp_idx=opp_idx,
            countdown=2,
            obstacles_bb=obs_bb,
            trails_bb=0,
            allow_obstacle_clearing=True,
        )
        self.assertTrue(plan_enabled.obstacle_clearing_enabled)
        self.assertGreater(plan_enabled.obstacles_cleared_count, 0)
        self.assertGreater(plan_enabled.newly_accessible_cells, 10)
        self.assertTrue(plan_enabled.escape.can_escape)
        self.assertTrue(plan_enabled.is_viable)

    def test_trail_clearing_works_even_with_obstacle_clearing_disabled(self) -> None:
        # Sealed by trails along col 3 (verified clearable by PDF rule p.5); escape at (4, 0)
        trails = tuple((r, 3) for r in range(9))
        trails_bb = coords_to_bitboard(trails)
        my_idx = coord_to_index(4, 2)
        opp_idx = coord_to_index(4, 7)

        cands = evaluate_strategic_bomb_candidates(
            my_idx=my_idx,
            has_bomb=True,
            obstacles_bb=0,
            trails_bb=trails_bb,
            opp_idx=opp_idx,
            allow_obstacle_clearing=False,
        )
        self.assertGreater(len(cands), 0)
        self.assertIn(cands[0].category, ("TERRAIN_CLEARING", "ESCAPE_CREATION", "TACTICAL_BOMB"))
        self.assertTrue(cands[0].is_safe)
        self.assertGreater(cands[0].newly_accessible, 10)

    def test_predictive_opponent_tracks_behavior_and_mistakes(self) -> None:
        start = StartObservation("A", 9, (4, 2), (4, 5), ((3, 6), (4, 6), (5, 6), (3, 5), (5, 5)))
        tracker = MatchStateTracker(start)
        eng = PredictiveOpponentEngine()
        # Turn 1: opponent places a bomb and enters/stays near low exits
        obs1 = AgentObservation(
            1, "A", (4, 2), (4, 5), (), False, False, SimPlacedBombView((4, 5), pt=1, cd=None), 0
        )
        tracker.update(obs1)
        tel = eng.observe(tracker, obs1)
        self.assertEqual(tel.bomb_placements_observed, 1)
        self.assertGreater(tel.bomb_frequency, 0.0)
        self.assertTrue(tel.opponent_mistake_detected)

    def test_clutch_refuses_to_trigger_merely_from_losing_territory(self) -> None:
        # Behind in territory (large opponent half vs smaller open pocket), but NO bomb, plenty of exits, no danger
        trails = ((0, 3), (1, 3), (2, 3), (3, 3))
        start = StartObservation("A", 9, (5, 1), (4, 6), ())
        tracker = MatchStateTracker(start)
        obs = AgentObservation(10, "A", (5, 1), None, trails, False, False, None, 0)
        tracker.update(obs)
        tinfo = analyze_territory_intelligence(
            my_idx=tracker.my_idx,
            opp_mask=tracker.opp_possible_mask,
            obstacles_bb=tracker.obstacles_bb,
            trails_bb=tracker.observed_trails_bb,
        )
        threats = analyze_bomb_threats(
            my_idx=tracker.my_idx,
            opp_idx=-1,
            obstacles_bb=0,
            trails_bb=tracker.observed_trails_bb,
            placed_bomb_idx=-1,
            placed_turn=-1,
            current_turn=10,
            known_countdown=None,
            has_bomb_opp=False,
        )
        ass = assess_clutch_triggers(
            tracker=tracker,
            obs=obs,
            game_phase=GamePhase.MIDGAME,
            territory_intel=tinfo,
            threats=threats,
            bomb_candidates=[],
            opp_telemetry=None,
        )
        self.assertFalse(ass.should_activate)

    def test_all_disabled_matches_frozen_champion_exact_parity(self) -> None:
        all_off = StrategicPhase12Config(
            enable_advanced_opening=False,
            enable_territory_intelligence=False,
            enable_strategic_bombs=False,
            enable_clutch_engine=False,
            enable_predictive_opponent=False,
            enable_adaptive_phases=False,
            enable_tactical_search=False,
        )
        sel, dec, _ = _run_scenario_turn(
            my_pos=(4, 3),
            opp_start=(4, 5),
            opp_vis=(4, 5),
            obstacles=((2, 2), (6, 6)),
            trails=(),
            turn=3,
            pickup=True,
            has_bomb=False,
            cfg=all_off,
        )
        self.assertEqual(dec.mode, "NORMAL_CHAMPION")
        self.assertEqual(dec.action, dec.champion_action)
        self.assertEqual(sel.clutch_override_turns, 0)

    def test_ten_special_tactical_scenarios_execute_legally(self) -> None:
        # 1. Nearly trapped agent
        _, d1, _ = _run_scenario_turn(
            my_pos=(0, 1), opp_start=(4, 5), opp_vis=None,
            obstacles=((1, 0), (1, 1), (1, 2)), trails=((0, 0),), turn=14,
        )
        self.assertEqual(d1.action.kind, "MOVE")

        # 2. Opponent trapped in corridor
        _, d2, _ = _run_scenario_turn(
            my_pos=(4, 4), opp_start=(4, 6), opp_vis=(4, 6),
            obstacles=((3, 6), (5, 6), (3, 7), (5, 7), (4, 7)), trails=((3, 5), (5, 5)),
            turn=12, has_bomb=True,
        )
        self.assertIn(d2.action.kind, ("MOVE", "BOMB"))

        # 3. Bomb-based trail-clearing escape opportunity
        _, d3, _ = _run_scenario_turn(
            my_pos=(4, 1), opp_start=(4, 7), opp_vis=None,
            obstacles=(), trails=((3, 0), (3, 1), (3, 2), (4, 2), (5, 0), (5, 1), (5, 2)),
            turn=16, has_bomb=True,
        )
        self.assertIn(d3.action.kind, ("MOVE", "BOMB"))

        # 4. Obstacle-clearing opportunity when explicitly enabled
        cfg_obs = StrategicPhase12Config(allow_obstacle_clearing=True)
        _, d4, _ = _run_scenario_turn(
            my_pos=(4, 1), opp_start=(4, 7), opp_vis=None,
            obstacles=((3, 0), (3, 1), (3, 2), (4, 2), (5, 0), (5, 1), (5, 2)), trails=(),
            turn=16, has_bomb=True, cfg=cfg_obs,
        )
        self.assertIn(d4.action.kind, ("MOVE", "BOMB"))

        # 5. Losing territory position (with actionable bomb lever)
        _, d5, _ = _run_scenario_turn(
            my_pos=(7, 7), opp_start=(4, 5), opp_vis=(5, 6),
            obstacles=((6, 6), (6, 7), (6, 8)), trails=((7, 6),), turn=18, has_bomb=True,
        )
        self.assertIn(d5.action.kind, ("MOVE", "BOMB"))

        # 6. Imminent + placed bomb hazard evasion
        _, d6, _ = _run_scenario_turn(
            my_pos=(4, 4), opp_start=(4, 7), opp_vis=None,
            obstacles=((2, 2), (6, 6)), trails=((4, 3),), turn=10,
            placed=SimPlacedBombView((4, 4), pt=8, cd=2),
        )
        self.assertEqual(d6.action.kind, "MOVE")

        # 7. Low-mobility endgame detection
        _, d7, _ = _run_scenario_turn(
            my_pos=(1, 1), opp_start=(7, 7), opp_vis=None,
            obstacles=((2, 0), (2, 1), (2, 2), (0, 3), (1, 3), (2, 3), (3, 3)),
            trails=((0, 2),), turn=22,
        )
        self.assertEqual(d7.game_phase, GamePhase.ENDGAME)
        self.assertEqual(d7.action.kind, "MOVE")

        # 8. Centre-control opening
        _, d8, _ = _run_scenario_turn(
            my_pos=(3, 3), opp_start=(5, 5), opp_vis=(5, 5),
            obstacles=(), trails=(), turn=2,
        )
        self.assertEqual(d8.game_phase, GamePhase.OPENING)
        self.assertEqual(d8.action.kind, "MOVE")

        # 9. Strategic corridor opening
        _, d9, _ = _run_scenario_turn(
            my_pos=(4, 2), opp_start=(4, 6), opp_vis=None,
            obstacles=((0, 3), (1, 3), (2, 3), (3, 3), (5, 3), (6, 3), (7, 3), (8, 3)),
            trails=(), turn=2,
        )
        self.assertEqual(d9.game_phase, GamePhase.OPENING)
        self.assertEqual(d9.action.kind, "MOVE")

        # 10. Unexpected opponent jump inside FOV
        _, d10, _ = _run_scenario_turn(
            my_pos=(4, 4), opp_start=(8, 8), opp_vis=(4, 5),
            obstacles=(), trails=((3, 5), (5, 5)), turn=7, has_bomb=True,
        )
        self.assertIn(d10.action.kind, ("MOVE", "BOMB"))


if __name__ == "__main__":
    unittest.main()
