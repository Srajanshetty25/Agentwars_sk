"""Unit tests for persistent partial-observability tracker (simulator/match_state.py)."""

from __future__ import annotations

import unittest

from engine.bitboard import CENTRE, coord_to_index, coords_to_bitboard
from simulator.match_state import MatchStateTracker
from simulator.sim import (
    AgentObservation,
    GameSimulator,
    SimConfig,
    SimPlacedBombView,
    StartObservation,
    bomb_action,
    move_action,
)


class TestMatchStateTracker(unittest.TestCase):
    def test_vision_boundaries_and_unobserved_cells_never_confirmed_empty(self) -> None:
        start = StartObservation(
            you="A",
            size=9,
            pos=(0, 0),
            opp_start=(8, 8),
            obstacles=((1, 1),),
        )
        tracker = MatchStateTracker(start)
        obs = AgentObservation(
            t=1,
            you="A",
            pos=(0, 0),
            opp=None,
            trails=(),
            pickup=False,
            has_bomb=False,
            placed=None,
            strikes=0,
        )
        est = tracker.update(obs)

        # (0,0) 5x5 corner window covers rows 0..2, cols 0..2 (9 cells)
        self.assertTrue(tracker.is_in_vision(2, 2))
        self.assertFalse(tracker.is_in_vision(3, 0))
        self.assertTrue(tracker.is_confirmed_empty(0, 1))
        self.assertFalse(tracker.is_confirmed_empty(1, 1))  # obstacle
        # Unobserved cells MUST NOT be confirmed empty
        self.assertFalse(tracker.is_confirmed_empty(4, 4))
        self.assertEqual(tracker.cell_status(4, 4), "UNEXPLORED")
        self.assertEqual(tracker.cell_confidence[coord_to_index(4, 4)], 0.0)
        self.assertEqual(est.confirmed_pos, (8, 8))  # Turn 1 before move resolves

    def test_memory_retention_and_confidence_decay_outside_vision(self) -> None:
        start = StartObservation(
            you="A",
            size=9,
            pos=(4, 3),
            opp_start=(4, 5),
            obstacles=(),
        )
        tracker = MatchStateTracker(start, confidence_half_life=4.0)

        # Turn 1: A sees (4, 3)..(4, 5), trail at (2, 2)
        tracker.update(
            AgentObservation(
                t=1,
                you="A",
                pos=(4, 3),
                opp=(4, 5),
                trails=((2, 2),),
                pickup=False,
                has_bomb=False,
                placed=None,
                strikes=0,
            )
        )
        self.assertEqual(tracker.cell_status(2, 2), "TRAIL")
        self.assertEqual(tracker.cell_status(2, 1), "EMPTY_CONFIRMED")

        # Turn 6: A moved far away to (8, 8); (2,2) and (2,1) are outside 5x5 FOV
        tracker.update(
            AgentObservation(
                t=6,
                you="A",
                pos=(8, 8),
                opp=None,
                trails=(),
                pickup=False,
                has_bomb=False,
                placed=None,
                strikes=0,
            )
        )
        # Remembered trail persists with confidence 1.0
        self.assertEqual(tracker.cell_status(2, 2), "TRAIL")
        self.assertTrue(tracker.is_known_blocked(2, 2))
        self.assertEqual(tracker.cell_confidence[coord_to_index(2, 2)], 1.0)

        # Previously observed empty cell (2,1) decays in confidence and is no longer confirmed empty
        self.assertEqual(tracker.cell_status(2, 1), "MEMORY")
        self.assertFalse(tracker.is_confirmed_empty(2, 1))
        conf_t6 = tracker.cell_confidence[coord_to_index(2, 1)]
        self.assertGreater(conf_t6, 0.0)
        self.assertLess(conf_t6, 1.0)

        # Turn 12: Further confidence decay
        tracker.update(
            AgentObservation(
                t=12,
                you="A",
                pos=(8, 8),
                opp=None,
                trails=(),
                pickup=False,
                has_bomb=False,
                placed=None,
                strikes=0,
            )
        )
        conf_t12 = tracker.cell_confidence[coord_to_index(2, 1)]
        self.assertLess(conf_t12, conf_t6)

    def test_out_of_vision_confirmed_explosion_clears_stale_trails(self) -> None:
        start = StartObservation(
            you="A",
            size=9,
            pos=(0, 0),
            opp_start=(7, 7),
            obstacles=(),
        )
        tracker = MatchStateTracker(start)

        # Manually seed remembered trails around (7,7) from earlier exploration,
        # or observe them at T=1 near (7,7) then walk to (0,0).
        start2 = StartObservation(you="A", size=9, pos=(6, 6), opp_start=(8, 8), obstacles=())
        tr = MatchStateTracker(start2)
        tr.update(
            AgentObservation(
                t=1,
                you="A",
                pos=(6, 6),
                opp=(8, 8),
                trails=((7, 7), (7, 8), (0, 1)),
                pickup=False,
                has_bomb=False,
                placed=SimPlacedBombView(pos=(7, 7), pt=1, cd=None),
                strikes=0,
            )
        )
        self.assertEqual(tr.possible_bomb_cds, (2, 3, 4, 5))

        # Turn 2: A moves away to (0, 0) (bomb still active, pt=1, t=2 -> cd still 2..5)
        tr.update(
            AgentObservation(
                t=2,
                you="A",
                pos=(0, 0),
                opp=None,
                trails=(),
                pickup=False,
                has_bomb=False,
                placed=SimPlacedBombView(pos=(7, 7), pt=1, cd=None),
                strikes=0,
            )
        )
        # Trails (7,7) and (7,8) still remembered outside 5x5 FOV
        self.assertTrue(tr.is_known_blocked(7, 7))
        self.assertTrue(tr.is_known_blocked(7, 8))

        # Turn 4: bomb at (7,7) disappears (detonated!) while A is still at (0,0)
        tr.update(
            AgentObservation(
                t=4,
                you="A",
                pos=(0, 0),
                opp=None,
                trails=(),
                pickup=False,
                has_bomb=False,
                placed=None,
                strikes=0,
            )
        )
        # Stale trails inside 3x3 of (7,7) MUST be cleared even outside 5x5 vision!
        self.assertFalse(tr.is_known_blocked(7, 7))
        self.assertFalse(tr.is_known_blocked(7, 8))
        # Outside 3x3 blast, e.g. (0,1) wasn't in (0,0)'s empty obs above, test a remembered cell outside blast:
        self.assertEqual(len(tr.explosion_history), 1)

    def test_opponent_localization_via_pickup_and_bomb_placement(self) -> None:
        state = GameSimulator.create_match(
            SimConfig(seed=20, num_obstacles=0, bomb_spawn_turn=3),
            obstacles_bb=0,
            pos_a=(0, 0),
            pos_b=(4, 5),
        )
        tracker_a = MatchStateTracker(GameSimulator.start_observation(state, "A"))

        # Turn 1: A -> S to (1,0), B -> N to (3,5)
        obs1 = GameSimulator.observe(state, "A")
        tracker_a.update(obs1)
        act_a1 = move_action("S")
        tracker_a.record_action(1, act_a1)
        GameSimulator.step_turn(state, act_a1, move_action("N"))

        # Turn 2: A -> S to (2,0), B -> SW to (4,4)? Wait T3 spawns bomb, so keep B at (3,5) -> (3,4)
        obs2 = GameSimulator.observe(state, "A")
        tracker_a.update(obs2)
        act_a2 = move_action("S")
        tracker_a.record_action(2, act_a2)
        GameSimulator.step_turn(state, act_a2, move_action("W"))  # B -> (3,4)

        # Turn 3: pickup spawns at (4,4)! A moves W/S (stays far away), B collects pickup at (4,4)
        obs3 = GameSimulator.observe(state, "A")
        self.assertTrue(obs3.pickup)
        est3 = tracker_a.update(obs3)
        self.assertIsNone(est3.confirmed_pos)  # B is outside A's 5x5 FOV!
        act_a3 = move_action("S")
        tracker_a.record_action(3, act_a3)
        GameSimulator.step_turn(state, act_a3, move_action("S"))  # B -> (4,4) collects bomb!

        # Turn 4: pickup vanished! A is at (3,0) so (4,4) is STILL outside A's 5x5 FOV!
        obs4 = GameSimulator.observe(state, "A")
        self.assertFalse(obs4.pickup)
        self.assertIsNone(obs4.opp)  # Hidden from 5x5!
        est4 = tracker_a.update(obs4)
        # Global pickup event uniquely localizes B to CENTRE (4,4) with full confidence!
        self.assertEqual(est4.confirmed_pos, CENTRE)
        self.assertTrue(est4.has_bomb_est)
        self.assertEqual(est4.confidence, 1.0)

        # Turn 4 choose: A -> S to (4,0), B places bomb at (4,4) with cd=3
        act_a4 = move_action("S")
        tracker_a.record_action(4, act_a4)
        GameSimulator.step_turn(state, act_a4, bomb_action(3))

        # Turn 5: placed bomb appears at (4,4) with pt=4, cd=None; A is at (4,0), B still on (4,4)
        obs5 = GameSimulator.observe(state, "A")
        self.assertIsNone(obs5.opp)
        est5 = tracker_a.update(obs5)
        self.assertEqual(tracker_a.placed_owner, "OPP")
        self.assertFalse(est5.has_bomb_est)
        # Never fabricates a single countdown for opponent's bomb
        self.assertEqual(tracker_a.possible_bomb_cds, (2, 3, 4, 5))
        # Before Turn 5's Step 3 Move executes, B is confirmed still on (4,4)!
        self.assertEqual(est5.confirmed_pos, (4, 4))
        self.assertEqual(est5.confidence, 1.0)

        # Turn 5 moves: A -> S to (5,0), B moves E to (4,5)
        act_a5 = move_action("S")
        tracker_a.record_action(5, act_a5)
        GameSimulator.step_turn(state, act_a5, move_action("E"))

        # Turn 6: B is now on one of the unblocked neighbors of (4,4) outside A's 5x5 FOV
        obs6 = GameSimulator.observe(state, "A")
        self.assertIsNone(obs6.opp)
        est6 = tracker_a.update(obs6)
        self.assertEqual(tracker_a.possible_bomb_cds, (2, 3, 4, 5))
        self.assertGreater(est6.possible_count, 1)
        self.assertIsNone(est6.confirmed_pos)
        self.assertTrue((est6.possible_positions_mask >> coord_to_index(4, 5)) & 1)


if __name__ == "__main__":
    unittest.main()
