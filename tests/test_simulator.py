"""Unit tests for the local Isolation Arena simulator (simulator/sim.py)."""

from __future__ import annotations

import random
import unittest

from engine.bitboard import (
    CENTRE,
    CENTRE_INDEX,
    coord_to_bit,
    coord_to_index,
    coords_to_bitboard,
    index_to_coord,
)
from engine.movegen import blocked_mask, legal_move_directions
from simulator.sim import (
    GameSimulator,
    SimConfig,
    bomb_action,
    move_action,
)


class TestSimulatorMovementAndCollisions(unittest.TestCase):
    def test_normal_movement_and_trail_creation(self) -> None:
        state = GameSimulator.create_match(
            SimConfig(seed=1, num_obstacles=0, bomb_spawn_turn=-1),
            obstacles_bb=0,
        )
        self.assertEqual(state.turn, 1)
        self.assertEqual(index_to_coord(state.pos_a), (4, 3))
        self.assertEqual(index_to_coord(state.pos_b), (4, 5))

        GameSimulator.step_turn(state, move_action("N"), move_action("S"))
        self.assertFalse(state.done)
        self.assertEqual(state.turn, 2)
        self.assertEqual(index_to_coord(state.pos_a), (3, 3))
        self.assertEqual(index_to_coord(state.pos_b), (5, 5))
        self.assertTrue((state.trails_bb >> coord_to_index(4, 3)) & 1)
        self.assertTrue((state.trails_bb >> coord_to_index(4, 5)) & 1)

    def test_same_destination_collision_blocks_both_and_creates_trail(self) -> None:
        state = GameSimulator.create_match(
            SimConfig(seed=2, num_obstacles=0, bomb_spawn_turn=-1),
            obstacles_bb=0,
        )
        # Both A (4,3) -> E=(4,4) and B (4,5) -> W=(4,4)
        GameSimulator.step_turn(state, move_action("E"), move_action("W"))
        self.assertFalse(state.done)
        self.assertEqual(index_to_coord(state.pos_a), (4, 3))
        self.assertEqual(index_to_coord(state.pos_b), (4, 5))
        # Chosen square (4,4) becomes trail; starting squares do NOT
        self.assertTrue((state.trails_bb >> CENTRE_INDEX) & 1)
        self.assertFalse((state.trails_bb >> coord_to_index(4, 3)) & 1)
        self.assertFalse((state.trails_bb >> coord_to_index(4, 5)) & 1)

    def test_collision_on_bomb_pickup_destroys_pickup(self) -> None:
        state = GameSimulator.create_match(
            SimConfig(seed=3, num_obstacles=0, bomb_spawn_turn=1),
            obstacles_bb=0,
        )
        self.assertTrue(state.pickup_active)
        # Both step onto (4,4)
        GameSimulator.step_turn(state, move_action("E"), move_action("W"))
        self.assertFalse(state.pickup_active)
        self.assertFalse(state.has_bomb_a)
        self.assertFalse(state.has_bomb_b)
        self.assertTrue((state.trails_bb >> CENTRE_INDEX) & 1)
        self.assertEqual(index_to_coord(state.pos_a), (4, 3))
        self.assertEqual(index_to_coord(state.pos_b), (4, 5))

    def test_cannot_move_into_start_of_turn_opponent_square(self) -> None:
        state = GameSimulator.create_match(
            SimConfig(seed=4, num_obstacles=0, bomb_spawn_turn=-1, max_strikes=2),
            obstacles_bb=0,
            pos_a=(4, 4),
            pos_b=(4, 5),
        )
        # A tries to move E onto (4,5) occupied by B at start of turn -> strike!
        GameSimulator.step_turn(state, move_action("E"), move_action("E"))
        self.assertEqual(state.strikes_a, 1)
        self.assertEqual(index_to_coord(state.pos_a), (4, 4))  # did not move
        self.assertEqual(index_to_coord(state.pos_b), (4, 6))  # B moved cleanly

        # Second invalid move forfeits match
        GameSimulator.step_turn(state, move_action("W"), move_action("E"))
        # Note: W from (4,4) is valid; test second strike via obstacle
        state2 = GameSimulator.create_match(
            SimConfig(seed=5, num_obstacles=0, bomb_spawn_turn=-1, max_strikes=2),
            obstacles_bb=coord_to_bit(3, 3),
        )
        GameSimulator.step_turn(state2, move_action("N"), move_action("N"))
        self.assertEqual(state2.strikes_a, 1)
        GameSimulator.step_turn(state2, move_action("N"), move_action("N"))
        self.assertTrue(state2.done)
        self.assertEqual(state2.winner, "B")
        self.assertEqual(state2.reason, "A_max_strikes")

    def test_placed_bomb_blocks_movement_and_simultaneous_bomb_placement(self) -> None:
        state = GameSimulator.create_match(
            SimConfig(seed=6, num_obstacles=0, bomb_spawn_turn=1),
            obstacles_bb=0,
        )
        # Turn 1: A picks up bomb at (4,4), B moves E to (4,6)
        GameSimulator.step_turn(state, move_action("E"), move_action("E"))
        self.assertTrue(state.has_bomb_a)
        self.assertFalse(state.pickup_active)

        # Turn 2: A places bomb (cd=2) while B moves S to (5,6)
        GameSimulator.step_turn(state, bomb_action(2), move_action("S"))
        self.assertIsNotNone(state.placed)
        assert state.placed is not None
        self.assertEqual(state.placed.pos_idx, CENTRE_INDEX)
        self.assertEqual(state.placed.placed_turn, 2)
        self.assertEqual(index_to_coord(state.pos_a), (4, 4))
        self.assertEqual(index_to_coord(state.pos_b), (5, 6))

        # Turn 3: A steps off to (3,4) (N); B moves W to (5,5) (still inside 3x3 of (4,4)!)
        GameSimulator.step_turn(state, move_action("N"), move_action("W"))
        self.assertEqual(index_to_coord(state.pos_a), (3, 4))
        self.assertEqual(index_to_coord(state.pos_b), (5, 5))

        # Turn 4 (placed_turn=2, cd=2 -> explodes after Move!):
        # B attempts illegal move NW onto placed bomb (4,4) -> strike & stays at (5,5), gets blasted!
        GameSimulator.step_turn(state, move_action("N"), move_action("NW"))
        self.assertEqual(state.strikes_b, 1)
        self.assertTrue(state.done)
        self.assertEqual(state.winner, "A")
        self.assertEqual(state.reason, "B_eliminated_by_blast")


class TestSimulatorBombSpawningAndVictory(unittest.TestCase):
    def test_bomb_spawn_clears_centre_trail(self) -> None:
        state = GameSimulator.create_match(
            SimConfig(seed=7, num_obstacles=0, bomb_spawn_turn=3),
            obstacles_bb=0,
        )
        # Turn 1: A moves onto (4,4), B moves E to (4,6)
        GameSimulator.step_turn(state, move_action("E"), move_action("E"))
        # Turn 2: A moves off (4,4) to (3,4), leaving a trail on (4,4)
        GameSimulator.resolve_actions(state, move_action("N"), move_action("E"))
        self.assertTrue((state.trails_bb >> CENTRE_INDEX) & 1)
        # Step 1 (Start) of Turn 3: spawn_turn=3, centre unoccupied -> trail cleared & pickup appears!
        GameSimulator.begin_turn(state)
        self.assertEqual(state.turn, 3)
        self.assertTrue(state.pickup_active)
        self.assertFalse((state.trails_bb >> CENTRE_INDEX) & 1)

    def test_bomb_spawn_delays_then_expires_after_turn_12(self) -> None:
        state = GameSimulator.create_match(
            SimConfig(seed=8, num_obstacles=0, bomb_spawn_turn=10),
            obstacles_bb=0,
            pos_a=(4, 4),
            pos_b=(0, 0),
        )
        # Keep A stepping on/off or let's step A onto (4,4) on Turn 9 so A sits on (4,4) at Turn 10..12
        # Actually use a board where A moves onto (4,4) at Turn 9, wait:
        # Easier: start A at (4,3), move onto (4,4) on Turn 9? No, you can't stay on (4,4) without a bomb!
        # Wait: A can bounce? No, moving leaves a trail! Only way centre stays occupied through Turn 12 is
        # if A arrives at (4,4) on Turn 9 (before Turn 10) and leaves on Turn 10 -> then on Turn 10 Start A is on (4,4) so it delays to Turn 11!
        state_delay = GameSimulator.create_match(
            SimConfig(seed=8, num_obstacles=0, bomb_spawn_turn=3),
            obstacles_bb=0,
            pos_a=(4, 3),
            pos_b=(0, 0),
        )
        # Turn 1: A -> (4,4)
        GameSimulator.step_turn(state_delay, move_action("E"), move_action("E"))
        # Turn 2: A -> (3,4) — wait, at Turn 2 Step 1 A was at (4,4), spawn_turn=3 not yet reached.
        # Put A onto (4,4) ON Turn 2 so at Turn 3 Step 1 A is on (4,4)!
        state_d2 = GameSimulator.create_match(
            SimConfig(seed=8, num_obstacles=0, bomb_spawn_turn=3),
            obstacles_bb=0,
            pos_a=(4, 2),
            pos_b=(0, 0),
        )
        GameSimulator.step_turn(state_d2, move_action("E"), move_action("E"))  # T1: A->(4,3)
        GameSimulator.step_turn(state_d2, move_action("E"), move_action("E"))  # T2: A->(4,4)
        # Now at Turn 3 Step 1, A is ON (4,4), so bomb waits!
        self.assertEqual(state_d2.turn, 3)
        self.assertFalse(state_d2.pickup_active)
        # T3: A leaves (4,4) -> (3,4); now Turn 4 Step 1 centre is unoccupied -> bomb spawns!
        GameSimulator.step_turn(state_d2, move_action("N"), move_action("E"))
        self.assertEqual(state_d2.turn, 4)
        self.assertTrue(state_d2.pickup_active)

        # Expiration check: if bomb_spawn_turn=12 and A stands on (4,4) at Turn 12 Step 1, then leaves on T12:
        state_exp = GameSimulator.create_match(
            SimConfig(seed=9, num_obstacles=0, bomb_spawn_turn=12),
            obstacles_bb=0,
            pos_a=(4, 4),
            pos_b=(0, 0),
        )
        state_exp.turn = 11
        GameSimulator.step_turn(state_exp, move_action("N"), move_action("S"))
        # Note: on T11->T12 A moved off (4,4); instead test begin_turn(12) while A is on (4,4):
        state_exp2 = GameSimulator.create_match(
            SimConfig(seed=10, num_obstacles=0, bomb_spawn_turn=12),
            obstacles_bb=0,
            pos_a=(4, 4),
            pos_b=(0, 0),
            begin_first_turn=False,
        )
        state_exp2.turn = 11
        GameSimulator.begin_turn(state_exp2)  # T12 Start with A on (4,4)
        self.assertFalse(state_exp2.pickup_active)
        GameSimulator.step_turn(state_exp2, move_action("N"), move_action("S"))  # T12->T13
        self.assertEqual(state_exp2.turn, 13)
        self.assertFalse(state_exp2.pickup_active)
        self.assertTrue(state_exp2.pickup_resolved)

    def test_obstacle_flag_during_blast(self) -> None:
        obs = coord_to_bit(3, 4)
        # Default destroy_obstacles=False (PDF rulebook p. 5)
        s_keep = GameSimulator.create_match(
            SimConfig(seed=11, bomb_spawn_turn=-1, destroy_obstacles=False),
            obstacles_bb=obs,
            pos_a=(4, 4),
            pos_b=(8, 8),
        )
        s_keep.has_bomb_a = True
        GameSimulator.step_turn(s_keep, bomb_action(2), move_action("W"))  # T1 place
        GameSimulator.step_turn(s_keep, move_action("S"), move_action("W"))  # T2 -> (5,4)
        GameSimulator.step_turn(s_keep, move_action("S"), move_action("W"))  # T3 -> (6,4), blast!
        self.assertEqual(s_keep.obstacles_bb, obs)

        # Toggle destroy_obstacles=True (per SDK docstring wording)
        s_clear = GameSimulator.create_match(
            SimConfig(seed=11, bomb_spawn_turn=-1, destroy_obstacles=True),
            obstacles_bb=obs,
            pos_a=(4, 4),
            pos_b=(8, 8),
        )
        s_clear.has_bomb_a = True
        GameSimulator.step_turn(s_clear, bomb_action(2), move_action("W"))
        GameSimulator.step_turn(s_clear, move_action("S"), move_action("W"))
        GameSimulator.step_turn(s_clear, move_action("S"), move_action("W"))
        self.assertEqual(s_clear.obstacles_bb, 0)

    def test_both_eliminated_in_blast_is_draw(self) -> None:
        state = GameSimulator.create_match(
            SimConfig(seed=12, bomb_spawn_turn=-1),
            obstacles_bb=0,
            pos_a=(4, 4),
            pos_b=(4, 6),
        )
        state.has_bomb_a = True
        GameSimulator.step_turn(state, bomb_action(2), move_action("W"))  # B->(4,5), A places at (4,4)
        GameSimulator.step_turn(state, move_action("W"), move_action("S"))  # A->(4,3), B->(5,5)
        # T3: A stays inside (4,3) -> (3,3), B moves to (4,5) -> both inside 3x3 of (4,4)!
        GameSimulator.step_turn(state, move_action("N"), move_action("N"))
        self.assertTrue(state.done)
        self.assertIsNone(state.winner)
        self.assertEqual(state.reason, "both_eliminated_by_blast")

    def test_no_legal_moves_at_start_loses_even_with_bomb(self) -> None:
        obs = coords_to_bitboard([(0, 1), (1, 0), (1, 1)])
        state = GameSimulator.create_match(
            SimConfig(seed=13, bomb_spawn_turn=-1),
            obstacles_bb=obs,
            pos_a=(0, 0),
            pos_b=(8, 8),
            begin_first_turn=False,
        )
        state.has_bomb_a = True
        GameSimulator.begin_turn(state)
        self.assertTrue(state.done)
        self.assertEqual(state.winner, "B")
        self.assertEqual(state.reason, "A_no_moves")


class TestSimulatorFogOfWarAndSeededMatches(unittest.TestCase):
    def test_fog_of_war_hides_out_of_vision_cells_and_enemy_cd(self) -> None:
        trails = coords_to_bitboard([(0, 0), (2, 2), (4, 4), (7, 7)])
        state = GameSimulator.create_match(
            SimConfig(seed=14, bomb_spawn_turn=-1),
            obstacles_bb=0,
            pos_a=(0, 0),
            pos_b=(8, 8),
            trails_bb=trails,
        )
        state.has_bomb_b = True
        GameSimulator.step_turn(state, move_action("E"), bomb_action(4))
        obs_a = GameSimulator.observe(state, "A")
        obs_b = GameSimulator.observe(state, "B")

        # A is at (0, 1): 5x5 covers rows 0..2, cols 0..3
        self.assertEqual(obs_a.pos, (0, 1))
        self.assertIsNone(obs_a.opp)  # B at (8,8) hidden
        self.assertEqual(set(obs_a.trails), {(0, 0), (2, 2)})  # (4,4) and (7,7) hidden!
        self.assertIsNotNone(obs_a.placed)
        assert obs_a.placed is not None
        self.assertEqual(obs_a.placed.pos, (8, 8))  # bomb location globally visible
        self.assertIsNone(obs_a.placed.cd)  # enemy countdown hidden!

        # B is bomb owner: sees own countdown
        assert obs_b.placed is not None
        self.assertEqual(obs_b.placed.cd, 4)

    def test_deterministic_full_match_run(self) -> None:
        def make_policy(seed: int):
            rng = random.Random(seed)
            def _policy(obs):
                # Simple legal-only random policy using obs
                # Note: full match runner shouldn't crash and should reproduce identically
                r, c = obs.pos
                from engine.bitboard import DIR_DELTAS, DIRECTIONS
                candidates = []
                blocked = set(obs.trails)
                if obs.opp is not None:
                    blocked.add(obs.opp)
                if obs.placed is not None:
                    blocked.add(obs.placed.pos)
                for d in DIRECTIONS:
                    nr, nc = r + DIR_DELTAS[d][0], c + DIR_DELTAS[d][1]
                    if 0 <= nr < 9 and 0 <= nc < 9 and (nr, nc) not in blocked:
                        candidates.append(d)
                if not candidates:
                    return move_action("N")
                return move_action(rng.choice(candidates))
            return _policy

        res1 = GameSimulator.run_match(
            make_policy(101), make_policy(202), SimConfig(seed=42, num_obstacles=4)
        )
        res2 = GameSimulator.run_match(
            make_policy(101), make_policy(202), SimConfig(seed=42, num_obstacles=4)
        )
        self.assertEqual(res1.winner, res2.winner)
        self.assertEqual(res1.turns, res2.turns)
        self.assertEqual(res1.reason, res2.reason)
        self.assertGreater(res1.turns, 1)


if __name__ == "__main__":
    unittest.main()
