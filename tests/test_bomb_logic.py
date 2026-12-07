"""Unit tests for bomb logic, countdown simulation, escape routes, and trap scoring."""

from __future__ import annotations

import unittest

from engine.bitboard import (
    BLAST_MASKS,
    bitboard_to_coords,
    coord_to_bit,
    coord_to_index,
    coords_to_bitboard,
)
from engine.bomb_logic import (
    BOMB_COUNTDOWNS,
    active_danger_mask,
    analyze_mobility,
    apply_explosion,
    can_escape_bomb_zone,
    detonation_turn,
    evaluate_bomb_placement,
    evaluate_explosion_consequences,
    find_escape_routes,
    has_safe_escape,
    possible_countdowns,
    remaining_fuse,
    score_bomb_placements,
    simulate_bomb_turn,
    validate_bomb_placement,
)


class TestBombValidation(unittest.TestCase):
    def test_valid_countdowns(self) -> None:
        pos_idx = coord_to_index(4, 4)
        for cd in BOMB_COUNTDOWNS:
            res = validate_bomb_placement(
                has_bomb=True,
                pos_idx=pos_idx,
                countdown=cd,
                obstacles_bb=0,
                trails_bb=0,
            )
            self.assertTrue(res.is_valid, f"Expected countdown {cd} to be valid")

    def test_invalid_countdowns_rejected(self) -> None:
        pos_idx = coord_to_index(4, 4)
        for bad_cd in (-1, 0, 1, 6, 10):
            res = validate_bomb_placement(
                has_bomb=True,
                pos_idx=pos_idx,
                countdown=bad_cd,
                obstacles_bb=0,
                trails_bb=0,
            )
            self.assertFalse(res.is_valid, f"Expected countdown {bad_cd} to be invalid")

    def test_no_bomb_or_existing_bomb_rejected(self) -> None:
        pos_idx = coord_to_index(4, 4)
        self.assertFalse(
            validate_bomb_placement(
                has_bomb=False, pos_idx=pos_idx, countdown=3, obstacles_bb=0, trails_bb=0
            ).is_valid
        )
        self.assertFalse(
            validate_bomb_placement(
                has_bomb=True,
                pos_idx=pos_idx,
                countdown=3,
                obstacles_bb=0,
                trails_bb=0,
                existing_bomb_idx=coord_to_index(2, 2),
            ).is_valid
        )

    def test_cannot_place_with_zero_normal_moves(self) -> None:
        pos_idx = coord_to_index(0, 0)
        trails = coords_to_bitboard([(0, 1), (1, 0), (1, 1)])
        res = validate_bomb_placement(
            has_bomb=True,
            pos_idx=pos_idx,
            countdown=2,
            obstacles_bb=0,
            trails_bb=trails,
        )
        self.assertFalse(res.is_valid)


class TestBombCountdownAndBlastGeometry(unittest.TestCase):
    def test_pdf_figure_9_countdown_progression(self) -> None:
        # Turn 8 place with cd=3 -> Turn 9 (2 left), Turn 10 (1 left), Turn 11 (Blast)
        self.assertEqual(detonation_turn(placed_turn=8, countdown=3), 11)
        self.assertEqual(remaining_fuse(8, 3, 9), 2)
        self.assertEqual(remaining_fuse(8, 3, 10), 1)
        self.assertEqual(remaining_fuse(8, 3, 11), 0)

        bomb_idx = coord_to_index(4, 4)
        my_safe = coord_to_index(1, 1)
        opp_hit = coord_to_index(4, 5)
        trails = coords_to_bitboard([(3, 4), (4, 3), (0, 0)])

        s9 = simulate_bomb_turn(
            bomb_idx=bomb_idx,
            placed_turn=8,
            countdown=3,
            current_turn=9,
            trails_bb=trails,
            obstacles_bb=0,
            my_idx_after_move=my_safe,
            opp_idx_after_move=opp_hit,
        )
        self.assertTrue(s9.active)
        self.assertFalse(s9.detonated)
        self.assertEqual(s9.remaining_turns, 2)
        self.assertFalse(s9.opp_eliminated)

        s11 = simulate_bomb_turn(
            bomb_idx=bomb_idx,
            placed_turn=8,
            countdown=3,
            current_turn=11,
            trails_bb=trails,
            obstacles_bb=0,
            my_idx_after_move=my_safe,
            opp_idx_after_move=opp_hit,
        )
        self.assertFalse(s11.active)
        self.assertTrue(s11.detonated)
        self.assertFalse(s11.my_eliminated)
        self.assertTrue(s11.opp_eliminated)
        # (3, 4) and (4, 3) cleared; (0, 0) preserved
        self.assertEqual(bitboard_to_coords(s11.new_trails_bb), [(0, 0)])

    def test_corner_and_edge_explosions(self) -> None:
        corner_idx = coord_to_index(0, 0)
        obs = coord_to_bit(0, 1)
        trails = coords_to_bitboard([(1, 0), (1, 1), (4, 4)])
        new_trails, new_obs, my_elim, opp_elim = apply_explosion(
            corner_idx,
            trails_bb=trails,
            obstacles_bb=obs,
            my_idx=coord_to_index(1, 1),  # inside 3x3 of (0,0)
            opp_idx=coord_to_index(2, 2),  # outside 3x3 of (0,0)
            destroy_obstacles=False,
        )
        self.assertEqual(BLAST_MASKS[corner_idx].bit_count(), 4)
        self.assertTrue(my_elim)
        self.assertFalse(opp_elim)
        self.assertEqual(bitboard_to_coords(new_trails), [(4, 4)])
        self.assertEqual(new_obs, obs)  # PDF rule: fixed obstacles remain

        # Edge explosion at (0, 4) affects 6 cells
        edge_idx = coord_to_index(0, 4)
        self.assertEqual(BLAST_MASKS[edge_idx].bit_count(), 6)

    def test_possible_countdowns_and_danger_mask(self) -> None:
        self.assertEqual(possible_countdowns(placed_turn=8, current_turn=8), (2, 3, 4, 5))
        self.assertEqual(possible_countdowns(placed_turn=8, current_turn=10), (2, 3, 4, 5))
        self.assertEqual(possible_countdowns(placed_turn=8, current_turn=11), (3, 4, 5))
        self.assertEqual(possible_countdowns(placed_turn=8, current_turn=13), (5,))

        b_idx = coord_to_index(4, 4)
        self.assertEqual(active_danger_mask(b_idx, 8, 9), 0)
        self.assertEqual(active_danger_mask(b_idx, 8, 10), BLAST_MASKS[b_idx])
        self.assertEqual(active_danger_mask(b_idx, 8, 13), BLAST_MASKS[b_idx])
        self.assertEqual(active_danger_mask(b_idx, 8, 14), 0)

    def test_explosion_consequence_evaluation(self) -> None:
        # Bomb at (4,4) clears dividing trail wall
        trails = coords_to_bitboard([(3, 4), (4, 3), (4, 5), (5, 4)])
        conseq = evaluate_explosion_consequences(
            bomb_idx=coord_to_index(4, 4),
            obstacles_bb=0,
            trails_bb=trails,
            my_idx=coord_to_index(2, 4),
            opp_idx=coord_to_index(6, 4),
        )
        self.assertEqual(conseq.trails_cleared_count, 4)
        self.assertFalse(conseq.my_in_blast)
        self.assertFalse(conseq.opp_in_blast)


class TestEscapeRouteAndForcedMovement(unittest.TestCase):
    def test_open_board_escape_available(self) -> None:
        my_idx = coord_to_index(4, 4)
        esc = find_escape_routes(
            start_idx=my_idx,
            bomb_idx=my_idx,
            countdown=2,
            obstacles_bb=0,
            trails_bb=0,
        )
        self.assertTrue(esc.can_escape)
        self.assertEqual(esc.min_escape_steps, 2)
        self.assertGreater(esc.safe_terminal_cells, 0)
        self.assertGreater(esc.post_blast_mobility_max, 0)

    def test_self_elimination_prevented_when_boxed_inside_blast(self) -> None:
        # Agent at (0, 0) surrounded by obstacles outside its 3x3 zone: can move inside (0,1),(1,0),(1,1)
        # so Start check passes, but cannot leave BLAST_MASKS[(0,0)] -> self-elimination!
        my_idx = coord_to_index(0, 0)
        wall = coords_to_bitboard([(0, 2), (1, 2), (2, 0), (2, 1), (2, 2)])
        esc = find_escape_routes(
            start_idx=my_idx,
            bomb_idx=my_idx,
            countdown=2,
            obstacles_bb=wall,
            trails_bb=0,
        )
        self.assertFalse(esc.can_escape)
        self.assertFalse(
            has_safe_escape(
                start_idx=my_idx, bomb_idx=my_idx, countdown=3, obstacles_bb=wall, trails_bb=0
            )
        )

        ev = evaluate_bomb_placement(
            my_idx=my_idx,
            countdown=2,
            has_bomb=True,
            obstacles_bb=wall,
            trails_bb=0,
        )
        self.assertTrue(ev.is_legal)
        self.assertFalse(ev.is_safe)
        self.assertLess(ev.score, -1000.0)

    def test_forced_movement_single_corridor_can_still_escape_long_fuse(self) -> None:
        # Opponent at (4, 4), only 1 legal move: East -> (4, 5) -> (4, 6) -> open board.
        # With bomb at (4, 3) and countdown=2: (4,4)->(4,5) is 1 step (still in 3x3 of (4,3)? No, (4,5) is 2 cols away!).
        # Actually put bomb at (4, 4), opponent at (4, 5) with single corridor E -> (4,6) -> (4,7).
        # Bomb blast at (4,4) covers col 3..5; (4,6) is OUTSIDE blast in 1 step!
        # So single legal move does NOT guarantee trapped when countdown >= 2.
        trails = coords_to_bitboard(
            [(3, 4), (3, 5), (3, 6), (5, 4), (5, 5), (5, 6), (4, 3)]
        )
        mob = analyze_mobility(
            pos_idx=coord_to_index(4, 5),
            obstacles_bb=0,
            trails_bb=trails,
            other_idx=coord_to_index(4, 4),
        )
        self.assertEqual(mob.legal_moves, 1)
        self.assertTrue(mob.single_viable_route)
        self.assertTrue(
            can_escape_bomb_zone(
                agent_idx=coord_to_index(4, 5),
                bomb_idx=coord_to_index(4, 4),
                countdown=2,
                obstacles_bb=0,
                trails_bb=trails,
                other_idx=coord_to_index(4, 4),
            )
        )

    def test_dead_end_and_opponent_trap_evaluation(self) -> None:
        # Trap opponent at (0, 0) by placing bomb at (1, 1) while blocking (0,2),(1,2),(2,0),(2,1),(2,2)
        # Wait: (0,0) can only reach (0,1), (1,0), all inside 3x3 of (1,1)!
        # Meanwhile our agent at (1, 1) can escape South-East if (2, 2) is open, wait:
        # Keep (0,2),(1,2),(2,0),(2,1) blocked, leave (2,2) -> (3,3) open for our escape,
        # while (0,0) cannot reach (2,2) because (1,1) has the placed bomb!
        my_idx = coord_to_index(1, 1)
        opp_idx = coord_to_index(0, 0)
        obs = coords_to_bitboard([(0, 2), (1, 2), (2, 0), (2, 1)])
        ev = evaluate_bomb_placement(
            my_idx=my_idx,
            countdown=2,
            has_bomb=True,
            obstacles_bb=obs,
            trails_bb=0,
            opp_idx=opp_idx,
        )
        self.assertTrue(ev.is_legal)
        self.assertTrue(ev.is_safe)
        self.assertEqual(ev.opp_trapped_prob, 1.0)
        self.assertGreater(ev.score, 50.0)

    def test_hidden_opponent_does_not_fabricate_trap_score(self) -> None:
        my_idx = coord_to_index(4, 4)
        ranked = score_bomb_placements(
            my_idx=my_idx,
            has_bomb=True,
            obstacles_bb=0,
            trails_bb=0,
            opp_idx=-1,
        )
        self.assertEqual(len(ranked), 4)
        for ev in ranked:
            self.assertEqual(ev.opp_trapped_prob, 0.0)


if __name__ == "__main__":
    unittest.main()
