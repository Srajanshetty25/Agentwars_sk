"""Persistent partial-observability match-state tracker for AgentWars.

Maintains confirmed, remembered, and uncertain board information across turns
under the 5x5 Fog-of-War restriction:
- Never treats unobserved cells as confirmed empty.
- Never fabricates opponent positions or unknown bomb countdowns.
- Clears trails in the 3x3 blast zone upon confirmed out-of-vision explosions
  (fixing the stale-trail quirk in ``client.board.BoardState``).
- Uses global game events (pickup collection, bomb placement, collisions, and
  newly discovered trails) to tighten opponent localization legally.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from engine.bitboard import (
    BLAST_MASKS,
    BOARD_SIZE,
    CENTRE,
    CENTRE_BIT,
    CENTRE_INDEX,
    FULL_BOARD_MASK,
    NEIGHBOR_MASKS,
    NUM_CELLS,
    VISION_MASKS,
    Coord,
    bitboard_to_coords,
    coord_to_index,
    coords_to_bitboard,
    expand_neighbors,
    index_to_coord,
    step_coord,
)
from engine.bomb_logic import BOMB_COUNTDOWNS, possible_countdowns


@dataclass(frozen=True, slots=True)
class OpponentEstimate:
    """Snapshot of what is known or deduced about the opponent."""

    visible: bool
    confirmed_pos: Coord | None
    last_known_pos: Coord
    last_confirmed_turn: int
    possible_positions_mask: int
    possible_count: int
    confidence: float
    has_bomb_est: bool


class MatchStateTracker:
    """Persistent Fog-of-War memory and deductive belief tracker for one match."""

    def __init__(
        self,
        start: Any,
        *,
        destroy_obstacles: bool = False,
        confidence_half_life: float = 6.0,
    ) -> None:
        self.you: str = str(start.you)
        self.size: int = int(getattr(start, "size", BOARD_SIZE))
        self.my_pos: Coord = tuple(start.pos)  # type: ignore[assignment]
        self.my_idx: int = coord_to_index(self.my_pos[0], self.my_pos[1])
        self.opp_start: Coord = tuple(start.opp_start)  # type: ignore[assignment]
        self.opp_start_idx: int = coord_to_index(self.opp_start[0], self.opp_start[1])

        self.obstacles_bb: int = coords_to_bitboard(tuple(c) for c in start.obstacles)
        self.destroy_obstacles: bool = destroy_obstacles
        self.confidence_half_life: float = max(1.0, float(confidence_half_life))

        self.turn: int = 0
        self.visible_mask: int = VISION_MASKS[self.my_idx]
        self.visited_vision_bb: int = self.visible_mask

        # Trail and emptiness tracking
        self.observed_trails_bb: int = 0
        self.confirmed_empty_bb: int = (
            self.visible_mask & ~self.obstacles_bb & ~self.observed_trails_bb & FULL_BOARD_MASK
        )
        self.last_seen_turn: list[int] = [
            0 if ((self.visible_mask >> i) & 1) else -1 for i in range(NUM_CELLS)
        ]
        self.cell_confidence: list[float] = [
            1.0
            if (((self.visible_mask | self.obstacles_bb) >> i) & 1)
            else 0.0
            for i in range(NUM_CELLS)
        ]
        self.cell_trail_prob: list[float] = [0.0] * NUM_CELLS

        # Pickup & Bomb history
        self.pickup_active: bool = False
        self.pickup_ever_seen: bool = False
        self.pickup_appeared_turn: int | None = None
        self.pickup_gone_turn: int | None = None
        self.pickup_collector: str | None = None  # "YOU" | "OPP" | "DESTROYED" | None

        self.placed_pos_idx: int = -1
        self.placed_turn: int = -1
        self.placed_cd: int | None = None
        self.placed_owner: str | None = None  # "YOU" | "OPP" | None
        self.possible_bomb_cds: tuple[int, ...] = ()
        self.explosion_history: list[tuple[int, int]] = []  # (turn_detonated, bomb_idx)

        # Opponent localization state
        self.opp_visible: bool = False
        self.opp_confirmed_pos: Coord | None = self.opp_start
        self.opp_last_known_pos: Coord = self.opp_start
        self.opp_last_confirmed_turn: int = 0
        self.opp_possible_mask: int = 1 << self.opp_start_idx
        self.opp_has_bomb_est: bool = False
        self.opp_pos_probs: list[float] = [0.0] * NUM_CELLS
        self.opp_pos_probs[self.opp_start_idx] = 1.0
        self.opp_move_history: list[tuple[int, Coord]] = [(0, self.opp_start)]

        # Action & observation history
        self.prev_pos_idx: int = self.my_idx
        self.last_submitted_action: Any = None
        self.last_submitted_turn: int = -1
        self.prev_obs: Any = None
        self.obs_history: list[Any] = []
        self.strikes: int = 0

    def record_action(self, turn: int, action: Any) -> None:
        """Record the action chosen on ``turn`` to improve next-turn deduction."""
        self.last_submitted_turn = int(turn)
        self.last_submitted_action = action

    def update(self, obs: Any) -> OpponentEstimate:
        """Update tracker state from a new 5x5 Fog-of-War observation."""
        t = int(obs.t)
        prev_t = self.turn
        prev_my_idx = self.my_idx
        prev_pickup = self.pickup_active
        prev_placed_idx = self.placed_pos_idx
        prev_placed_pt = self.placed_turn
        prev_placed_owner = self.placed_owner

        new_pos: Coord = tuple(obs.pos)  # type: ignore[assignment]
        new_idx = coord_to_index(new_pos[0], new_pos[1])
        new_opp: Coord | None = tuple(obs.opp) if obs.opp is not None else None  # type: ignore[assignment]
        new_vis_mask = VISION_MASKS[new_idx]
        vis_trails_bb = coords_to_bitboard(tuple(c) for c in obs.trails)
        new_pickup = bool(obs.pickup)
        new_has_bomb = bool(obs.has_bomb)
        new_placed = obs.placed

        # ------------------------------------------------------------------
        # 1. Detect whether we moved, stayed (bomb), or collided on last turn
        # ------------------------------------------------------------------
        collided_target_idx = -1
        we_placed_bomb = False
        if self.last_submitted_turn == prev_t and self.last_submitted_action is not None:
            act_kind = getattr(self.last_submitted_action, "kind", None)
            if act_kind == "BOMB":
                we_placed_bomb = True
            elif act_kind == "MOVE" and new_idx == prev_my_idx:
                act_dir = getattr(self.last_submitted_action, "dir", None)
                if act_dir is not None:
                    intended = step_coord(prev_my_idx // BOARD_SIZE, prev_my_idx % BOARD_SIZE, act_dir)
                    if intended is not None:
                        collided_target_idx = coord_to_index(intended[0], intended[1])

        # ------------------------------------------------------------------
        # 2. Confirmed explosion handling (even outside 5x5 vision!)
        # ------------------------------------------------------------------
        if prev_placed_idx >= 0 and new_placed is None:
            blast_bb = BLAST_MASKS[prev_placed_idx]
            self.observed_trails_bb &= ~blast_bb & FULL_BOARD_MASK
            if self.destroy_obstacles:
                self.obstacles_bb &= ~blast_bb & FULL_BOARD_MASK
            self.explosion_history.append((max(prev_t, t - 1), prev_placed_idx))

            tmp = blast_bb
            while tmp:
                lsb = tmp & -tmp
                idx = lsb.bit_length() - 1
                self.cell_trail_prob[idx] = 0.0
                if not ((self.obstacles_bb >> idx) & 1):
                    self.last_seen_turn[idx] = max(prev_t, t - 1)
                tmp ^= lsb

        # ------------------------------------------------------------------
        # 3. Reconcile 5x5 visible trails & retain memory outside 5x5
        # ------------------------------------------------------------------
        # Note: if we just moved cleanly from prev_my_idx to new_idx, prev_my_idx
        # has a trail (unless cleared by a bomb explosion on that same turn).
        prev_observed_trails_bb = self.observed_trails_bb
        self.observed_trails_bb = (self.observed_trails_bb & ~new_vis_mask) | (vis_trails_bb & new_vis_mask)

        # Newly discovered trails inside FOV that weren't caused by our move/collision
        newly_seen_trails_bb = (self.observed_trails_bb & ~prev_observed_trails_bb) & new_vis_mask
        if prev_my_idx != new_idx:
            newly_seen_trails_bb &= ~(1 << prev_my_idx)
        if collided_target_idx >= 0:
            newly_seen_trails_bb &= ~(1 << collided_target_idx)

        self.turn = t
        self.prev_pos_idx = prev_my_idx
        self.my_pos = new_pos
        self.my_idx = new_idx
        self.visible_mask = new_vis_mask
        self.visited_vision_bb |= new_vis_mask
        self.strikes = int(obs.strikes)

        # ------------------------------------------------------------------
        # 4. Update pickup & active placed-bomb tracking
        # ------------------------------------------------------------------
        if new_pickup and not self.pickup_ever_seen:
            self.pickup_ever_seen = True
            self.pickup_appeared_turn = t

        opp_collected_pickup = False
        if prev_pickup and not new_pickup:
            self.pickup_gone_turn = t
            if new_idx == CENTRE_INDEX and new_has_bomb:
                self.pickup_collector = "YOU"
            elif collided_target_idx == CENTRE_INDEX:
                self.pickup_collector = "DESTROYED"
            else:
                self.pickup_collector = "OPP"
                opp_collected_pickup = True
                self.opp_has_bomb_est = True

        self.pickup_active = new_pickup

        opp_placed_bomb_idx = -1
        if new_placed is not None:
            p_coord: Coord = tuple(new_placed.pos)  # type: ignore[assignment]
            self.placed_pos_idx = coord_to_index(p_coord[0], p_coord[1])
            self.placed_turn = int(new_placed.pt)
            self.placed_cd = int(new_placed.cd) if new_placed.cd is not None else None
            if prev_placed_idx < 0:
                if self.placed_cd is not None or we_placed_bomb:
                    self.placed_owner = "YOU"
                else:
                    self.placed_owner = "OPP"
                    self.opp_has_bomb_est = False
                    opp_placed_bomb_idx = self.placed_pos_idx
            else:
                self.placed_owner = prev_placed_owner
            if self.placed_cd is not None:
                self.possible_bomb_cds = (self.placed_cd,)
            else:
                self.possible_bomb_cds = possible_countdowns(self.placed_turn, t)
        else:
            self.placed_pos_idx = -1
            self.placed_turn = -1
            self.placed_cd = None
            self.placed_owner = None
            self.possible_bomb_cds = ()

        # ------------------------------------------------------------------
        # 5. Propagate & filter opponent localization (no fabrication)
        # ------------------------------------------------------------------
        # Turn 1 observation arrives before Turn 1's Step 3 (Move) has executed.
        steps_elapsed = 0 if (prev_t == 0 and t == 1) else max(1, t - prev_t)
        confirmed_blk = self.obstacles_bb | self.observed_trails_bb | (1 << new_idx)
        if self.placed_pos_idx >= 0:
            confirmed_blk |= 1 << self.placed_pos_idx

        # Propagate possible positions from prev_t -> t
        poss = self.opp_possible_mask
        for _ in range(min(steps_elapsed, BOARD_SIZE)):
            # Opponent can move 1 step (or stay put via collision / placing bomb)
            poss = (poss | expand_neighbors(poss)) & FULL_BOARD_MASK & ~self.obstacles_bb & ~self.observed_trails_bb
            if self.placed_pos_idx >= 0:
                poss &= ~(1 << self.placed_pos_idx)
        poss &= ~(1 << new_idx)

        # Apply exact observation / deductive event filters
        self.opp_visible = new_opp is not None
        if new_opp is not None:
            opp_idx = coord_to_index(new_opp[0], new_opp[1])
            poss = 1 << opp_idx
            self.opp_confirmed_pos = new_opp
            self.opp_last_known_pos = new_opp
            self.opp_last_confirmed_turn = t
            self.opp_move_history.append((t, new_opp))
        else:
            # Definitely not inside our current 5x5 vision window
            poss &= ~new_vis_mask

            if opp_collected_pickup and not ((new_vis_mask >> CENTRE_INDEX) & 1):
                poss = CENTRE_BIT
                self.opp_confirmed_pos = CENTRE
                self.opp_last_known_pos = CENTRE
                self.opp_last_confirmed_turn = t
                self.opp_move_history.append((t, CENTRE))
            elif opp_placed_bomb_idx >= 0:
                # Opponent chose BOMB on placed_turn (pt == t - 1), stayed on placed.pos
                # during Step 4 (Place), and has not yet moved in Turn t's Step 3 (Move).
                if self.placed_turn == t - 1 and not ((new_vis_mask >> opp_placed_bomb_idx) & 1):
                    poss = 1 << opp_placed_bomb_idx
                    c = index_to_coord(opp_placed_bomb_idx)
                    self.opp_confirmed_pos = c
                    self.opp_last_known_pos = c
                    self.opp_last_confirmed_turn = t
                    self.opp_move_history.append((t, c))
                else:
                    if collided_target_idx >= 0:
                        poss &= (NEIGHBOR_MASKS[opp_placed_bomb_idx] | (1 << opp_placed_bomb_idx))
                    else:
                        poss &= NEIGHBOR_MASKS[opp_placed_bomb_idx]
                    poss &= ~confirmed_blk & ~new_vis_mask
                    self.opp_last_known_pos = index_to_coord(opp_placed_bomb_idx)
                    self.opp_last_confirmed_turn = self.placed_turn
                    self.opp_confirmed_pos = index_to_coord(poss.bit_length() - 1) if poss.bit_count() == 1 else None
            elif collided_target_idx >= 0:
                # We collided with opponent on collided_target_idx -> opponent had to be adjacent
                # to collided_target_idx AND is still on one of those adjacent cells (not in FOV if opp is None)
                poss &= NEIGHBOR_MASKS[collided_target_idx] & ~confirmed_blk & ~new_vis_mask
                self.opp_confirmed_pos = index_to_coord(poss.bit_length() - 1) if poss.bit_count() == 1 else None
            else:
                self.opp_confirmed_pos = index_to_coord(poss.bit_length() - 1) if poss.bit_count() == 1 else None

            # Also if a brand-new trail appeared in FOV at turn t (and last seen at t-1),
            # opponent stood on that square at t-1 and must be in its neighbors at t.
            if newly_seen_trails_bb and self.opp_confirmed_pos is None:
                recent_new_trail = 0
                tmp = newly_seen_trails_bb
                while tmp:
                    lsb = tmp & -tmp
                    idx = lsb.bit_length() - 1
                    if self.last_seen_turn[idx] == t - 1:
                        recent_new_trail |= lsb
                    tmp ^= lsb
                if recent_new_trail:
                    adj = expand_neighbors(recent_new_trail) & ~confirmed_blk & ~new_vis_mask
                    narrowed = poss & adj
                    if narrowed:
                        poss = narrowed
                        if poss.bit_count() == 1:
                            c = index_to_coord(poss.bit_length() - 1)
                            self.opp_confirmed_pos = c
                            self.opp_last_known_pos = c
                            self.opp_last_confirmed_turn = t

        # Safety fallback without fabricating fake certainty if an unforeseen edge emptied `poss`
        if poss == 0:
            poss = FULL_BOARD_MASK & ~confirmed_blk
            if new_opp is None:
                poss &= ~new_vis_mask
            self.opp_confirmed_pos = None

        self.opp_possible_mask = poss
        poss_cnt = poss.bit_count()
        prob_val = 1.0 / poss_cnt if poss_cnt > 0 else 0.0
        for i in range(NUM_CELLS):
            self.opp_pos_probs[i] = prob_val if ((poss >> i) & 1) else 0.0

        # ------------------------------------------------------------------
        # 6. Update cell-level confidence & trail probabilities
        # ------------------------------------------------------------------
        bomb_bit = (1 << self.placed_pos_idx) if self.placed_pos_idx >= 0 else 0
        self.confirmed_empty_bb = (
            new_vis_mask
            & ~self.obstacles_bb
            & ~self.observed_trails_bb
            & ~bomb_bit
            & FULL_BOARD_MASK
        )

        opp_reach_approx = poss | expand_neighbors(poss)
        for i in range(NUM_CELLS):
            bit = 1 << i
            if new_vis_mask & bit:
                self.last_seen_turn[i] = t
                self.cell_confidence[i] = 1.0
                self.cell_trail_prob[i] = 1.0 if (self.observed_trails_bb & bit) else 0.0
            elif self.obstacles_bb & bit:
                self.cell_confidence[i] = 1.0
                self.cell_trail_prob[i] = 0.0
            elif self.observed_trails_bb & bit:
                # Confirmed trail persists permanently until a bomb blast clears it
                self.cell_confidence[i] = 1.0
                self.cell_trail_prob[i] = 1.0
            elif self.last_seen_turn[i] < 0:
                # Never observed: do NOT assume empty!
                self.cell_confidence[i] = 0.0
                self.cell_trail_prob[i] = 0.5 if (opp_reach_approx & bit) else 0.25
            else:
                # Previously seen empty (or blast-cleared), now outside 5x5 FOV: decay confidence
                age = max(0, t - self.last_seen_turn[i])
                decay = math.exp(-age / self.confidence_half_life)
                # Slightly faster decay if opponent could plausibly be nearby
                if opp_reach_approx & bit:
                    decay *= 0.75
                self.cell_confidence[i] = max(0.05, min(0.95, decay))
                self.cell_trail_prob[i] = min(0.85, (1.0 - self.cell_confidence[i]) * 0.6)

        self.prev_obs = obs
        self.obs_history.append(obs)
        return self.opponent_estimate()

    def opponent_estimate(self) -> OpponentEstimate:
        """Return current deductive estimate of opponent position and confidence."""
        cnt = self.opp_possible_mask.bit_count()
        conf = 1.0 / cnt if cnt > 0 else 0.0
        return OpponentEstimate(
            visible=self.opp_visible,
            confirmed_pos=self.opp_confirmed_pos,
            last_known_pos=self.opp_last_known_pos,
            last_confirmed_turn=self.opp_last_confirmed_turn,
            possible_positions_mask=self.opp_possible_mask,
            possible_count=cnt,
            confidence=conf,
            has_bomb_est=self.opp_has_bomb_est,
        )

    def is_in_vision(self, row: int, col: int) -> bool:
        """Return True if ``(row, col)`` is inside the current 5x5 vision window."""
        return bool((self.visible_mask >> coord_to_index(row, col)) & 1)

    def is_confirmed_empty(self, row: int, col: int) -> bool:
        """Return True ONLY if ``(row, col)`` is currently observed empty inside 5x5 FOV."""
        return bool((self.confirmed_empty_bb >> coord_to_index(row, col)) & 1)

    def is_known_blocked(self, row: int, col: int) -> bool:
        """Return True if ``(row, col)`` is a confirmed obstacle, remembered trail, or active bomb."""
        idx = coord_to_index(row, col)
        bit = 1 << idx
        if (self.obstacles_bb | self.observed_trails_bb) & bit:
            return True
        if self.placed_pos_idx == idx:
            return True
        if self.opp_confirmed_pos is not None and self.opp_confirmed_pos == (row, col):
            return True
        return False

    def cell_status(self, row: int, col: int) -> str:
        """Return ``'OBSTACLE'``, ``'TRAIL'``, ``'BOMB'``, ``'EMPTY_CONFIRMED'``, ``'MEMORY'``, or ``'UNEXPLORED'``."""
        idx = coord_to_index(row, col)
        bit = 1 << idx
        if self.obstacles_bb & bit:
            return "OBSTACLE"
        if self.placed_pos_idx == idx:
            return "BOMB"
        if self.observed_trails_bb & bit:
            return "TRAIL"
        if self.confirmed_empty_bb & bit:
            return "EMPTY_CONFIRMED"
        if self.last_seen_turn[idx] >= 0:
            return "MEMORY"
        return "UNEXPLORED"

    def unexplored_mask(self) -> int:
        """Return bitboard of cells never yet observed in any 5x5 window."""
        return FULL_BOARD_MASK ^ (self.visited_vision_bb & FULL_BOARD_MASK)

    def unexplored_coords(self) -> list[Coord]:
        """Return list of coordinates never yet observed."""
        return bitboard_to_coords(self.unexplored_mask())
