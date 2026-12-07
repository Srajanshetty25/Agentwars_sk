"""Exact local 9x9 Isolation Arena simulator with simultaneous resolution & 5x5 Fog of War.

Turn Sequence (per official PDF Rulebook p. 6):
    1. Start : Spawn bomb at (4, 4) if due and centre unoccupied (clearing centre trail);
               expire spawn if centre remained occupied through Turn 12;
               check whether both agents have >= 1 normal legal move (0 moves -> lose/draw).
    2. Choose: Both agents simultaneously pick MOVE(dir) or BOMB(cd in 2..5).
    3. Move  : Resolve simultaneous moves, same-square collisions (neither moves,
               chosen square becomes trail and destroys pickup if present), trails on
               vacated cells, and bomb pickup at (4, 4).
    4. Place : An agent choosing BOMB stays in place (no new trail) and places the bomb.
    5. Blast : If an active bomb has ``t == placed_turn + countdown``, it detonates over
               its 3x3 blast mask, clearing trails and eliminating any agent inside.

Unverified rule parameter:
    ``destroy_obstacles`` defaults to ``False`` per the official PDF rulebook (p. 5:
    "It removes trails, but not fixed obstacles."), while ``play.py`` and
    ``client/types.py`` docstrings mention destroying obstacles. Exposed explicitly
    in ``SimConfig.destroy_obstacles`` until verified on a live practice server.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from engine.bitboard import (
    BLAST_MASKS,
    BOARD_SIZE,
    CENTRE,
    CENTRE_BIT,
    CENTRE_INDEX,
    FULL_BOARD_MASK,
    NUM_CELLS,
    VISION_MASKS,
    Coord,
    Direction,
    bitboard_to_coords,
    coord_to_index,
    index_to_coord,
)
from engine.bomb_logic import BOMB_COUNTDOWNS, apply_explosion, validate_bomb_placement
from engine.movegen import blocked_mask, has_legal_move, is_legal_move_idx

Seat = Literal["A", "B"]

DEFAULT_START_A: Coord = (4, 3)
DEFAULT_START_B: Coord = (4, 5)
DEFAULT_START_A_IDX: int = coord_to_index(*DEFAULT_START_A)
DEFAULT_START_B_IDX: int = coord_to_index(*DEFAULT_START_B)


@dataclass(frozen=True, slots=True)
class SimAction:
    """Action chosen by an agent in Step 2 (Choose)."""

    kind: Literal["MOVE", "BOMB"]
    dir: Direction | None = None
    cd: int | None = None


def move_action(direction: Direction) -> SimAction:
    """Create a movement action in one of the 8 compass directions."""
    return SimAction(kind="MOVE", dir=direction)


def bomb_action(countdown: int) -> SimAction:
    """Create a bomb placement action with countdown 2..5."""
    return SimAction(kind="BOMB", cd=countdown)


@dataclass(frozen=True, slots=True)
class SimPlacedBomb:
    """Internal authoritative placed bomb state."""

    pos_idx: int
    placed_turn: int
    countdown: int
    owner: Seat


@dataclass(frozen=True, slots=True)
class SimPlacedBombView:
    """Fog-of-war safe placed bomb view delivered to an agent.

    Only the bomb's owner sees ``cd``; the non-owner receives ``cd=None``.
    """

    pos: Coord
    pt: int
    cd: int | None = None


@dataclass(frozen=True, slots=True)
class StartObservation:
    """Initial match payload visible to an agent at match start."""

    you: Seat
    size: int
    pos: Coord
    opp_start: Coord
    obstacles: tuple[Coord, ...]
    turn_timeout_ms: int = 3000
    max_strikes: int = 3


@dataclass(frozen=True, slots=True)
class AgentObservation:
    """Strict 5x5 Fog-of-War observation delivered to one agent on turn ``t``."""

    t: int
    you: Seat
    pos: Coord
    opp: Coord | None
    trails: tuple[Coord, ...]
    pickup: bool
    has_bomb: bool
    placed: SimPlacedBombView | None
    strikes: int


@dataclass(frozen=True, slots=True)
class SimConfig:
    """Configuration for a simulated Isolation Arena match."""

    seed: int = 0
    num_obstacles: int | None = None  # None -> random even count in {2, 4, 6}
    bomb_spawn_turn: int | None = None  # None -> random in 3..12; -1 -> no bomb
    destroy_obstacles: bool = False  # Unverified vs SDK docstrings; False per PDF p. 5
    turn_timeout_ms: int = 3000
    max_strikes: int = 3
    max_turns: int = 200


@dataclass(slots=True)
class SimState:
    """Complete authoritative game state for local simulation."""

    turn: int
    pos_a: int
    pos_b: int
    obstacles_bb: int
    trails_bb: int
    bomb_spawn_turn: int
    pickup_active: bool
    pickup_resolved: bool
    has_bomb_a: bool
    has_bomb_b: bool
    placed: SimPlacedBomb | None
    strikes_a: int
    strikes_b: int
    done: bool
    winner: Seat | None
    reason: str
    destroy_obstacles: bool
    max_strikes: int
    max_turns: int

    def copy(self) -> SimState:
        """Return a fast shallow copy (all fields are immutable ints/bools/frozen dataclasses)."""
        return SimState(
            turn=self.turn,
            pos_a=self.pos_a,
            pos_b=self.pos_b,
            obstacles_bb=self.obstacles_bb,
            trails_bb=self.trails_bb,
            bomb_spawn_turn=self.bomb_spawn_turn,
            pickup_active=self.pickup_active,
            pickup_resolved=self.pickup_resolved,
            has_bomb_a=self.has_bomb_a,
            has_bomb_b=self.has_bomb_b,
            placed=self.placed,
            strikes_a=self.strikes_a,
            strikes_b=self.strikes_b,
            done=self.done,
            winner=self.winner,
            reason=self.reason,
            destroy_obstacles=self.destroy_obstacles,
            max_strikes=self.max_strikes,
            max_turns=self.max_turns,
        )


@dataclass(frozen=True, slots=True)
class SimResult:
    """Outcome summary of a simulated match or terminal step."""

    winner: Seat | None
    reason: str
    turns: int
    final_state: SimState

    @property
    def is_draw(self) -> bool:
        return self.winner is None


def generate_symmetric_obstacles(
    rng: random.Random,
    num_obstacles: int | None = None,
    forbidden_bb: int = 0,
) -> int:
    """Generate 2, 4, or 6 centrally symmetric fixed obstacles avoiding ``forbidden_bb``."""
    if num_obstacles is None:
        count = rng.choice((2, 4, 6))
    else:
        if num_obstacles < 0 or num_obstacles > 6 or num_obstacles % 2 != 0:
            raise ValueError(f"num_obstacles must be an even integer in 0..6, got {num_obstacles}")
        count = num_obstacles

    forbidden = forbidden_bb | CENTRE_BIT | (1 << DEFAULT_START_A_IDX) | (1 << DEFAULT_START_B_IDX)
    candidates: list[tuple[int, int]] = []
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            idx = r * BOARD_SIZE + c
            sym_r, sym_c = BOARD_SIZE - 1 - r, BOARD_SIZE - 1 - c
            sym_idx = sym_r * BOARD_SIZE + sym_c
            if idx >= sym_idx:
                continue
            pair_mask = (1 << idx) | (1 << sym_idx)
            if pair_mask & forbidden:
                continue
            candidates.append((idx, sym_idx))

    rng.shuffle(candidates)
    obs_bb = 0
    pairs_needed = count // 2
    for idx, sym_idx in candidates[:pairs_needed]:
        obs_bb |= (1 << idx) | (1 << sym_idx)
    return obs_bb


class GameSimulator:
    """Authoritative Isolation Arena simulator supporting Fog of War and joint actions."""

    @staticmethod
    def create_match(
        config: SimConfig | None = None,
        *,
        obstacles_bb: int | None = None,
        pos_a: Coord | None = None,
        pos_b: Coord | None = None,
        trails_bb: int = 0,
        begin_first_turn: bool = True,
    ) -> SimState:
        """Create a new match state and optionally advance into Turn 1 Start check."""
        cfg = config if config is not None else SimConfig()
        rng = random.Random(cfg.seed)

        a_idx = coord_to_index(*pos_a) if pos_a is not None else DEFAULT_START_A_IDX
        b_idx = coord_to_index(*pos_b) if pos_b is not None else DEFAULT_START_B_IDX
        if a_idx == b_idx:
            raise ValueError("Agents cannot start on the same square")

        if obstacles_bb is None:
            obs_bb = generate_symmetric_obstacles(
                rng,
                num_obstacles=cfg.num_obstacles,
                forbidden_bb=(1 << a_idx) | (1 << b_idx) | trails_bb,
            )
        else:
            obs_bb = obstacles_bb & FULL_BOARD_MASK

        if cfg.bomb_spawn_turn is None:
            spawn_turn = rng.randint(3, 12)
        else:
            spawn_turn = cfg.bomb_spawn_turn

        state = SimState(
            turn=0,
            pos_a=a_idx,
            pos_b=b_idx,
            obstacles_bb=obs_bb,
            trails_bb=trails_bb & FULL_BOARD_MASK,
            bomb_spawn_turn=spawn_turn,
            pickup_active=False,
            pickup_resolved=(spawn_turn < 0),
            has_bomb_a=False,
            has_bomb_b=False,
            placed=None,
            strikes_a=0,
            strikes_b=0,
            done=False,
            winner=None,
            reason="",
            destroy_obstacles=cfg.destroy_obstacles,
            max_strikes=cfg.max_strikes,
            max_turns=cfg.max_turns,
        )
        if begin_first_turn:
            GameSimulator.begin_turn(state)
        return state

    @staticmethod
    def start_observation(state: SimState, seat: Seat, *, turn_timeout_ms: int = 3000) -> StartObservation:
        """Build the initial StartInfo-equivalent payload for ``seat``."""
        pos = index_to_coord(state.pos_a if seat == "A" else state.pos_b)
        opp_start = index_to_coord(state.pos_b if seat == "A" else state.pos_a)
        return StartObservation(
            you=seat,
            size=BOARD_SIZE,
            pos=pos,
            opp_start=opp_start,
            obstacles=tuple(bitboard_to_coords(state.obstacles_bb)),
            turn_timeout_ms=turn_timeout_ms,
            max_strikes=state.max_strikes,
        )

    @staticmethod
    def observe(state: SimState, seat: Seat) -> AgentObservation:
        """Generate a strict 5x5 Fog-of-War observation for ``seat``."""
        my_idx = state.pos_a if seat == "A" else state.pos_b
        opp_idx = state.pos_b if seat == "A" else state.pos_a
        has_bomb = state.has_bomb_a if seat == "A" else state.has_bomb_b
        strikes = state.strikes_a if seat == "A" else state.strikes_b

        fov_mask = VISION_MASKS[my_idx]
        opp_coord = index_to_coord(opp_idx) if ((1 << opp_idx) & fov_mask) else None
        vis_trails = tuple(bitboard_to_coords(state.trails_bb & fov_mask))

        placed_view: SimPlacedBombView | None = None
        if state.placed is not None:
            placed_view = SimPlacedBombView(
                pos=index_to_coord(state.placed.pos_idx),
                pt=state.placed.placed_turn,
                cd=state.placed.countdown if state.placed.owner == seat else None,
            )

        return AgentObservation(
            t=state.turn,
            you=seat,
            pos=index_to_coord(my_idx),
            opp=opp_coord,
            trails=vis_trails,
            pickup=state.pickup_active,
            has_bomb=has_bomb,
            placed=placed_view,
            strikes=strikes,
        )

    @staticmethod
    def begin_turn(state: SimState) -> bool:
        """Execute Step 1 (Start) for the next turn. Returns True if match remains active."""
        if state.done:
            return False

        state.turn += 1
        t = state.turn

        if t > state.max_turns:
            state.done = True
            state.winner = None
            state.reason = "max_turns_draw"
            return False

        # Step 1a: Bomb spawn / delayed spawn / window expiration (Turns 3..12)
        if not state.pickup_resolved and not state.pickup_active and state.bomb_spawn_turn > 0:
            if t > 12:
                # Centre remained occupied through Turn 12 after selected turn -> no bomb appears
                state.pickup_resolved = True
            elif t >= state.bomb_spawn_turn:
                if state.pos_a != CENTRE_INDEX and state.pos_b != CENTRE_INDEX:
                    # Rulebook p. 4: If centre has a trail, trail is removed and bomb appears
                    state.trails_bb &= ~CENTRE_BIT
                    state.pickup_active = True
                    state.pickup_resolved = True

        # Step 1b: Check whether each agent can make at least one normal move
        bomb_idx = state.placed.pos_idx if state.placed is not None else -1
        blk_a = blocked_mask(state.obstacles_bb, state.trails_bb, opp_idx=state.pos_b, bomb_idx=bomb_idx)
        blk_b = blocked_mask(state.obstacles_bb, state.trails_bb, opp_idx=state.pos_a, bomb_idx=bomb_idx)

        can_a = has_legal_move(state.pos_a, blk_a)
        can_b = has_legal_move(state.pos_b, blk_b)

        if not can_a and not can_b:
            state.done = True
            state.winner = None
            state.reason = "both_no_moves"
            return False
        if not can_a:
            state.done = True
            state.winner = "B"
            state.reason = "A_no_moves"
            return False
        if not can_b:
            state.done = True
            state.winner = "A"
            state.reason = "B_no_moves"
            return False
        return True

    @staticmethod
    def resolve_actions(state: SimState, act_a: Any, act_b: Any) -> SimState:
        """Execute Steps 2..5 (Choose -> Move -> Place -> Blast) jointly for ``state.turn``."""
        if state.done:
            return state

        t = state.turn
        bomb_idx = state.placed.pos_idx if state.placed is not None else -1
        blk_a = blocked_mask(state.obstacles_bb, state.trails_bb, opp_idx=state.pos_b, bomb_idx=bomb_idx)
        blk_b = blocked_mask(state.obstacles_bb, state.trails_bb, opp_idx=state.pos_a, bomb_idx=bomb_idx)

        # Validate both chosen actions independently (simultaneous Step 2)
        dst_a: int | None = None
        place_a_cd: int | None = None
        valid_a = True
        if getattr(act_a, "kind", None) == "MOVE" and getattr(act_a, "dir", None) is not None:
            target = is_legal_move_idx(state.pos_a, act_a.dir, blk_a)
            if target >= 0:
                dst_a = target
            else:
                valid_a = False
        elif getattr(act_a, "kind", None) == "BOMB" and getattr(act_a, "cd", None) is not None:
            cd_a = int(act_a.cd)
            val = validate_bomb_placement(
                has_bomb=state.has_bomb_a,
                pos_idx=state.pos_a,
                countdown=cd_a,
                obstacles_bb=state.obstacles_bb,
                trails_bb=state.trails_bb,
                opp_idx=state.pos_b,
                existing_bomb_idx=bomb_idx,
            )
            if val.is_valid:
                place_a_cd = cd_a
            else:
                valid_a = False
        else:
            valid_a = False

        dst_b: int | None = None
        place_b_cd: int | None = None
        valid_b = True
        if getattr(act_b, "kind", None) == "MOVE" and getattr(act_b, "dir", None) is not None:
            target = is_legal_move_idx(state.pos_b, act_b.dir, blk_b)
            if target >= 0:
                dst_b = target
            else:
                valid_b = False
        elif getattr(act_b, "kind", None) == "BOMB" and getattr(act_b, "cd", None) is not None:
            cd_b = int(act_b.cd)
            val = validate_bomb_placement(
                has_bomb=state.has_bomb_b,
                pos_idx=state.pos_b,
                countdown=cd_b,
                obstacles_bb=state.obstacles_bb,
                trails_bb=state.trails_bb,
                opp_idx=state.pos_a,
                existing_bomb_idx=bomb_idx,
            )
            if val.is_valid:
                place_b_cd = cd_b
            else:
                valid_b = False
        else:
            valid_b = False

        # Strike accounting for invalid actions
        if not valid_a:
            state.strikes_a += 1
        if not valid_b:
            state.strikes_b += 1

        forfeit_a = state.strikes_a >= state.max_strikes
        forfeit_b = state.strikes_b >= state.max_strikes
        if forfeit_a and forfeit_b:
            state.done = True
            state.winner = None
            state.reason = "both_max_strikes"
            return state
        if forfeit_a:
            state.done = True
            state.winner = "B"
            state.reason = "A_max_strikes"
            return state
        if forfeit_b:
            state.done = True
            state.winner = "A"
            state.reason = "B_max_strikes"
            return state

        # Step 3: Move & Simultaneous Collision Resolution
        if dst_a is not None and dst_b is not None and dst_a == dst_b:
            # Rulebook p. 2 & p. 4: Neither agent moves; chosen square becomes trail; pickup destroyed
            state.trails_bb |= 1 << dst_a
            if state.pickup_active and dst_a == CENTRE_INDEX:
                state.pickup_active = False
        else:
            if dst_a is not None:
                state.trails_bb |= 1 << state.pos_a
                state.pos_a = dst_a
                if state.pickup_active and dst_a == CENTRE_INDEX:
                    state.has_bomb_a = True
                    state.pickup_active = False

            if dst_b is not None:
                state.trails_bb |= 1 << state.pos_b
                state.pos_b = dst_b
                if state.pickup_active and dst_b == CENTRE_INDEX:
                    state.has_bomb_b = True
                    state.pickup_active = False

        # Step 4: Place
        if place_a_cd is not None:
            state.has_bomb_a = False
            state.placed = SimPlacedBomb(
                pos_idx=state.pos_a,
                placed_turn=t,
                countdown=place_a_cd,
                owner="A",
            )
        elif place_b_cd is not None:
            state.has_bomb_b = False
            state.placed = SimPlacedBomb(
                pos_idx=state.pos_b,
                placed_turn=t,
                countdown=place_b_cd,
                owner="B",
            )

        # Step 5: Blast
        if state.placed is not None and t == state.placed.placed_turn + state.placed.countdown:
            new_trails, new_obs, elim_a, elim_b = apply_explosion(
                bomb_idx=state.placed.pos_idx,
                trails_bb=state.trails_bb,
                obstacles_bb=state.obstacles_bb,
                my_idx=state.pos_a,
                opp_idx=state.pos_b,
                destroy_obstacles=state.destroy_obstacles,
            )
            state.trails_bb = new_trails
            state.obstacles_bb = new_obs
            state.placed = None

            if elim_a and elim_b:
                state.done = True
                state.winner = None
                state.reason = "both_eliminated_by_blast"
                return state
            if elim_a:
                state.done = True
                state.winner = "B"
                state.reason = "A_eliminated_by_blast"
                return state
            if elim_b:
                state.done = True
                state.winner = "A"
                state.reason = "B_eliminated_by_blast"
                return state

        return state

    @staticmethod
    def step_turn(state: SimState, act_a: Any, act_b: Any) -> SimState:
        """Resolve Steps 2..5 of ``state.turn``, then advance to ``state.turn + 1`` Step 1."""
        GameSimulator.resolve_actions(state, act_a, act_b)
        if not state.done:
            GameSimulator.begin_turn(state)
        return state

    @staticmethod
    def run_match(
        policy_a: Callable[[AgentObservation], Any],
        policy_b: Callable[[AgentObservation], Any],
        config: SimConfig | None = None,
        *,
        on_start_a: Callable[[StartObservation], None] | None = None,
        on_start_b: Callable[[StartObservation], None] | None = None,
    ) -> SimResult:
        """Play a full Fog-of-War match between two agent policies."""
        state = GameSimulator.create_match(config)
        if on_start_a is not None:
            on_start_a(GameSimulator.start_observation(state, "A"))
        if on_start_b is not None:
            on_start_b(GameSimulator.start_observation(state, "B"))

        while not state.done:
            obs_a = GameSimulator.observe(state, "A")
            obs_b = GameSimulator.observe(state, "B")
            act_a = policy_a(obs_a)
            act_b = policy_b(obs_b)
            GameSimulator.step_turn(state, act_a, act_b)

        return SimResult(
            winner=state.winner,
            reason=state.reason,
            turns=state.turn,
            final_state=state,
        )
