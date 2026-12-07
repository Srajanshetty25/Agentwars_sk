"""Bounded & exact endgame solver for disconnected chambers and tight tactical duels.

Handles two critical endgame regimes within strict node & time limits:
1. Disconnected Chambers (``solve_disconnected_endgame``):
   When our agent and the opponent are in disconnected components with no active
   or uncollected bomb able to reconnect them, the game reduces to maximizing
   single-agent survival length (Longest Simple Path). Uses Warnsdorff degree
   ordering + bitboard flood-fill upper-bound pruning.
2. Small Tactical Endgames (``solve_tactical_endgame``):
   Bounded joint-action minimax (up to depth 6) on tight remaining spaces or
   forced-move / bomb-trap situations to catch guaranteed wins and avoid forced losses.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from engine.bitboard import BLAST_MASKS, FULL_BOARD_MASK, NEIGHBOR_MASKS
from engine.bomb_logic import find_escape_routes, flood_fill_bb
from engine.evaluation import LOSS_SCORE, WIN_SCORE, fast_eval_bb
from engine.movegen import blocked_mask, count_legal_moves, legal_move_pairs, legal_neighbor_indices
from engine.negamax import SearchState, generate_candidate_actions, step_simultaneous_bb
from simulator.sim import SimAction, move_action


@dataclass(frozen=True, slots=True)
class EndgameResult:
    """Result from endgame solver."""

    action: SimAction
    status: str  # "FORCED_WIN" | "FORCED_LOSS" | "DRAW" | "SURVIVAL_MAX" | "BOUNDED"
    expected_length: int
    score: float
    nodes_searched: int
    elapsed_ms: float
    exhausted: bool


def longest_path_from_idx(
    *,
    start_idx: int,
    blocked_bb: int,
    max_nodes: int = 25_000,
    deadline: float | None = None,
) -> tuple[int, int, bool]:
    """Find longest simple path length and best next cell index from ``start_idx``.

    Returns ``(best_length, best_next_idx, exhausted)``.
    """
    first_moves = legal_neighbor_indices(start_idx, blocked_bb)
    if not first_moves:
        return (0, -1, True)
    if len(first_moves) == 1:
        # Still compute length if needed, or quick path length
        pass

    start_bit = 1 << start_idx
    base_blk = blocked_bb | start_bit

    best_len = 0
    best_first = first_moves[0]
    nodes = 0
    timed_out = False

    # Warnsdorff ordering: explore tighter-degree neighbors first to fill dead corners cleanly
    def _order_neighbors(cur: int, blk: int) -> list[int]:
        nbrs = legal_neighbor_indices(cur, blk)
        if len(nbrs) > 1:
            cur_b = 1 << cur
            nbrs.sort(key=lambda n: count_legal_moves(n, blk | cur_b))
        return nbrs

    def _dfs(cur: int, blk: int, depth: int, first_step: int) -> None:
        nonlocal best_len, best_first, nodes, timed_out
        if timed_out:
            return
        nodes += 1
        if nodes >= max_nodes or ((nodes & 255) == 0 and deadline is not None and time.perf_counter() >= deadline):
            timed_out = True
            return

        if depth > best_len:
            best_len = depth
            best_first = first_step

        # Upper bound: cannot visit more than currently reachable component cells
        reach_cnt = flood_fill_bb(cur, blk).bit_count()
        if depth + reach_cnt <= best_len:
            return

        cur_bit = 1 << cur
        nxt_blk = blk | cur_bit
        for nxt in _order_neighbors(cur, blk):
            _dfs(nxt, nxt_blk, depth + 1, first_step)
            if timed_out:
                return

    for f_idx in _order_neighbors(start_idx, base_blk):
        _dfs(f_idx, base_blk | (1 << f_idx), 1, f_idx)
        if timed_out:
            break

    return (best_len, best_first, not timed_out)


class EndgameSolver:
    """Exact/bounded solver for isolated survival chambers and small tactical endgames."""

    @staticmethod
    def solve_disconnected_endgame(
        state: SearchState,
        *,
        budget_ms: float = 300.0,
        max_nodes: int = 30_000,
    ) -> EndgameResult:
        """Maximize survival path length in a disconnected component."""
        t0 = time.perf_counter()
        deadline = t0 + max(0.005, budget_ms / 1000.0)

        blk = blocked_mask(state.obstacles_bb, state.trails_bb, opp_idx=state.opp_idx, bomb_idx=state.placed_idx)
        pairs = legal_move_pairs(state.my_idx, blk)
        if not pairs:
            return EndgameResult(
                action=move_action("N"),
                status="FORCED_LOSS",
                expected_length=0,
                score=LOSS_SCORE,
                nodes_searched=0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                exhausted=True,
            )

        # If holding a bomb and clearing nearby walls could reconnect or gain space, check safe bomb!
        best_bomb_act: SimAction | None = None
        best_bomb_space = -1
        my_reach_before = flood_fill_bb(state.my_idx, blk).bit_count()
        if state.has_bomb_my and state.placed_idx < 0:
            for cd in (2, 3):
                esc = find_escape_routes(
                    start_idx=state.my_idx,
                    bomb_idx=state.my_idx,
                    countdown=cd,
                    obstacles_bb=state.obstacles_bb,
                    trails_bb=state.trails_bb,
                    opp_idx=state.opp_idx,
                    destroy_obstacles=state.destroy_obstacles,
                )
                if esc.can_escape:
                    blast_bb = BLAST_MASKS[state.my_idx]
                    post_trails = state.trails_bb & ~blast_bb & FULL_BOARD_MASK
                    # Check max reachable from safe endpoints after detonation
                    tmp = esc.safe_dest_mask
                    while tmp:
                        lsb = tmp & -tmp
                        ep = lsb.bit_length() - 1
                        sp = flood_fill_bb(ep, blocked_mask(state.obstacles_bb, post_trails)).bit_count()
                        if sp > best_bomb_space:
                            best_bomb_space = sp
                            best_bomb_act = SimAction(kind="BOMB", cd=cd)
                        tmp ^= lsb

        if best_bomb_act is not None and best_bomb_space > my_reach_before + 3:
            return EndgameResult(
                action=best_bomb_act,
                status="SURVIVAL_MAX",
                expected_length=best_bomb_space,
                score=float(best_bomb_space * 10),
                nodes_searched=1,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                exhausted=True,
            )

        best_len, best_next_idx, exhausted = longest_path_from_idx(
            start_idx=state.my_idx,
            blocked_bb=blk,
            max_nodes=max_nodes,
            deadline=deadline,
        )
        chosen_dir = pairs[0][0]
        for d, tidx in pairs:
            if tidx == best_next_idx:
                chosen_dir = d
                break

        # Compare against opponent chamber upper bound for status classification
        opp_blk = blocked_mask(state.obstacles_bb, state.trails_bb, opp_idx=state.my_idx, bomb_idx=state.placed_idx)
        opp_reach = flood_fill_bb(state.opp_idx, opp_blk).bit_count()
        if best_len > opp_reach:
            status = "FORCED_WIN"
            score = WIN_SCORE - state.turn
        elif exhausted and best_len == 0:
            status = "FORCED_LOSS"
            score = LOSS_SCORE + state.turn
        else:
            status = "SURVIVAL_MAX"
            score = float((best_len - opp_reach) * 15)

        return EndgameResult(
            action=move_action(chosen_dir),
            status=status,
            expected_length=best_len,
            score=score,
            nodes_searched=min(max_nodes, max(1, best_len)),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            exhausted=exhausted,
        )

    @staticmethod
    def solve_tactical_endgame(
        state: SearchState,
        *,
        max_depth: int = 5,
        budget_ms: float = 350.0,
        max_nodes: int = 12_000,
    ) -> EndgameResult:
        """Bounded joint-action tactical solver for small/tight endgames."""
        t0 = time.perf_counter()
        deadline = t0 + max(0.005, budget_ms / 1000.0)

        my_actions = generate_candidate_actions(state, for_opponent=False, include_bombs=True)
        if not my_actions:
            return EndgameResult(
                move_action("N"), "FORCED_LOSS", 0, LOSS_SCORE, 0,
                (time.perf_counter() - t0) * 1000.0, True
            )

        nodes = 0
        timed_out = False

        def _joint_minimax(s: SearchState, depth: int, alpha: float, beta: float) -> float:
            nonlocal nodes, timed_out
            if timed_out:
                return 0.0
            nodes += 1
            if nodes >= max_nodes or ((nodes & 63) == 0 and time.perf_counter() >= deadline):
                timed_out = True
                return 0.0

            if depth <= 0:
                return fast_eval_bb(
                    my_idx=s.my_idx,
                    opp_idx=s.opp_idx,
                    obstacles_bb=s.obstacles_bb,
                    trails_bb=s.trails_bb,
                    has_bomb_my=s.has_bomb_my,
                    has_bomb_opp=s.has_bomb_opp,
                    pickup_active=s.pickup_active,
                    placed_bomb_idx=s.placed_idx,
                    placed_turn=s.placed_pt,
                    current_turn=s.turn,
                    known_countdown=s.placed_cd if s.placed_cd >= 0 else None,
                )

            m_acts = generate_candidate_actions(s, for_opponent=False, include_bombs=(depth >= 3))
            o_acts = generate_candidate_actions(s, for_opponent=True, include_bombs=(depth >= 3))
            if not m_acts and not o_acts:
                return 0.0
            if not m_acts:
                return LOSS_SCORE + s.turn
            if not o_acts:
                return WIN_SCORE - s.turn

            best_my = -math.inf
            for a_m in m_acts:
                worst_opp = math.inf
                for a_o in o_acts:
                    nxt, term = step_simultaneous_bb(s, a_m, a_o)
                    if term == 1:
                        v = WIN_SCORE - s.turn
                    elif term == -1:
                        v = LOSS_SCORE + s.turn
                    elif term == 0:
                        v = 0.0
                    else:
                        v = _joint_minimax(nxt, depth - 1, alpha, beta)
                    if timed_out:
                        return best_my if best_my > -math.inf else 0.0
                    if v < worst_opp:
                        worst_opp = v
                    if worst_opp <= alpha:
                        break
                if worst_opp > best_my:
                    best_my = worst_opp
                if best_my > alpha:
                    alpha = best_my
                if alpha >= beta:
                    break
            return best_my

        best_act = my_actions[0]
        best_val = -math.inf
        completed_depth = 0
        opp_acts = generate_candidate_actions(state, for_opponent=True, include_bombs=True)

        if not opp_acts:
            return EndgameResult(
                best_act, "FORCED_WIN", 1, WIN_SCORE - state.turn, 1,
                (time.perf_counter() - t0) * 1000.0, True
            )

        for d in range(1, max_depth + 1):
            if time.perf_counter() >= deadline:
                break
            cur_best_act = best_act
            cur_best_val = -math.inf
            for a_m in my_actions:
                worst_v = math.inf
                for a_o in opp_acts:
                    nxt, term = step_simultaneous_bb(state, a_m, a_o)
                    if term == 1:
                        v = WIN_SCORE - state.turn
                    elif term == -1:
                        v = LOSS_SCORE + state.turn
                    elif term == 0:
                        v = 0.0
                    elif d == 1:
                        v = fast_eval_bb(
                            my_idx=nxt.my_idx, opp_idx=nxt.opp_idx,
                            obstacles_bb=nxt.obstacles_bb, trails_bb=nxt.trails_bb,
                            has_bomb_my=nxt.has_bomb_my, has_bomb_opp=nxt.has_bomb_opp,
                            pickup_active=nxt.pickup_active, placed_bomb_idx=nxt.placed_idx,
                            placed_turn=nxt.placed_pt, current_turn=nxt.turn,
                            known_countdown=nxt.placed_cd if nxt.placed_cd >= 0 else None,
                        )
                    else:
                        v = _joint_minimax(nxt, d - 1, -math.inf, math.inf)
                    if timed_out:
                        break
                    if v < worst_v:
                        worst_v = v
                if timed_out:
                    break
                if worst_v > cur_best_val:
                    cur_best_val = worst_v
                    cur_best_act = a_m
            if timed_out:
                break
            best_act = cur_best_act
            best_val = cur_best_val
            completed_depth = d
            if best_val >= WIN_SCORE - 500 or best_val <= LOSS_SCORE + 500:
                break

        if best_val >= WIN_SCORE - 500:
            status = "FORCED_WIN"
        elif best_val <= LOSS_SCORE + 500:
            status = "FORCED_LOSS"
        elif completed_depth == max_depth:
            status = "EXACT" if not timed_out else "BOUNDED"
        else:
            status = "BOUNDED"

        return EndgameResult(
            action=best_act,
            status=status,
            expected_length=completed_depth,
            score=best_val if best_val > -math.inf else 0.0,
            nodes_searched=nodes,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            exhausted=(not timed_out),
        )
