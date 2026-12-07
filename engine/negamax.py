"""Time-limited Iterative-Deepening Alpha-Beta Negamax with Joint-Action Root.

Simultaneous-Action Design & Limitations:
- AgentWars resolves both players' choices simultaneously each turn. Pure
  alternating-turn Negamax mispredicts same-square collisions, bomb-pickup
  races, and close-range corridor blocking because it lets the second mover
  react to the first mover's destination.
- To prevent that distortion, ``NegamaxSearch`` evaluates an **exact joint-action
  payoff matrix** ``(a_my, a_opp)`` at the root using simultaneous turn
  resolution (``step_simultaneous_bb``), scoring each candidate move via a
  conservative Maximin + plausible-opponent expectation blend.
- Below the root (sub-tree depths >= 1), the search uses alternating-turn
  alpha-beta Negamax with a transposition table and move ordering for pruning
  efficiency. Limitations: (1) sub-tree alternating plies become slightly
  conservative/inexact in tight multi-turn collision duels beyond ply 1, and
  (2) the search operates on a determinized world (uncertain Fog-of-War cells
  and unknown bomb countdowns must be handled by the caller/hybrid controller).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from engine.bitboard import (
    BLAST_MASKS,
    BOARD_SIZE,
    CENTRE_BIT,
    CENTRE_INDEX,
    FULL_BOARD_MASK,
    NEIGHBOR_MASKS,
    NUM_CELLS,
)
from engine.bomb_logic import BOMB_COUNTDOWNS, apply_explosion, find_escape_routes
from engine.evaluation import LOSS_SCORE, WIN_SCORE, EvalWeights, DEFAULT_WEIGHTS, fast_eval_bb
from engine.movegen import blocked_mask, count_legal_moves, has_legal_move, legal_move_pairs
from simulator.sim import SimAction, bomb_action, move_action

_EXACT = 0
_LOWER = 1
_UPPER = 2


@dataclass(frozen=True, slots=True)
class SearchState:
    """Compact integer-backed world state for fast search tree simulation."""

    turn: int
    my_idx: int
    opp_idx: int
    obstacles_bb: int
    trails_bb: int
    has_bomb_my: bool
    has_bomb_opp: bool
    pickup_active: bool
    pickup_resolved: bool
    bomb_spawn_turn: int
    placed_idx: int  # -1 if none
    placed_pt: int  # -1 if none
    placed_cd: int  # -1 if none
    destroy_obstacles: bool = False


@dataclass(frozen=True, slots=True)
class NegamaxResult:
    """Result returned by ``NegamaxSearch.search``."""

    action: SimAction
    score: float
    depth_reached: int
    nodes_searched: int
    elapsed_ms: float
    action_scores: dict[SimAction, float]


def _step_dst(idx: int, action: SimAction) -> int:
    if action.kind != "MOVE" or action.dir is None:
        return -1
    from engine.movegen import is_legal_move_idx

    return is_legal_move_idx(idx, action.dir, 0)


def step_simultaneous_bb(
    state: SearchState,
    act_my: SimAction,
    act_opp: SimAction,
) -> tuple[SearchState, int | None]:
    """Resolve one full simultaneous AgentWars turn on a ``SearchState``.

    Returns ``(next_state, outcome)`` where ``outcome`` is ``+1`` (win),
    ``-1`` (loss), ``0`` (draw), or ``None`` (game continues into ``turn + 1``).
    """
    t = state.turn
    my_idx = state.my_idx
    opp_idx = state.opp_idx
    obs_bb = state.obstacles_bb
    trails_bb = state.trails_bb
    has_my = state.has_bomb_my
    has_opp = state.has_bomb_opp
    pickup = state.pickup_active
    pickup_res = state.pickup_resolved
    p_idx = state.placed_idx
    p_pt = state.placed_pt
    p_cd = state.placed_cd

    dst_my = _step_dst(my_idx, act_my)
    dst_opp = _step_dst(opp_idx, act_opp)

    # Step 3: Move & simultaneous same-square collision
    if dst_my >= 0 and dst_my == dst_opp:
        trails_bb |= 1 << dst_my
        if pickup and dst_my == CENTRE_INDEX:
            pickup = False
    else:
        if dst_my >= 0:
            trails_bb |= 1 << my_idx
            my_idx = dst_my
            if pickup and dst_my == CENTRE_INDEX:
                has_my = True
                pickup = False
        if dst_opp >= 0:
            trails_bb |= 1 << opp_idx
            opp_idx = dst_opp
            if pickup and dst_opp == CENTRE_INDEX:
                has_opp = True
                pickup = False

    # Step 4: Place bomb
    if act_my.kind == "BOMB" and has_my and p_idx < 0 and act_my.cd is not None:
        has_my = False
        p_idx = my_idx
        p_pt = t
        p_cd = int(act_my.cd)
    elif act_opp.kind == "BOMB" and has_opp and p_idx < 0 and act_opp.cd is not None:
        has_opp = False
        p_idx = opp_idx
        p_pt = t
        p_cd = int(act_opp.cd)

    # Step 5: Blast
    if p_idx >= 0 and p_cd >= 0 and t == p_pt + p_cd:
        trails_bb, obs_bb, elim_my, elim_opp = apply_explosion(
            p_idx,
            trails_bb,
            obs_bb,
            my_idx,
            opp_idx,
            destroy_obstacles=state.destroy_obstacles,
        )
        p_idx = -1
        p_pt = -1
        p_cd = -1
        if elim_my and elim_opp:
            return (
                SearchState(
                    t + 1, my_idx, opp_idx, obs_bb, trails_bb, has_my, has_opp,
                    pickup, pickup_res, state.bomb_spawn_turn, p_idx, p_pt, p_cd, state.destroy_obstacles
                ),
                0,
            )
        if elim_my:
            return (
                SearchState(
                    t + 1, my_idx, opp_idx, obs_bb, trails_bb, has_my, has_opp,
                    pickup, pickup_res, state.bomb_spawn_turn, p_idx, p_pt, p_cd, state.destroy_obstacles
                ),
                -1,
            )
        if elim_opp:
            return (
                SearchState(
                    t + 1, my_idx, opp_idx, obs_bb, trails_bb, has_my, has_opp,
                    pickup, pickup_res, state.bomb_spawn_turn, p_idx, p_pt, p_cd, state.destroy_obstacles
                ),
                1,
            )

    # Advance to Step 1 (Start) of turn t + 1
    nxt_t = t + 1
    if not pickup_res and not pickup and state.bomb_spawn_turn > 0:
        if nxt_t > 12:
            pickup_res = True
        elif nxt_t >= state.bomb_spawn_turn and my_idx != CENTRE_INDEX and opp_idx != CENTRE_INDEX:
            trails_bb &= ~CENTRE_BIT
            pickup = True
            pickup_res = True

    blk_my = blocked_mask(obs_bb, trails_bb, opp_idx=opp_idx, bomb_idx=p_idx)
    blk_opp = blocked_mask(obs_bb, trails_bb, opp_idx=my_idx, bomb_idx=p_idx)
    can_my = has_legal_move(my_idx, blk_my)
    can_opp = has_legal_move(opp_idx, blk_opp)

    nxt_state = SearchState(
        turn=nxt_t,
        my_idx=my_idx,
        opp_idx=opp_idx,
        obstacles_bb=obs_bb,
        trails_bb=trails_bb,
        has_bomb_my=has_my,
        has_bomb_opp=has_opp,
        pickup_active=pickup,
        pickup_resolved=pickup_res,
        bomb_spawn_turn=state.bomb_spawn_turn,
        placed_idx=p_idx,
        placed_pt=p_pt,
        placed_cd=p_cd,
        destroy_obstacles=state.destroy_obstacles,
    )
    if not can_my and not can_opp:
        return nxt_state, 0
    if not can_my:
        return nxt_state, -1
    if not can_opp:
        return nxt_state, 1
    return nxt_state, None


def generate_candidate_actions(
    state: SearchState,
    *,
    for_opponent: bool = False,
    include_bombs: bool = True,
) -> list[SimAction]:
    """Generate legal move actions plus safe candidate bomb actions."""
    idx = state.opp_idx if for_opponent else state.my_idx
    other_idx = state.my_idx if for_opponent else state.opp_idx
    has_bomb = state.has_bomb_opp if for_opponent else state.has_bomb_my

    blk = blocked_mask(state.obstacles_bb, state.trails_bb, opp_idx=other_idx, bomb_idx=state.placed_idx)
    pairs = legal_move_pairs(idx, blk)

    # Order moves by onward mobility + avoiding imminent blast zone
    danger_bb = 0
    if state.placed_idx >= 0 and state.placed_cd >= 0 and state.turn == state.placed_pt + state.placed_cd:
        danger_bb = BLAST_MASKS[state.placed_idx]
    elif state.placed_idx >= 0 and state.placed_cd < 0:
        danger_bb = BLAST_MASKS[state.placed_idx]

    idx_bit = 1 << idx

    def _move_key(pair: tuple[str, int]) -> tuple[int, int, int]:
        _, t_idx = pair
        in_danger = 1 if ((1 << t_idx) & danger_bb) else 0
        is_pickup = 1 if (state.pickup_active and t_idx == CENTRE_INDEX) else 0
        onward = count_legal_moves(t_idx, blk | idx_bit)
        return (in_danger, -is_pickup, -onward)

    pairs.sort(key=_move_key)
    actions: list[SimAction] = [move_action(d) for d, _ in pairs]

    if include_bombs and has_bomb and state.placed_idx < 0 and pairs:
        # Check cd=2 and cd=3 (plus 4 if 2/3 blocked) to keep branching tight
        for cd in (2, 3, 4):
            esc = find_escape_routes(
                start_idx=idx,
                bomb_idx=idx,
                countdown=cd,
                obstacles_bb=state.obstacles_bb,
                trails_bb=state.trails_bb,
                opp_idx=other_idx,
                destroy_obstacles=state.destroy_obstacles,
            )
            if esc.can_escape:
                actions.append(bomb_action(cd))
    return actions


class _SearchTimeout(Exception):
    pass


class NegamaxSearch:
    """Iterative-deepening alpha-beta Negamax with simultaneous joint-action root."""

    def __init__(self, weights: EvalWeights = DEFAULT_WEIGHTS, *, worst_case_far: float = 0.55) -> None:
        self.weights = weights
        self.worst_case_far = min(0.90, max(0.20, float(worst_case_far)))

    def search(
        self,
        state: SearchState,
        *,
        max_depth: int = 4,
        budget_ms: float = 500.0,
        opp_action_probs: dict[SimAction, float] | None = None,
        opening_bias: dict[SimAction, float] | None = None,
        opp_model_blend: float = 1.0,
    ) -> NegamaxResult:
        """Search from ``state`` within ``budget_ms`` using ``time.perf_counter()``."""
        t_start = time.perf_counter()
        deadline = t_start + max(0.005, budget_ms / 1000.0)

        my_actions = generate_candidate_actions(state, for_opponent=False, include_bombs=True)
        if not my_actions:
            return NegamaxResult(
                action=move_action("N"),
                score=LOSS_SCORE,
                depth_reached=0,
                nodes_searched=0,
                elapsed_ms=(time.perf_counter() - t_start) * 1000.0,
                action_scores={},
            )

        opp_actions = generate_candidate_actions(state, for_opponent=True, include_bombs=True)
        if not opp_actions:
            return NegamaxResult(
                action=my_actions[0],
                score=WIN_SCORE,
                depth_reached=0,
                nodes_searched=1,
                elapsed_ms=(time.perf_counter() - t_start) * 1000.0,
                action_scores={my_actions[0]: WIN_SCORE},
            )

        # Precompute simultaneous joint children (a_my, a_opp) -> (next_state, terminal_outcome)
        joint_children: list[list[tuple[SearchState, int | None]]] = []
        for a_my in my_actions:
            row: list[tuple[SearchState, int | None]] = []
            for a_opp in opp_actions:
                row.append(step_simultaneous_bb(state, a_my, a_opp))
            joint_children.append(row)

        tt: dict[tuple, tuple[int, float, int, int]] = {}
        nodes = 0
        best_action = my_actions[0]
        best_score = -math.inf
        best_action_scores: dict[SimAction, float] = {}
        depth_completed = 0

        # Distance-adaptive worst-case vs expectation blend:
        # Close duels emphasize worst-case Maximin to prevent collision/bomb traps.
        mr, mc = state.my_idx // BOARD_SIZE, state.my_idx % BOARD_SIZE
        opr, opc = state.opp_idx // BOARD_SIZE, state.opp_idx % BOARD_SIZE
        dist = max(abs(mr - opr), abs(mc - opc))
        base_far = self.worst_case_far
        worst_weight = min(0.92, base_far + 0.23) if dist <= 2 else (min(0.90, base_far + 0.10) if dist <= 4 else base_far)

        def _evaluate_leaf(s: SearchState, perspective: int) -> float:
            # perspective == +1 means "my" perspective; -1 means "opp" perspective
            val = fast_eval_bb(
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
                weights=self.weights,
            )
            return val if perspective == 1 else -val

        def _negamax(
            s: SearchState,
            depth: int,
            alpha: float,
            beta: float,
            perspective: int,
        ) -> float:
            nonlocal nodes
            nodes += 1
            if (nodes & 63) == 0 and time.perf_counter() >= deadline:
                raise _SearchTimeout

            # Check terminal mobility for side to move
            if perspective == 1:
                blk = blocked_mask(s.obstacles_bb, s.trails_bb, opp_idx=s.opp_idx, bomb_idx=s.placed_idx)
                pairs = legal_move_pairs(s.my_idx, blk)
                cur_idx = s.my_idx
            else:
                blk = blocked_mask(s.obstacles_bb, s.trails_bb, opp_idx=s.my_idx, bomb_idx=s.placed_idx)
                pairs = legal_move_pairs(s.opp_idx, blk)
                cur_idx = s.opp_idx

            if not pairs:
                return LOSS_SCORE + s.turn

            if depth <= 0:
                return _evaluate_leaf(s, perspective)

            tt_key = (
                s.my_idx,
                s.opp_idx,
                s.trails_bb,
                s.obstacles_bb,
                s.has_bomb_my,
                s.has_bomb_opp,
                s.placed_idx,
                s.placed_cd,
                perspective,
            )
            tt_best_target = -1
            entry = tt.get(tt_key)
            if entry is not None:
                e_depth, e_val, e_flag, e_best = entry
                tt_best_target = e_best
                if e_depth >= depth:
                    if e_flag == _EXACT:
                        return e_val
                    if e_flag == _LOWER and e_val > alpha:
                        alpha = e_val
                    elif e_flag == _UPPER and e_val < beta:
                        beta = e_val
                    if alpha >= beta:
                        return e_val

            # Order moves: TT move first, then highest onward mobility & non-blast
            cur_bit = 1 << cur_idx
            blast_bb = BLAST_MASKS[s.placed_idx] if s.placed_idx >= 0 else 0
            pairs.sort(
                key=lambda p: (
                    0 if p[1] == tt_best_target else 1,
                    1 if ((1 << p[1]) & blast_bb) else 0,
                    -count_legal_moves(p[1], blk | cur_bit),
                )
            )

            orig_alpha = alpha
            best_v = -math.inf
            best_t = pairs[0][1]

            for _, t_idx in pairs:
                if perspective == 1:
                    new_trails = s.trails_bb | cur_bit
                    new_obs = s.obstacles_bb
                    has_my = s.has_bomb_my
                    has_opp = s.has_bomb_opp
                    pickup = s.pickup_active
                    if pickup and t_idx == CENTRE_INDEX:
                        has_my = True
                        pickup = False
                    nxt_my, nxt_opp = t_idx, s.opp_idx
                    nxt_t = s.turn  # opponent completes the simultaneous turn conceptually
                else:
                    new_trails = s.trails_bb | cur_bit
                    new_obs = s.obstacles_bb
                    has_my = s.has_bomb_my
                    has_opp = s.has_bomb_opp
                    pickup = s.pickup_active
                    if pickup and t_idx == CENTRE_INDEX:
                        has_opp = True
                        pickup = False
                    nxt_my, nxt_opp = s.my_idx, t_idx
                    nxt_t = s.turn + 1

                p_idx, p_pt, p_cd = s.placed_idx, s.placed_pt, s.placed_cd
                # Trigger blast when opponent completes turn `s.turn`
                if perspective == -1 and p_idx >= 0 and p_cd >= 0 and s.turn == p_pt + p_cd:
                    new_trails, new_obs, elim_my, elim_opp = apply_explosion(
                        p_idx,
                        new_trails,
                        new_obs,
                        nxt_my,
                        nxt_opp,
                        destroy_obstacles=s.destroy_obstacles,
                    )
                    p_idx, p_pt, p_cd = -1, -1, -1
                    if elim_my and elim_opp:
                        val = 0.0
                        if val > best_v:
                            best_v = val
                            best_t = t_idx
                        if best_v > alpha:
                            alpha = best_v
                        if alpha >= beta:
                            break
                        continue
                    # From perspective == -1 (opponent moving), opponent losing is +WIN_SCORE for opponent!
                    if elim_my:
                        val = WIN_SCORE - s.turn
                        if val > best_v:
                            best_v = val
                            best_t = t_idx
                        if best_v > alpha:
                            alpha = best_v
                        if alpha >= beta:
                            break
                        continue
                    if elim_opp:
                        val = LOSS_SCORE + s.turn
                        if val > best_v:
                            best_v = val
                            best_t = t_idx
                        if best_v > alpha:
                            alpha = best_v
                        if alpha >= beta:
                            break
                        continue

                child = SearchState(
                    turn=nxt_t,
                    my_idx=nxt_my,
                    opp_idx=nxt_opp,
                    obstacles_bb=new_obs,
                    trails_bb=new_trails,
                    has_bomb_my=has_my,
                    has_bomb_opp=has_opp,
                    pickup_active=pickup,
                    pickup_resolved=s.pickup_resolved,
                    bomb_spawn_turn=s.bomb_spawn_turn,
                    placed_idx=p_idx,
                    placed_pt=p_pt,
                    placed_cd=p_cd,
                    destroy_obstacles=s.destroy_obstacles,
                )
                val = -_negamax(child, depth - 1, -beta, -alpha, -perspective)
                if val > best_v:
                    best_v = val
                    best_t = t_idx
                if best_v > alpha:
                    alpha = best_v
                if alpha >= beta:
                    break

            flag = _EXACT if (orig_alpha < best_v < beta) else (_LOWER if best_v >= beta else _UPPER)
            tt[tt_key] = (depth, best_v, flag, best_t)
            return best_v

        # Iterative deepening on top of the exact simultaneous root matrix
        # Depth 1 evaluates the exact post-simultaneous-turn leaf directly.
        try:
            for depth in range(1, max_depth + 1):
                if depth > 1 and time.perf_counter() >= deadline:
                    break

                cur_scores: dict[SimAction, float] = {}
                for i, a_my in enumerate(my_actions):
                    row_vals: list[float] = []
                    for j in range(len(opp_actions)):
                        if time.perf_counter() >= deadline:
                            raise _SearchTimeout
                        child_state, outcome = joint_children[i][j]
                        if outcome == 1:
                            v = WIN_SCORE - state.turn
                        elif outcome == -1:
                            v = LOSS_SCORE + state.turn
                        elif outcome == 0:
                            v = 0.0
                        elif depth == 1:
                            v = _evaluate_leaf(child_state, 1)
                        else:
                            v = _negamax(child_state, depth - 1, -math.inf, math.inf, 1)
                        row_vals.append(v)

                    worst_v = min(row_vals)
                    blend = min(1.0, max(0.0, float(opp_model_blend)))
                    if opp_action_probs and blend > 0.0:
                        w_sum = 0.0
                        weighted = 0.0
                        fallback_p = 1.0 / max(1, len(opp_actions))
                        for j_idx, rv in enumerate(row_vals):
                            p = opp_action_probs.get(opp_actions[j_idx], fallback_p)
                            weighted += p * rv
                            w_sum += p
                        model_exp = (weighted / w_sum) if w_sum > 0.0 else worst_v
                    else:
                        model_exp = worst_v

                    if not opp_action_probs or blend < 1.0:
                        # Phase 5 Champion baseline: rank-weighted adversarial expectation
                        sorted_vals = sorted(row_vals)
                        w_sum = 0.0
                        weighted = 0.0
                        for rank, rv in enumerate(sorted_vals):
                            w = 1.0 / (rank + 1.5)
                            weighted += w * rv
                            w_sum += w
                        rank_exp = weighted / w_sum if w_sum > 0 else worst_v
                    else:
                        rank_exp = model_exp

                    if opp_action_probs and blend > 0.0:
                        exp_v = blend * model_exp + (1.0 - blend) * rank_exp
                    else:
                        exp_v = rank_exp

                    base_score = worst_weight * worst_v + (1.0 - worst_weight) * exp_v
                    if opening_bias is not None:
                        base_score += opening_bias.get(a_my, 0.0)
                    cur_scores[a_my] = base_score

                best_action = max(my_actions, key=lambda a: cur_scores[a])
                best_score = cur_scores[best_action]
                best_action_scores = cur_scores
                depth_completed = depth

                # Order root moves best-first for the next deeper iteration
                my_actions_sorted_indices = sorted(
                    range(len(my_actions)),
                    key=lambda idx: cur_scores[my_actions[idx]],
                    reverse=True,
                )
                my_actions = [my_actions[idx] for idx in my_actions_sorted_indices]
                joint_children = [joint_children[idx] for idx in my_actions_sorted_indices]
        except _SearchTimeout:
            pass

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return NegamaxResult(
            action=best_action,
            score=best_score,
            depth_reached=depth_completed,
            nodes_searched=nodes,
            elapsed_ms=elapsed_ms,
            action_scores=best_action_scores,
        )
