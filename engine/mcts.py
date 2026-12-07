"""Simultaneous-Move Determinized MCTS (UCT) for AgentWars.

Handles both key characteristics of Isolation Arena:
1. Simultaneous moves: Tree nodes use Decoupled UCT, independently selecting
   ``a_my`` (maximizing our value) and ``a_opp`` (mixture of adversarial UCT
   and plausible heuristic opponent policies) before resolving the joint step
   via ``step_simultaneous_bb``.
2. Partial observability: Never accesses hidden simulator state. Instead,
   ``sample_determinized_worlds`` builds consistent ``SearchState`` hypotheses
   strictly from ``MatchStateTracker`` and ``AgentObservation``.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from engine.bitboard import (
    BLAST_MASKS,
    BOARD_SIZE,
    CENTRE_INDEX,
    FULL_BOARD_MASK,
    NUM_CELLS,
    coord_to_index,
)
from engine.evaluation import DEFAULT_WEIGHTS, EvalWeights, fast_eval_bb
from engine.movegen import blocked_mask, count_legal_moves, legal_move_pairs
from engine.negamax import (
    SearchState,
    generate_candidate_actions,
    step_simultaneous_bb,
)
from simulator.sim import SimAction, move_action

if TYPE_CHECKING:
    from simulator.match_state import MatchStateTracker


@dataclass(frozen=True, slots=True)
class MCTSResult:
    """Output of ``MCTSSearch.search``."""

    action: SimAction
    win_estimate: float
    simulations: int
    elapsed_ms: float
    action_values: dict[SimAction, float]
    action_visits: dict[SimAction, int]


@dataclass(slots=True)
class _MCTSNode:
    """Simultaneous-move UCT tree node with decoupled per-player action stats."""

    state: SearchState
    my_actions: list[SimAction]
    opp_actions: list[SimAction]
    terminal_outcome: int | None = None
    visits: int = 0
    my_visits: list[int] = field(default_factory=list)
    my_value_sum: list[float] = field(default_factory=list)
    opp_visits: list[int] = field(default_factory=list)
    opp_value_sum: list[float] = field(default_factory=list)
    children: dict[tuple[int, int], _MCTSNode] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.my_visits:
            self.my_visits = [0] * len(self.my_actions)
            self.my_value_sum = [0.0] * len(self.my_actions)
        if not self.opp_visits:
            self.opp_visits = [0] * len(self.opp_actions)
            self.opp_value_sum = [0.0] * len(self.opp_actions)


def _normalize_eval(raw_score: float) -> float:
    """Squash scalar evaluation smoothly into (-1.0, +1.0)."""
    return math.tanh(raw_score / 120.0)


def _select_uct_index(
    visits: list[int],
    value_sum: list[float],
    total_visits: int,
    c_puct: float,
    rng: random.Random,
) -> int:
    n_acts = len(visits)
    if n_acts <= 1:
        return 0
    unvisited = [i for i, v in enumerate(visits) if v == 0]
    if unvisited:
        # Candidate lists are pre-ordered best-first; bias slightly toward earlier candidates
        return unvisited[0] if rng.random() < 0.7 else rng.choice(unvisited)

    log_n = math.log(max(1, total_visits))
    best_i = 0
    best_ucb = -math.inf
    for i in range(n_acts):
        q = value_sum[i] / visits[i]
        u = c_puct * math.sqrt(log_n / visits[i])
        score = q + u
        if score > best_ucb:
            best_ucb = score
            best_i = i
    return best_i


def _plausible_rollout_move(
    idx: int,
    other_idx: int,
    state: SearchState,
    style: int,
    rng: random.Random,
) -> SimAction:
    """Fast heuristic rollout policy modeling diverse opponent/self styles.

    Styles:
      0 = mobility / territory greedy
      1 = aggressive (close distance / contest pickup)
      2 = defensive (maximize distance & open neighbors)
      3 = randomized legal move
    """
    blk = blocked_mask(state.obstacles_bb, state.trails_bb, opp_idx=other_idx, bomb_idx=state.placed_idx)
    pairs = legal_move_pairs(idx, blk)
    if not pairs:
        return move_action("N")
    if style == 3 or len(pairs) == 1:
        return move_action(rng.choice(pairs)[0])

    danger_bb = BLAST_MASKS[state.placed_idx] if state.placed_idx >= 0 else 0
    idx_bit = 1 << idx
    opp_r, opp_c = other_idx // BOARD_SIZE, other_idx % BOARD_SIZE

    best_d = pairs[0][0]
    best_score = -math.inf
    for d, t_idx in pairs:
        tr, tc = t_idx // BOARD_SIZE, t_idx % BOARD_SIZE
        mob = count_legal_moves(t_idx, blk | idx_bit)
        dist = max(abs(tr - opp_r), abs(tc - opp_c))
        s = mob * 2.0 + rng.uniform(-0.35, 0.35)
        if (1 << t_idx) & danger_bb:
            s -= 15.0
        if state.pickup_active and t_idx == CENTRE_INDEX:
            s += 5.0
        if style == 1:
            s -= dist * 0.6
        elif style == 2:
            s += dist * 0.5
        if s > best_score:
            best_score = s
            best_d = d
    return move_action(best_d)


def sample_determinized_worlds(
    tracker: MatchStateTracker,
    obs: Any,
    *,
    num_worlds: int = 6,
    rng: random.Random | None = None,
) -> list[SearchState]:
    """Build consistent ``SearchState`` hypotheses strictly from ``MatchStateTracker`` and ``obs``."""
    rgen = rng if rng is not None else random.Random(17 + tracker.turn)

    # Extract feasible opponent cells from deductive mask
    opp_candidates: list[int] = []
    tmp = tracker.opp_possible_mask
    while tmp:
        lsb = tmp & -tmp
        opp_candidates.append(lsb.bit_length() - 1)
        tmp ^= lsb

    if not opp_candidates:
        lk_r, lk_c = tracker.opp_last_known_pos
        opp_candidates = [lk_r * BOARD_SIZE + lk_c]

    placed_idx = tracker.placed_pos_idx
    placed_pt = tracker.placed_turn
    if placed_idx >= 0:
        cds = tracker.possible_bomb_cds if tracker.possible_bomb_cds else (2, 3, 4, 5)
    else:
        cds = (-1,)

    worlds: list[SearchState] = []
    # When opponent position, trails in relevant area, and bomb cd are certain, 1-2 worlds suffice
    exact_opp = len(opp_candidates) == 1
    exact_cd = len(cds) == 1
    count = 1 if (exact_opp and exact_cd and tracker.unexplored_mask() == 0) else max(1, num_worlds)

    for w_i in range(count):
        opp_idx = opp_candidates[w_i % len(opp_candidates)] if w_i < len(opp_candidates) else rgen.choice(opp_candidates)
        cd = cds[w_i % len(cds)] if placed_idx >= 0 else -1

        # Sample plausible hidden trails outside 5x5 only for higher-risk unseen cells
        trails_bb = tracker.observed_trails_bb
        if w_i > 0:
            vis_mask = tracker.visible_mask
            for cell_i in range(NUM_CELLS):
                bit = 1 << cell_i
                if (vis_mask & bit) or (tracker.obstacles_bb & bit) or (trails_bb & bit):
                    continue
                if cell_i == opp_idx or cell_i == tracker.my_idx or cell_i == placed_idx:
                    continue
                tp = tracker.cell_trail_prob[cell_i]
                if tp > 0.35 and rgen.random() < (tp * 0.5):
                    trails_bb |= bit

        worlds.append(
            SearchState(
                turn=int(obs.t),
                my_idx=tracker.my_idx,
                opp_idx=opp_idx,
                obstacles_bb=tracker.obstacles_bb,
                trails_bb=trails_bb,
                has_bomb_my=bool(obs.has_bomb),
                has_bomb_opp=tracker.opp_has_bomb_est,
                pickup_active=bool(obs.pickup),
                pickup_resolved=tracker.pickup_ever_seen or (int(obs.t) > 12),
                bomb_spawn_turn=8 if not tracker.pickup_ever_seen and int(obs.t) <= 12 else -1,
                placed_idx=placed_idx,
                placed_pt=placed_pt,
                placed_cd=cd,
                destroy_obstacles=tracker.destroy_obstacles,
            )
        )
    return worlds


class MCTSSearch:
    """Simultaneous-Move UCT Monte Carlo Tree Search with determinization support."""

    def __init__(
        self,
        *,
        exploration_c: float = 1.25,
        rollout_depth: int = 8,
        weights: EvalWeights = DEFAULT_WEIGHTS,
        seed: int = 42,
    ) -> None:
        self.exploration_c = exploration_c
        self.rollout_depth = rollout_depth
        self.weights = weights
        self.rng = random.Random(seed)

    def _rollout(
        self,
        state: SearchState,
        outcome: int | None,
        opp_rollout_style: int | None = None,
    ) -> float:
        if outcome is not None:
            return float(outcome)

        cur = state
        if opp_rollout_style is not None and self.rng.random() < 0.70:
            opp_style = opp_rollout_style
        else:
            opp_style = self.rng.choice((0, 0, 1, 2, 3))
        my_style = self.rng.choice((0, 0, 2))
        for _ in range(self.rollout_depth):
            act_my = _plausible_rollout_move(cur.my_idx, cur.opp_idx, cur, my_style, self.rng)
            act_opp = _plausible_rollout_move(cur.opp_idx, cur.my_idx, cur, opp_style, self.rng)
            cur, term = step_simultaneous_bb(cur, act_my, act_opp)
            if term is not None:
                return float(term)

        raw = fast_eval_bb(
            my_idx=cur.my_idx,
            opp_idx=cur.opp_idx,
            obstacles_bb=cur.obstacles_bb,
            trails_bb=cur.trails_bb,
            has_bomb_my=cur.has_bomb_my,
            has_bomb_opp=cur.has_bomb_opp,
            pickup_active=cur.pickup_active,
            placed_bomb_idx=cur.placed_idx,
            placed_turn=cur.placed_pt,
            current_turn=cur.turn,
            known_countdown=cur.placed_cd if cur.placed_cd >= 0 else None,
            weights=self.weights,
        )
        return _normalize_eval(raw)

    def _sample_opp_index_from_probs(
        self,
        opp_actions: list[SimAction],
        opp_action_probs: dict[SimAction, float],
    ) -> int:
        weights = [max(0.0, opp_action_probs.get(a, 0.01)) for a in opp_actions]
        total = sum(weights)
        if total <= 0.0:
            return self.rng.randrange(len(opp_actions))
        r = self.rng.random() * total
        acc = 0.0
        for idx, w in enumerate(weights):
            acc += w
            if r <= acc:
                return idx
        return len(opp_actions) - 1

    def search_worlds(
        self,
        worlds: list[SearchState],
        *,
        max_simulations: int = 600,
        budget_ms: float = 800.0,
        max_tree_depth: int = 6,
        opp_action_probs: dict[SimAction, float] | None = None,
        opp_rollout_style: int | None = None,
    ) -> MCTSResult:
        """Run simultaneous-move MCTS across one or more consistent world hypotheses."""
        t0 = time.perf_counter()
        deadline = t0 + max(0.005, budget_ms / 1000.0)

        if not worlds:
            return MCTSResult(move_action("N"), 0.0, 0, 0.0, {}, {})

        root_candidates = generate_candidate_actions(worlds[0], for_opponent=False, include_bombs=True)
        if not root_candidates:
            return MCTSResult(
                move_action("N"), -1.0, 0, (time.perf_counter() - t0) * 1000.0, {}, {}
            )
        if len(root_candidates) == 1:
            only = root_candidates[0]
            return MCTSResult(
                only, 0.0, 1, (time.perf_counter() - t0) * 1000.0, {only: 0.0}, {only: 1}
            )

        roots: list[_MCTSNode] = []
        for w in worlds:
            my_acts = list(root_candidates)
            opp_acts = generate_candidate_actions(w, for_opponent=True, include_bombs=True)
            roots.append(_MCTSNode(state=w, my_actions=my_acts, opp_actions=opp_acts))

        total_sims = 0
        n_worlds = len(roots)

        while total_sims < max_simulations and time.perf_counter() < deadline:
            root = roots[total_sims % n_worlds]
            node = root
            path: list[tuple[_MCTSNode, int, int]] = []
            depth = 0

            # Selection + Progressive Expansion
            while node.terminal_outcome is None and depth < max_tree_depth:
                if not node.my_actions or not node.opp_actions:
                    break
                i_my = _select_uct_index(
                    node.my_visits, node.my_value_sum, node.visits, self.exploration_c, self.rng
                )
                if depth == 0 and opp_action_probs and self.rng.random() < 0.40:
                    i_opp = self._sample_opp_index_from_probs(node.opp_actions, opp_action_probs)
                elif self.rng.random() < 0.85:
                    i_opp = _select_uct_index(
                        node.opp_visits, node.opp_value_sum, node.visits, self.exploration_c, self.rng
                    )
                else:
                    i_opp = self.rng.randrange(len(node.opp_actions))

                path.append((node, i_my, i_opp))
                key = (i_my, i_opp)
                child = node.children.get(key)
                if child is None:
                    nxt_state, term = step_simultaneous_bb(
                        node.state, node.my_actions[i_my], node.opp_actions[i_opp]
                    )
                    if term is not None:
                        child = _MCTSNode(
                            state=nxt_state,
                            my_actions=[],
                            opp_actions=[],
                            terminal_outcome=term,
                        )
                    else:
                        # Only evaluate bomb options near root to keep inner tree lean
                        use_bombs = depth < 2
                        child = _MCTSNode(
                            state=nxt_state,
                            my_actions=generate_candidate_actions(
                                nxt_state, for_opponent=False, include_bombs=use_bombs
                            ),
                            opp_actions=generate_candidate_actions(
                                nxt_state, for_opponent=True, include_bombs=use_bombs
                            ),
                            terminal_outcome=None,
                        )
                    node.children[key] = child
                    node = child
                    break
                node = child
                depth += 1

            # Simulation / Rollout
            val = self._rollout(node.state, node.terminal_outcome, opp_rollout_style=opp_rollout_style)
            node.visits += 1

            # Backpropagation
            for p_node, i_my, i_opp in path:
                p_node.visits += 1
                p_node.my_visits[i_my] += 1
                p_node.my_value_sum[i_my] += val
                p_node.opp_visits[i_opp] += 1
                p_node.opp_value_sum[i_opp] -= val

            total_sims += 1

        # Aggregate root action values across all determinized worlds
        agg_visits: dict[SimAction, int] = {a: 0 for a in root_candidates}
        agg_val_sum: dict[SimAction, float] = {a: 0.0 for a in root_candidates}
        for root in roots:
            for idx_a, a in enumerate(root.my_actions):
                agg_visits[a] += root.my_visits[idx_a]
                agg_val_sum[a] += root.my_value_sum[idx_a]

        action_values: dict[SimAction, float] = {}
        for a in root_candidates:
            v_cnt = agg_visits[a]
            action_values[a] = (agg_val_sum[a] / v_cnt) if v_cnt > 0 else -1.0

        # Select action balancing mean Q-value and visit robustness
        best_action = max(
            root_candidates,
            key=lambda a: (action_values[a], agg_visits[a]),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return MCTSResult(
            action=best_action,
            win_estimate=action_values[best_action],
            simulations=total_sims,
            elapsed_ms=elapsed_ms,
            action_values=action_values,
            action_visits=agg_visits,
        )

    def search(
        self,
        state: SearchState,
        *,
        max_simulations: int = 600,
        budget_ms: float = 800.0,
    ) -> MCTSResult:
        """Convenience single-world MCTS entry point."""
        return self.search_worlds(
            [state], max_simulations=max_simulations, budget_ms=budget_ms
        )
