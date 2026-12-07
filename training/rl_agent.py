"""Interpretable Linear Function-Approximation RL Agent (Semi-Gradient Q-Learning).

Computes ``Q(s, a) = dot(weights, phi(s, a))`` over 18 bounded, Fog-of-War
observable state-action features in pure standard-library Python.

Why Linear Q-Learning / SARSA here:
- Zero external dependencies (no PyTorch/NumPy needed at match time).
- Sub-millisecond inference (< 0.5 ms/turn), well within the < 3000 ms turn limit.
- Directly interpretable weights aligned with AgentWars tactical mechanics.
- Converges reliably from self-play league experience without neural-net instability.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from engine.bitboard import BLAST_MASKS, BOARD_SIZE, CENTRE_BIT, CENTRE_INDEX, NEIGHBOR_MASKS
from engine.bomb_logic import (
    BOMB_COUNTDOWNS,
    evaluate_bomb_placement,
    min_distance_bb,
    possible_countdowns,
)
from engine.movegen import blocked_mask, count_legal_moves, legal_move_pairs
from engine.negamax import SearchState
from engine.opponent_model import OpponentModel, OpponentStyle
from engine.territory import analyze_voronoi_bb
from simulator.match_state import MatchStateTracker
from simulator.sim import SimAction, bomb_action, move_action

FEATURE_NAMES: tuple[str, ...] = (
    "bias",
    "territory_adv",
    "reachable_diff",
    "mobility_1",
    "mobility_2",
    "dead_end_risk",
    "blast_danger",
    "escape_margin",
    "centre_access",
    "pickup_grab",
    "holding_bomb",
    "bomb_trap_prob",
    "bomb_terr_gain",
    "collision_risk",
    "opp_pressure",
    "opening_phase_mob",
    "opp_style_agg_guard",
    "opp_style_def_centre",
)

# Balanced initial prior weights (small non-zero warm start so initial exploration isn't suicidal,
# while still leaving substantial room for RL optimization; can also start from all zeros).
INITIAL_PRIOR_WEIGHTS: tuple[float, ...] = (
    0.0,   # bias
    2.5,   # territory_adv
    1.5,   # reachable_diff
    1.8,   # mobility_1
    0.8,   # mobility_2
    -2.2,  # dead_end_risk
    -6.0,  # blast_danger
    1.2,   # escape_margin
    0.8,   # centre_access
    1.8,   # pickup_grab
    1.2,   # holding_bomb
    3.5,   # bomb_trap_prob
    1.5,   # bomb_terr_gain
    -1.0,  # collision_risk
    0.5,   # opp_pressure
    0.6,   # opening_phase_mob
    0.4,   # opp_style_agg_guard
    0.4,   # opp_style_def_centre
)


@dataclass(frozen=True, slots=True)
class RLCheckpoint:
    """Versioned model checkpoint saved separately from source code."""

    version: int
    seed: int
    train_matches: int
    feature_names: tuple[str, ...]
    weights: tuple[float, ...]
    training_config: dict[str, Any]
    reward_config: dict[str, Any]
    eval_results: dict[str, Any]

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        payload["feature_names"] = list(self.feature_names)
        payload["weights"] = list(self.weights)
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> RLCheckpoint:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            version=int(data["version"]),
            seed=int(data["seed"]),
            train_matches=int(data["train_matches"]),
            feature_names=tuple(str(x) for x in data["feature_names"]),
            weights=tuple(float(x) for x in data["weights"]),
            training_config=dict(data["training_config"]),
            reward_config=dict(data["reward_config"]),
            eval_results=dict(data["eval_results"]),
        )


def _chebyshev(a: int, b: int) -> int:
    return max(abs(a // BOARD_SIZE - b // BOARD_SIZE), abs(a % BOARD_SIZE - b % BOARD_SIZE))


def extract_action_features(
    tracker: MatchStateTracker,
    obs: Any,
    action: SimAction,
    *,
    opponent_model: OpponentModel | None = None,
    opp_action_probs: dict[SimAction, float] | None = None,
) -> list[float]:
    """Compute the 18 bounded observable features ``phi(s, a)`` using only Fog-of-War data."""
    my_idx = tracker.my_idx
    my_bit = 1 << my_idx
    t = int(obs.t)
    opp_idx = (
        tracker.opp_confirmed_pos[0] * BOARD_SIZE + tracker.opp_confirmed_pos[1]
        if tracker.opp_confirmed_pos is not None
        else -1
    )
    anchor_opp_mask = (1 << opp_idx) if opp_idx >= 0 else tracker.opp_possible_mask
    anchor_opp_idx = opp_idx if opp_idx >= 0 else (tracker.opp_last_known_pos[0] * BOARD_SIZE + tracker.opp_last_known_pos[1])

    style_probs = (
        opponent_model.style_probabilities()
        if opponent_model is not None
        else {OpponentStyle.AGGRESSIVE: 0.18, OpponentStyle.DEFENSIVE: 0.16}
    )

    if action.kind == "BOMB" and action.cd is not None:
        dest_idx = my_idx
        post_trails = tracker.observed_trails_bb
        post_blk = blocked_mask(tracker.obstacles_bb, post_trails, opp_idx=opp_idx, bomb_idx=my_idx)
        bev = evaluate_bomb_placement(
            my_idx=my_idx,
            countdown=int(action.cd),
            has_bomb=bool(obs.has_bomb),
            obstacles_bb=tracker.obstacles_bb,
            trails_bb=tracker.observed_trails_bb,
            opp_idx=opp_idx,
            existing_bomb_idx=tracker.placed_pos_idx,
            destroy_obstacles=tracker.destroy_obstacles,
        )
        holding_after = 0.0
        pickup_grab = 0.0
        trap_prob = bev.opp_trapped_prob if bev.is_safe else 0.0
        bomb_terr = math.tanh(bev.territory_gain / 10.0) if bev.is_safe else -1.0
        blast_danger = 0.0 if bev.is_safe else 1.0
    else:
        from engine.movegen import is_legal_move_idx

        base_blk = blocked_mask(tracker.obstacles_bb, tracker.observed_trails_bb, opp_idx=opp_idx, bomb_idx=tracker.placed_pos_idx)
        dest_idx = is_legal_move_idx(my_idx, action.dir, base_blk) if action.dir is not None else -1
        if dest_idx < 0:
            dest_idx = my_idx
        post_trails = tracker.observed_trails_bb | my_bit
        post_blk = blocked_mask(tracker.obstacles_bb, post_trails, opp_idx=opp_idx, bomb_idx=tracker.placed_pos_idx)
        holding_after = 1.0 if (obs.has_bomb or (obs.pickup and dest_idx == CENTRE_INDEX)) else 0.0
        pickup_grab = 1.0 if (obs.pickup and dest_idx == CENTRE_INDEX) else 0.0
        trap_prob = 0.0
        bomb_terr = 0.0

        blast_danger = 0.0
        if tracker.placed_pos_idx >= 0:
            if (1 << dest_idx) & BLAST_MASKS[tracker.placed_pos_idx]:
                if tracker.placed_cd is not None:
                    rem = (tracker.placed_turn + tracker.placed_cd) - t
                    blast_danger = 1.0 if rem == 0 else (0.5 if rem == 1 else 0.15)
                else:
                    cds = possible_countdowns(tracker.placed_turn, t)
                    rems = [(tracker.placed_turn + c) - t for c in cds]
                    blast_danger = (1.0 / max(1, len(rems))) if (0 in rems) else 0.35

    # Mobility & 2-ply mobility from dest_idx
    safe_exits = count_legal_moves(dest_idx, post_blk)
    dest_bit = 1 << dest_idx
    nbr_mask = NEIGHBOR_MASKS[dest_idx] & ~post_blk
    mob2 = 0
    danger_bb = BLAST_MASKS[tracker.placed_pos_idx] if tracker.placed_pos_idx >= 0 else 0
    non_blast_exits = 0
    tmp = nbr_mask
    while tmp:
        lsb = tmp & -tmp
        ni = lsb.bit_length() - 1
        mob2 += count_legal_moves(ni, post_blk | dest_bit)
        if not ((1 << ni) & danger_bb):
            non_blast_exits += 1
        tmp ^= lsb

    vor = analyze_voronoi_bb(
        my_idx=dest_idx,
        opp_mask=anchor_opp_mask if anchor_opp_mask else (1 << anchor_opp_idx),
        obstacles_bb=tracker.obstacles_bb,
        trails_bb=post_trails,
        placed_bomb_idx=tracker.placed_pos_idx if action.kind != "BOMB" else my_idx,
        placed_turn=tracker.placed_turn if action.kind != "BOMB" else t,
        current_turn=t + 1,
        known_countdown=tracker.placed_cd,
        cell_weights=tracker.cell_confidence,
    )

    d_cen = min_distance_bb(dest_idx, CENTRE_BIT, post_blk, max_steps=8)
    if (obs.pickup or (3 <= t <= 12 and not obs.has_bomb and not tracker.opp_has_bomb_est)) and d_cen >= 0:
        centre_access = max(0.0, (4 - d_cen) / 4.0)
    else:
        centre_access = 0.0

    # Collision risk estimate against confirmed or tightly localized opponent
    collision_risk = 0.0
    if opp_idx >= 0 and action.kind == "MOVE":
        if opp_action_probs:
            for oa, op in opp_action_probs.items():
                if oa.kind == "MOVE" and oa.dir is not None:
                    from engine.movegen import is_legal_move_idx
                    if is_legal_move_idx(opp_idx, oa.dir, 0) == dest_idx:
                        collision_risk += op
        elif _chebyshev(dest_idx, opp_idx) == 1:
            collision_risk = 0.25

    dist_opp = _chebyshev(dest_idx, anchor_opp_idx)
    opp_pressure = max(0.0, 1.0 - dist_opp / 6.0) * (1.0 if vor.weighted_advantage >= 0 else -1.0)
    opening_mob = (safe_exits / 8.0) if t <= 6 else 0.0

    return [
        1.0,
        math.tanh(vor.weighted_advantage / 20.0),
        math.tanh((vor.my_reachable - vor.opp_reachable) / 25.0),
        safe_exits / 8.0,
        min(1.0, mob2 / 32.0),
        1.0 if safe_exits <= 1 else 0.0,
        blast_danger,
        min(1.0, non_blast_exits / 4.0),
        centre_access,
        pickup_grab,
        holding_after,
        trap_prob,
        bomb_terr,
        min(1.0, collision_risk),
        opp_pressure,
        opening_mob,
        style_probs.get(OpponentStyle.AGGRESSIVE, 0.0) * (1.0 - min(1.0, collision_risk)),
        style_probs.get(OpponentStyle.DEFENSIVE, 0.0) * centre_access,
    ]


class LinearRLAgent:
    """Interpretable Linear Q-Learning agent supporting training, inference, and checkpoints."""

    def __init__(
        self,
        *,
        weights: list[float] | tuple[float, ...] | None = None,
        learning_rate: float = 0.015,
        gamma: float = 0.96,
        l2_reg: float = 1e-4,
        seed: int = 42,
    ) -> None:
        if weights is not None:
            if len(weights) != len(FEATURE_NAMES):
                raise ValueError(f"Expected {len(FEATURE_NAMES)} weights, got {len(weights)}")
            self.weights = list(float(w) for w in weights)
        else:
            self.weights = list(INITIAL_PRIOR_WEIGHTS)
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.l2_reg = l2_reg
        self.rng = random.Random(seed)
        self.seed = seed

    def q_value(self, features: list[float]) -> float:
        """Compute ``w · phi``."""
        return sum(w * x for w, x in zip(self.weights, features))

    def legal_candidate_actions(self, tracker: MatchStateTracker, obs: Any) -> list[SimAction]:
        """Generate legal moves plus only self-safe bomb placements."""
        opp_idx = (
            tracker.opp_confirmed_pos[0] * BOARD_SIZE + tracker.opp_confirmed_pos[1]
            if tracker.opp_confirmed_pos is not None
            else -1
        )
        blk = blocked_mask(
            tracker.obstacles_bb,
            tracker.observed_trails_bb,
            opp_idx=opp_idx,
            bomb_idx=tracker.placed_pos_idx,
        )
        pairs = legal_move_pairs(tracker.my_idx, blk)
        if not pairs:
            return []
        actions: list[SimAction] = [move_action(d) for d, _ in pairs]
        if obs.has_bomb and tracker.placed_pos_idx < 0:
            for cd in BOMB_COUNTDOWNS:
                ev = evaluate_bomb_placement(
                    my_idx=tracker.my_idx,
                    countdown=cd,
                    has_bomb=True,
                    obstacles_bb=tracker.obstacles_bb,
                    trails_bb=tracker.observed_trails_bb,
                    opp_idx=opp_idx,
                    existing_bomb_idx=tracker.placed_pos_idx,
                    destroy_obstacles=tracker.destroy_obstacles,
                )
                if ev.is_legal and ev.is_safe:
                    actions.append(bomb_action(cd))
        return actions

    def select_action(
        self,
        tracker: MatchStateTracker,
        obs: Any,
        *,
        epsilon: float = 0.0,
        opponent_model: OpponentModel | None = None,
    ) -> tuple[SimAction, list[float], float, list[SimAction]]:
        """Select a legal action using epsilon-greedy over ``Q(s, a)``.

        Returns ``(chosen_action, chosen_features, chosen_q, legal_actions)``.
        """
        candidates = self.legal_candidate_actions(tracker, obs)
        if not candidates:
            fallback = move_action("N")
            return fallback, [0.0] * len(FEATURE_NAMES), -10.0, []

        opp_probs: dict[SimAction, float] | None = None
        if opponent_model is not None:
            opp_idx = (
                tracker.opp_confirmed_pos[0] * BOARD_SIZE + tracker.opp_confirmed_pos[1]
                if tracker.opp_confirmed_pos is not None
                else (tracker.opp_last_known_pos[0] * BOARD_SIZE + tracker.opp_last_known_pos[1])
            )
            ss = SearchState(
                turn=int(obs.t),
                my_idx=tracker.my_idx,
                opp_idx=opp_idx,
                obstacles_bb=tracker.obstacles_bb,
                trails_bb=tracker.observed_trails_bb,
                has_bomb_my=bool(obs.has_bomb),
                has_bomb_opp=tracker.opp_has_bomb_est,
                pickup_active=bool(obs.pickup),
                pickup_resolved=tracker.pickup_ever_seen or (int(obs.t) > 12),
                bomb_spawn_turn=8,
                placed_idx=tracker.placed_pos_idx,
                placed_pt=tracker.placed_turn,
                placed_cd=tracker.placed_cd if tracker.placed_cd is not None else -1,
                destroy_obstacles=tracker.destroy_obstacles,
            )
            opp_probs = opponent_model.predict_opponent_actions(ss)

        feat_list = [
            extract_action_features(
                tracker, obs, act, opponent_model=opponent_model, opp_action_probs=opp_probs
            )
            for act in candidates
        ]
        q_vals = [self.q_value(f) for f in feat_list]

        if epsilon > 0.0 and self.rng.random() < epsilon:
            idx = self.rng.randrange(len(candidates))
        else:
            best_q = max(q_vals)
            best_indices = [i for i, q in enumerate(q_vals) if q >= best_q - 1e-9]
            idx = self.rng.choice(best_indices) if len(best_indices) > 1 else best_indices[0]

        return candidates[idx], feat_list[idx], q_vals[idx], candidates

    def max_q_for_state(
        self,
        tracker: MatchStateTracker,
        obs: Any,
        *,
        opponent_model: OpponentModel | None = None,
    ) -> float:
        """Compute ``max_a' Q(s', a')`` for TD target calculation."""
        candidates = self.legal_candidate_actions(tracker, obs)
        if not candidates:
            return 0.0
        best = -math.inf
        for act in candidates:
            f = extract_action_features(tracker, obs, act, opponent_model=opponent_model)
            q = self.q_value(f)
            if q > best:
                best = q
        return best

    def update_from_trajectory(
        self,
        features_seq: list[list[float]],
        rewards_seq: list[float],
        returns_seq: list[float],
        next_max_q_seq: list[float],
        *,
        mc_blend: float = 0.35,
    ) -> float:
        """Update linear Q-weights along one match trajectory; returns mean abs TD error."""
        if not features_seq:
            return 0.0
        total_err = 0.0
        n = len(features_seq)
        for t_i in range(n):
            phi = features_seq[t_i]
            q_pred = self.q_value(phi)
            td_target = rewards_seq[t_i] + (0.0 if t_i == n - 1 else self.gamma * next_max_q_seq[t_i])
            target = (1.0 - mc_blend) * td_target + mc_blend * returns_seq[t_i]
            err = max(-10.0, min(10.0, target - q_pred))
            total_err += abs(err)

            step_lr = self.learning_rate
            for j in range(len(self.weights)):
                grad_step = step_lr * (err * phi[j] - self.l2_reg * self.weights[j])
                self.weights[j] = max(-25.0, min(25.0, self.weights[j] + grad_step))

        return total_err / n

    def to_checkpoint(
        self,
        *,
        version: int,
        train_matches: int,
        training_config: dict[str, Any],
        reward_config: dict[str, Any],
        eval_results: dict[str, Any],
    ) -> RLCheckpoint:
        return RLCheckpoint(
            version=version,
            seed=self.seed,
            train_matches=train_matches,
            feature_names=FEATURE_NAMES,
            weights=tuple(self.weights),
            training_config=training_config,
            reward_config=reward_config,
            eval_results=eval_results,
        )

    @classmethod
    def from_checkpoint(cls, checkpoint: RLCheckpoint, **kwargs: Any) -> LinearRLAgent:
        if checkpoint.feature_names != FEATURE_NAMES:
            raise ValueError("Checkpoint feature_names do not match current FEATURE_NAMES")
        return cls(weights=checkpoint.weights, seed=checkpoint.seed, **kwargs)
