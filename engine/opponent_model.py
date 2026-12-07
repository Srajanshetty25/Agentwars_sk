"""Lightweight observable Opponent Modeling and Adaptive Action Prediction.

Classifies opponent behavior incrementally using only observable events from
``MatchStateTracker`` and ``AgentObservation`` (never peeking at hidden state):
- AGGRESSIVE: closes distance, applies pressure, accepts close-range contests.
- DEFENSIVE: keeps distance, prioritizes safe high-mobility exits & avoids blasts.
- TERRITORIAL: maximizes Voronoi space and onward mobility.
- BOMB_FOCUSED: targets (4, 4) pickup aggressively and deploys bombs promptly.
- OPPORTUNISTIC: switches toward pickup or traps when opponent mobility drops.
- UNPREDICTABLE: erratic/suboptimal moves into low-mobility or random cells.

Smoothly updates style probabilities across multiple observations (never jumping
to 100% confidence from a single move) and predicts a calibrated probability
distribution over legal opponent actions with an unknown-opponent safety floor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from engine.bitboard import BLAST_MASKS, BOARD_SIZE, CENTRE_BIT, CENTRE_INDEX, NEIGHBOR_MASKS
from engine.bomb_logic import min_distance_bb
from engine.movegen import blocked_mask, count_legal_moves, legal_move_pairs
from simulator.sim import SimAction, bomb_action, move_action

if TYPE_CHECKING:
    from engine.negamax import SearchState
    from simulator.match_state import MatchStateTracker


class OpponentStyle(str, Enum):
    AGGRESSIVE = "AGGRESSIVE"
    DEFENSIVE = "DEFENSIVE"
    TERRITORIAL = "TERRITORIAL"
    BOMB_FOCUSED = "BOMB_FOCUSED"
    OPPORTUNISTIC = "OPPORTUNISTIC"
    UNPREDICTABLE = "UNPREDICTABLE"


_STYLES: tuple[OpponentStyle, ...] = tuple(OpponentStyle)

_DEFAULT_PRIOR: dict[OpponentStyle, float] = {
    OpponentStyle.TERRITORIAL: 0.24,
    OpponentStyle.OPPORTUNISTIC: 0.20,
    OpponentStyle.AGGRESSIVE: 0.18,
    OpponentStyle.DEFENSIVE: 0.16,
    OpponentStyle.BOMB_FOCUSED: 0.12,
    OpponentStyle.UNPREDICTABLE: 0.10,
}


@dataclass(frozen=True, slots=True)
class OpponentProfile:
    """Snapshot of inferred opponent style probabilities and confidence."""

    style_probs: dict[OpponentStyle, float]
    dominant_style: OpponentStyle
    confidence: float
    observations_count: int


def _chebyshev(a: int, b: int) -> int:
    return max(abs(a // BOARD_SIZE - b // BOARD_SIZE), abs(a % BOARD_SIZE - b % BOARD_SIZE))


class OpponentModel:
    """Incremental Bayesian-smoothed classifier & predictor for opponent play."""

    def __init__(
        self,
        *,
        prior_strength: float = 3.0,
        decay: float = 0.92,
        temp_base: float = 1.6,
        exploration_floor: float = 0.08,
    ) -> None:
        self.prior_strength = max(1.0, float(prior_strength))
        self.decay = min(0.99, max(0.5, float(decay)))
        self.temp_base = max(0.3, float(temp_base))
        self.exploration_floor = min(0.5, max(0.01, float(exploration_floor)))
        self._weights: dict[OpponentStyle, float] = {
            s: _DEFAULT_PRIOR[s] * self.prior_strength for s in _STYLES
        }
        self.observations_count: int = 0
        self._last_turn_updated: int = -1
        self._prev_opp_idx: int = -1
        self._prev_my_idx: int = -1
        self._prev_pickup: bool = False
        self._prev_placed_owner: str | None = None

    def style_probabilities(self) -> dict[OpponentStyle, float]:
        """Return normalized probability distribution over the 6 opponent styles."""
        total = sum(self._weights.values())
        if total <= 0.0:
            return dict(_DEFAULT_PRIOR)
        return {s: self._weights[s] / total for s in _STYLES}

    def dominant_style(self) -> tuple[OpponentStyle, float]:
        """Return ``(most_likely_style, confidence_in_0_1)``."""
        probs = self.style_probabilities()
        best_s = max(_STYLES, key=lambda s: probs[s])
        # Confidence combines probability dominance with sample maturity
        max_p = probs[best_s]
        maturity = self.observations_count / (self.observations_count + self.prior_strength)
        # Scale dominance above uniform (1/6)
        dominance = max(0.0, (max_p - (1.0 / len(_STYLES))) / (1.0 - (1.0 / len(_STYLES))))
        conf = min(0.98, maturity * (0.35 + 0.65 * dominance))
        return best_s, conf

    def profile(self) -> OpponentProfile:
        """Return an immutable summary of the current opponent profile."""
        dom, conf = self.dominant_style()
        return OpponentProfile(
            style_probs=self.style_probabilities(),
            dominant_style=dom,
            confidence=conf,
            observations_count=self.observations_count,
        )

    def observe(self, tracker: MatchStateTracker, obs: Any) -> OpponentProfile:
        """Update style belief from newly observed opponent moves or global events."""
        t = int(obs.t)
        if t <= self._last_turn_updated:
            return self.profile()
        self._last_turn_updated = t

        cur_my_idx = tracker.my_idx
        cur_opp_idx = (
            tracker.opp_confirmed_pos[0] * BOARD_SIZE + tracker.opp_confirmed_pos[1]
            if tracker.opp_confirmed_pos is not None
            else -1
        )

        # Global event evidence: opponent collected pickup
        if self._prev_pickup and tracker.pickup_collector == "OPP":
            self._apply_evidence(
                {
                    OpponentStyle.BOMB_FOCUSED: 1.6,
                    OpponentStyle.OPPORTUNISTIC: 1.2,
                    OpponentStyle.TERRITORIAL: 0.5,
                    OpponentStyle.AGGRESSIVE: 0.4,
                    OpponentStyle.DEFENSIVE: 0.2,
                    OpponentStyle.UNPREDICTABLE: 0.1,
                }
            )

        # Global event evidence: opponent placed a bomb
        if self._prev_placed_owner != "OPP" and tracker.placed_owner == "OPP":
            close_to_me = (
                cur_opp_idx >= 0 and _chebyshev(cur_opp_idx, cur_my_idx) <= 2
            ) or (tracker.placed_pos_idx >= 0 and _chebyshev(tracker.placed_pos_idx, cur_my_idx) <= 2)
            self._apply_evidence(
                {
                    OpponentStyle.BOMB_FOCUSED: 1.5,
                    OpponentStyle.AGGRESSIVE: 1.1 if close_to_me else 0.4,
                    OpponentStyle.OPPORTUNISTIC: 1.0,
                    OpponentStyle.TERRITORIAL: 0.5,
                    OpponentStyle.DEFENSIVE: 0.3,
                    OpponentStyle.UNPREDICTABLE: 0.2,
                }
            )

        # Direct movement observation when opponent was confirmed on consecutive turns
        if self._prev_opp_idx >= 0 and cur_opp_idx >= 0 and self._prev_opp_idx != cur_opp_idx:
            ref_my = self._prev_my_idx if self._prev_my_idx >= 0 else cur_my_idx
            d_before = _chebyshev(self._prev_opp_idx, ref_my)
            d_after = _chebyshev(cur_opp_idx, ref_my)

            blk = blocked_mask(
                tracker.obstacles_bb,
                tracker.observed_trails_bb,
                opp_idx=cur_my_idx,
                bomb_idx=tracker.placed_pos_idx,
            )
            prev_pairs = legal_move_pairs(self._prev_opp_idx, blk & ~(1 << cur_opp_idx))
            chosen_mob = count_legal_moves(cur_opp_idx, blk | (1 << self._prev_opp_idx))
            max_avail_mob = max(
                (count_legal_moves(n, blk | (1 << self._prev_opp_idx)) for _, n in prev_pairs),
                default=chosen_mob,
            )

            ev: dict[OpponentStyle, float] = {s: 0.20 for s in _STYLES}

            # Distance toward vs away from us
            if d_after < d_before:
                ev[OpponentStyle.AGGRESSIVE] += 1.4
                ev[OpponentStyle.OPPORTUNISTIC] += 0.5
            elif d_after > d_before:
                ev[OpponentStyle.DEFENSIVE] += 1.2
                ev[OpponentStyle.TERRITORIAL] += 0.5

            # Centre pickup attraction
            if self._prev_pickup or (3 <= t <= 12 and not tracker.opp_has_bomb_est):
                dc_before = _chebyshev(self._prev_opp_idx, CENTRE_INDEX)
                dc_after = _chebyshev(cur_opp_idx, CENTRE_INDEX)
                if dc_after < dc_before:
                    ev[OpponentStyle.BOMB_FOCUSED] += 1.0
                    ev[OpponentStyle.OPPORTUNISTIC] += 0.8

            # Mobility & corridor vs open preference
            if max_avail_mob >= 4 and chosen_mob <= max(1, max_avail_mob - 3):
                ev[OpponentStyle.UNPREDICTABLE] += 1.3
            elif chosen_mob >= max(4, max_avail_mob - 1):
                ev[OpponentStyle.TERRITORIAL] += 1.0
                ev[OpponentStyle.DEFENSIVE] += 0.7

            # Blast avoidance
            if tracker.placed_pos_idx >= 0:
                blast_bb = BLAST_MASKS[tracker.placed_pos_idx]
                if ((1 << self._prev_opp_idx) & blast_bb) and not ((1 << cur_opp_idx) & blast_bb):
                    ev[OpponentStyle.DEFENSIVE] += 0.7
                    ev[OpponentStyle.TERRITORIAL] += 0.5
                elif (1 << cur_opp_idx) & blast_bb:
                    ev[OpponentStyle.UNPREDICTABLE] += 0.8

            self._apply_evidence(ev)
        elif self._prev_opp_idx >= 0 and cur_opp_idx < 0:
            # Opponent just stepped out of our 5x5 vision -> moved away / prioritized own space
            self._apply_evidence(
                {
                    OpponentStyle.DEFENSIVE: 0.8,
                    OpponentStyle.TERRITORIAL: 0.8,
                    OpponentStyle.OPPORTUNISTIC: 0.4,
                    OpponentStyle.BOMB_FOCUSED: 0.3,
                    OpponentStyle.AGGRESSIVE: 0.1,
                    OpponentStyle.UNPREDICTABLE: 0.2,
                }
            )
        elif self._prev_opp_idx < 0 and cur_opp_idx >= 0 and self._last_turn_updated > 1:
            # Opponent entered our 5x5 vision window -> approaching or contesting space
            self._apply_evidence(
                {
                    OpponentStyle.AGGRESSIVE: 0.9,
                    OpponentStyle.OPPORTUNISTIC: 0.7,
                    OpponentStyle.TERRITORIAL: 0.5,
                    OpponentStyle.BOMB_FOCUSED: 0.3,
                    OpponentStyle.DEFENSIVE: 0.1,
                    OpponentStyle.UNPREDICTABLE: 0.2,
                }
            )

        self._prev_opp_idx = cur_opp_idx
        self._prev_my_idx = cur_my_idx
        self._prev_pickup = bool(obs.pickup)
        self._prev_placed_owner = tracker.placed_owner
        return self.profile()

    def _apply_evidence(self, evidence: dict[OpponentStyle, float]) -> None:
        # Mildly decay old evidence while keeping baseline prior floor
        for s in _STYLES:
            floor = _DEFAULT_PRIOR[s] * self.prior_strength * 0.5
            self._weights[s] = max(floor, self._weights[s] * self.decay) + evidence.get(s, 0.0)
        self.observations_count += 1

    def predict_opponent_actions(
        self,
        state: SearchState,
        *,
        include_bombs: bool = True,
    ) -> dict[SimAction, float]:
        """Predict a calibrated probability distribution over legal opponent actions.

        Includes a safety floor on unexpected legal moves and smoothly adapts
        to ``self.style_probabilities()``. Falls back safely to uniform survival
        weights if state or arithmetic fails.
        """
        try:
            opp_idx = state.opp_idx
            my_idx = state.my_idx
            blk = blocked_mask(
                state.obstacles_bb,
                state.trails_bb,
                opp_idx=my_idx,
                bomb_idx=state.placed_idx,
            )
            pairs = legal_move_pairs(opp_idx, blk)
            if not pairs:
                return {}

            probs_style = self.style_probabilities()
            p_agg = probs_style[OpponentStyle.AGGRESSIVE]
            p_def = probs_style[OpponentStyle.DEFENSIVE]
            p_ter = probs_style[OpponentStyle.TERRITORIAL]
            p_bmb = probs_style[OpponentStyle.BOMB_FOCUSED]
            p_opp = probs_style[OpponentStyle.OPPORTUNISTIC]
            p_unp = probs_style[OpponentStyle.UNPREDICTABLE]

            danger_bb = 0
            if state.placed_idx >= 0:
                if state.placed_cd < 0 or state.turn == state.placed_pt + state.placed_cd:
                    danger_bb = BLAST_MASKS[state.placed_idx]
                elif state.turn + 1 == state.placed_pt + state.placed_cd:
                    danger_bb = BLAST_MASKS[state.placed_idx]

            opp_bit = 1 << opp_idx
            d_now_me = _chebyshev(opp_idx, my_idx)
            d_now_cen = _chebyshev(opp_idx, CENTRE_INDEX)

            utilities: list[tuple[SimAction, float]] = []
            for d, t_idx in pairs:
                act = move_action(d)
                post_blk = blk | opp_bit
                mob_1 = count_legal_moves(t_idx, post_blk)

                # Survival foundation (shared across all rational styles)
                u = 0.0
                if mob_1 == 0:
                    u -= 18.0
                elif mob_1 == 1:
                    u -= 3.0
                if (1 << t_idx) & danger_bb:
                    u -= 14.0 * (1.0 - 0.5 * p_unp)

                # Style-weighted features
                u += (mob_1 * 0.9) * (p_ter * 1.4 + p_def * 1.2 + p_opp * 0.8 + 0.4)

                d_after_me = _chebyshev(t_idx, my_idx)
                delta_me = d_now_me - d_after_me  # +1 if moved closer to us
                u += delta_me * (p_agg * 2.6 + p_opp * 0.8 - p_def * 1.8)

                if state.pickup_active:
                    if t_idx == CENTRE_INDEX:
                        u += 4.5 + p_bmb * 4.5 + p_opp * 3.0
                    else:
                        dc_after = _chebyshev(t_idx, CENTRE_INDEX)
                        u += (d_now_cen - dc_after) * (p_bmb * 2.2 + p_opp * 1.5)

                utilities.append((act, u))

            # Plausible bomb placement action when opponent holds a bomb
            if include_bombs and state.has_bomb_opp and state.placed_idx < 0:
                my_in_blast = bool((1 << my_idx) & BLAST_MASKS[opp_idx])
                u_bomb = -1.5 + p_bmb * 4.0 + (3.5 if my_in_blast else 0.0) + p_agg * (1.5 if my_in_blast else 0.0)
                utilities.append((bomb_action(2), u_bomb))

            # Temperature softmax + uniform exploration floor (never assumes deterministic play)
            temp = self.temp_base + 2.5 * p_unp + (0.6 if self.observations_count < 3 else 0.0)
            max_u = max(u for _, u in utilities)
            exps = [math.exp(max(-15.0, min(15.0, (u - max_u) / temp))) for _, u in utilities]
            sum_e = sum(exps) or 1.0

            eps_floor = min(0.45, self.exploration_floor + 0.25 * p_unp + (0.08 if self.observations_count == 0 else 0.0))
            n_act = len(utilities)
            uniform_p = 1.0 / n_act
            out: dict[SimAction, float] = {}
            for (act, _), e_val in zip(utilities, exps):
                model_p = e_val / sum_e
                out[act] = (1.0 - eps_floor) * model_p + eps_floor * uniform_p
            return out
        except Exception:
            # Safe fallback: uniform over legal moves
            blk = blocked_mask(state.obstacles_bb, state.trails_bb, opp_idx=state.my_idx, bomb_idx=state.placed_idx)
            pairs = legal_move_pairs(state.opp_idx, blk)
            if not pairs:
                return {}
            p = 1.0 / len(pairs)
            return {move_action(d): p for d, _ in pairs}
