"""Enhanced behavioral Opponent Intelligence & Robust Multi-Action Predictor (Phase 12).

Wraps ``engine/opponent_model.py`` to add longitudinal behavioral metrics:
- Bomb placement frequency.
- Preferred board zones (centre vs perimeter affinity).
- Risk tolerance (entering blast zones or low-mobility corridors).
- Repeated directional persistence & sudden mistake detection.
- Robust multi-action probability distribution that avoids assuming
  deterministic single-move opponent play.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from engine.bitboard import BLAST_MASKS, BOARD_SIZE, CENTRE_INDEX, coord_to_index
from engine.movegen import blocked_mask, count_legal_moves, legal_move_pairs
from engine.opponent_model import OpponentModel, OpponentProfile, OpponentStyle
from simulator.sim import SimAction, move_action

if TYPE_CHECKING:
    from engine.negamax import SearchState
    from simulator.match_state import MatchStateTracker


@dataclass(frozen=True, slots=True)
class OpponentBehaviorTelemetry:
    """Rich behavioral summary extending ``OpponentProfile``."""

    profile: OpponentProfile
    bomb_placements_observed: int
    bomb_frequency: float
    centre_affinity: float
    risk_tolerance: float
    direction_repeat_rate: float
    opponent_mistake_detected: bool
    mistake_reason: str


class PredictiveOpponentEngine:
    """Behavioral tracker & robust multi-action predictor over Fog-of-War observations."""

    def __init__(self, *, robust_uniform_mix: float = 0.20) -> None:
        self.base_model = OpponentModel()
        self.robust_uniform_mix = min(0.50, max(0.05, float(robust_uniform_mix)))
        self._turns_observed: int = 0
        self._bombs_observed: int = 0
        self._prev_placed_owner: str | None = None
        self._prev_opp_idx: int = -1
        self._prev_delta: tuple[int, int] | None = None
        self._repeat_dirs: int = 0
        self._move_samples: int = 0
        self._centre_samples: int = 0
        self._risk_events: int = 0
        self._opp_mistake: bool = False
        self._mistake_reason: str = ""

    def reset(self) -> None:
        self.base_model = OpponentModel()
        self._turns_observed = 0
        self._bombs_observed = 0
        self._prev_placed_owner = None
        self._prev_opp_idx = -1
        self._prev_delta = None
        self._repeat_dirs = 0
        self._move_samples = 0
        self._centre_samples = 0
        self._risk_events = 0
        self._opp_mistake = False
        self._mistake_reason = ""

    def observe(self, tracker: MatchStateTracker, obs: Any) -> OpponentBehaviorTelemetry:
        """Update base style beliefs and longitudinal behavioral frequencies."""
        prof = self.base_model.observe(tracker, obs)
        self._turns_observed += 1
        self._opp_mistake = False
        self._mistake_reason = ""

        if self._prev_placed_owner != "OPP" and tracker.placed_owner == "OPP":
            self._bombs_observed += 1
        self._prev_placed_owner = tracker.placed_owner

        cur_opp_idx = (
            coord_to_index(*tracker.opp_confirmed_pos)
            if tracker.opp_confirmed_pos is not None
            else -1
        )
        if cur_opp_idx >= 0:
            r, c = cur_opp_idx // BOARD_SIZE, cur_opp_idx % BOARD_SIZE
            if max(abs(r - 4), abs(c - 4)) <= 1:
                self._centre_samples += 1

            blk = blocked_mask(
                tracker.obstacles_bb,
                tracker.observed_trails_bb,
                opp_idx=tracker.my_idx,
                bomb_idx=tracker.placed_pos_idx,
            )
            opp_exits = count_legal_moves(cur_opp_idx, blk)

            # Check mistake indicators: opponent stepped into blast or into <= 1-exit dead-end
            in_blast = tracker.placed_pos_idx >= 0 and bool(
                (1 << cur_opp_idx) & BLAST_MASKS[tracker.placed_pos_idx]
            )
            if in_blast:
                self._risk_events += 1
                self._opp_mistake = True
                self._mistake_reason = "Opponent entered active 3x3 blast area"
            elif opp_exits <= 1:
                self._risk_events += 1
                self._opp_mistake = True
                self._mistake_reason = f"Opponent stepped into dead-end/tight cell (exits={opp_exits})"

            if self._prev_opp_idx >= 0 and cur_opp_idx != self._prev_opp_idx:
                pr, pc = self._prev_opp_idx // BOARD_SIZE, self._prev_opp_idx % BOARD_SIZE
                delta = (r - pr, c - pc)
                self._move_samples += 1
                if self._prev_delta is not None and delta == self._prev_delta:
                    self._repeat_dirs += 1
                self._prev_delta = delta

        self._prev_opp_idx = cur_opp_idx

        t_denom = max(1, self._turns_observed)
        m_denom = max(1, self._move_samples)
        return OpponentBehaviorTelemetry(
            profile=prof,
            bomb_placements_observed=self._bombs_observed,
            bomb_frequency=self._bombs_observed / t_denom,
            centre_affinity=self._centre_samples / max(1, m_denom),
            risk_tolerance=self._risk_events / max(1, m_denom),
            direction_repeat_rate=self._repeat_dirs / m_denom,
            opponent_mistake_detected=self._opp_mistake,
            mistake_reason=self._mistake_reason,
        )

    def predict_robust_distribution(
        self,
        state: SearchState,
        *,
        include_bombs: bool = True,
    ) -> dict[SimAction, float]:
        """Predict calibrated multi-action distribution blended with robustness floor."""
        base = self.base_model.predict_opponent_actions(state, include_bombs=include_bombs)
        if not base:
            blk = blocked_mask(
                state.obstacles_bb,
                state.trails_bb,
                opp_idx=state.my_idx,
                bomb_idx=state.placed_idx,
            )
            pairs = legal_move_pairs(state.opp_idx, blk)
            if not pairs:
                return {}
            u = 1.0 / len(pairs)
            return {move_action(d): u for d, _ in pairs}

        # Account for UNPREDICTABLE or repeated persistence while keeping safety floor
        p_unp = self.base_model.style_probabilities().get(OpponentStyle.UNPREDICTABLE, 0.1)
        mix = min(0.55, self.robust_uniform_mix + 0.25 * p_unp)
        u_p = 1.0 / len(base)
        out = {act: (1.0 - mix) * prob + mix * u_p for act, prob in base.items()}
        norm = sum(out.values()) or 1.0
        return {act: p / norm for act, p in out.items()}
