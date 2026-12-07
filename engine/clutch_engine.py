"""Conditional Clutch Intelligence Engine for AgentWars (Phase 12).

Activates ONLY under verified critical tactical or survival conditions:
1. Agent nearly trapped (very low reachable cells or exits).
2. Opponent nearly trapped (<= 2 legal exits or small pocket).
3. Bomb can open blocked trails / (when enabled) fixed obstacles.
4. Limited safe movement options (<= 1 non-blast hub exit).
5. Tactical force / close bomb-holding contest.
6. Territory deficit paired with concrete tactical upside (never solely from losing).
7. Single-move decisive tactical swing vs Champion default.
8. Opponent mistake detected (stepped into blast or 1-exit dead-end).
9. Bomb escape creation available when boxed in.
10. Normal Champion move exhibits unacceptable survival risk.

Overrides Frozen Champion ONLY when expected outcome improves by >= threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from engine.bitboard import BOARD_SIZE, coord_to_index
from engine.movegen import blocked_mask, count_legal_moves
from engine.predictive_opponent import OpponentBehaviorTelemetry
from engine.strategic_bombs import MultiBombThreatReport, StrategicBombCandidate
from engine.tactical_planner import CandidateEvaluation, GamePhase, TacticalPlanner
from engine.territory import TerritoryIntelligence
from simulator.sim import SimAction

if TYPE_CHECKING:
    from engine.negamax import SearchState
    from simulator.match_state import MatchStateTracker


class ClutchCategory(str, Enum):
    NONE = "NONE"
    EMERGENCY_ESCAPE = "EMERGENCY_ESCAPE"
    TERRAIN_CLEARING_CLUTCH = "TERRAIN_CLEARING_CLUTCH"
    OPPONENT_TRAPPING_CLUTCH = "OPPONENT_TRAPPING_CLUTCH"
    AGGRESSIVE_COMEBACK = "AGGRESSIVE_COMEBACK"
    DEFENSIVE_SURVIVAL = "DEFENSIVE_SURVIVAL"
    ENDGAME_WINNING_TACTIC = "ENDGAME_WINNING_TACTIC"


@dataclass(frozen=True, slots=True)
class ClutchTriggerAssessment:
    """Result of screening whether critical clutch triggers apply."""

    should_activate: bool
    triggers: tuple[str, ...]
    candidate_categories: tuple[ClutchCategory, ...]
    decline_reason: str


@dataclass(frozen=True, slots=True)
class ClutchDecision:
    """Final judgment comparing Clutch candidates vs Normal Champion action."""

    activated: bool
    overrode_champion: bool
    category: ClutchCategory
    chosen_action: SimAction
    champion_action: SimAction
    triggers: tuple[str, ...]
    champion_expected: float
    candidate_expected: float
    benefit_delta: float
    champion_survival: float
    candidate_survival: float
    reason: str


def assess_clutch_triggers(
    *,
    tracker: MatchStateTracker,
    obs: Any,
    game_phase: GamePhase,
    territory_intel: TerritoryIntelligence,
    threats: MultiBombThreatReport,
    bomb_candidates: list[StrategicBombCandidate],
    opp_telemetry: OpponentBehaviorTelemetry | None,
    deficit_trigger: int = -7,
) -> ClutchTriggerAssessment:
    """Detect genuine critical triggers while refusing activation on routine losing boards."""
    triggers: list[str] = []
    cats: list[ClutchCategory] = []
    vor = territory_intel.voronoi

    opp_idx = (
        coord_to_index(*tracker.opp_confirmed_pos)
        if tracker.opp_confirmed_pos is not None
        else -1
    )
    blk_my = blocked_mask(tracker.obstacles_bb, tracker.observed_trails_bb, opp_idx=opp_idx, bomb_idx=tracker.placed_pos_idx)
    my_exits = count_legal_moves(tracker.my_idx, blk_my)

    opp_exits = 8
    dist_opp = 99
    if opp_idx >= 0:
        blk_opp = blocked_mask(tracker.obstacles_bb, tracker.observed_trails_bb, opp_idx=tracker.my_idx, bomb_idx=tracker.placed_pos_idx)
        opp_exits = count_legal_moves(opp_idx, blk_opp)
        dist_opp = max(abs(tracker.my_idx // BOARD_SIZE - opp_idx // BOARD_SIZE), abs(tracker.my_idx % BOARD_SIZE - opp_idx % BOARD_SIZE))

    # 1. Nearly trapped
    if vor.my_reachable <= 10 or my_exits <= 2:
        triggers.append("NEARLY_TRAPPED")
        cats.append(ClutchCategory.EMERGENCY_ESCAPE if threats.my_in_danger_now else ClutchCategory.DEFENSIVE_SURVIVAL)

    # 2. Opponent nearly trapped
    if opp_idx >= 0 and (opp_exits <= 2 or vor.opp_reachable <= 12):
        triggers.append("OPPONENT_NEARLY_TRAPPED")
        cats.append(ClutchCategory.OPPONENT_TRAPPING_CLUTCH)

    # 3. Bomb opens valuable terrain / 9. Bomb creates escape route
    has_clearing_bomb = any(
        bc.terrain_plan is not None and bc.terrain_plan.is_viable for bc in bomb_candidates
    )
    if has_clearing_bomb:
        if vor.my_reachable <= 12:
            triggers.append("BOMB_ESCAPE_ROUTE")
            cats.append(ClutchCategory.EMERGENCY_ESCAPE)
        else:
            triggers.append("TERRAIN_OPENING_BOMB")
            cats.append(ClutchCategory.TERRAIN_CLEARING_CLUTCH)

    # 4. Very limited safe moves / active blast threat
    if territory_intel.safe_moves_count <= 1 or threats.my_in_danger_now or (threats.active_bomb_present and threats.my_in_danger_next):
        triggers.append("LIMITED_SAFE_MOVES")
        cats.append(ClutchCategory.EMERGENCY_ESCAPE if threats.my_in_danger_now else ClutchCategory.DEFENSIVE_SURVIVAL)

    # 5. Tactical force (close duel with bomb or trapping bomb)
    has_trap_bomb = any(bc.opp_trapped_prob >= 0.65 or bc.predictive_hit_prob >= 0.65 for bc in bomb_candidates)
    if (opp_idx >= 0 and dist_opp <= 3 and (obs.has_bomb or threats.opp_can_place_threat)) or has_trap_bomb:
        triggers.append("TACTICAL_FORCE")
        cats.append(ClutchCategory.OPPONENT_TRAPPING_CLUTCH)

    # 6. Territory deficit WITH actionable comeback lever (never activate solely from losing!)
    actionable_comeback = bool(
        has_clearing_bomb
        or has_trap_bomb
        or (obs.has_bomb and opp_idx >= 0 and dist_opp <= 4)
        or (territory_intel.bottleneck_count >= 1 and opp_idx >= 0 and dist_opp <= 4)
    )
    if vor.territory_advantage <= deficit_trigger and actionable_comeback:
        triggers.append("SIGNIFICANT_TERRITORY_DEFICIT_WITH_LEVER")
        cats.append(ClutchCategory.AGGRESSIVE_COMEBACK)

    # 8. Opponent mistake detected
    if opp_telemetry is not None and opp_telemetry.opponent_mistake_detected:
        triggers.append("OPPONENT_MISTAKE")
        cats.append(ClutchCategory.ENDGAME_WINNING_TACTIC if game_phase == GamePhase.ENDGAME else ClutchCategory.OPPONENT_TRAPPING_CLUTCH)

    # Endgame tight battle
    if game_phase == GamePhase.ENDGAME and (vor.my_reachable <= 12 or (opp_idx >= 0 and vor.opp_reachable <= 12)):
        if "ENDGAME_CONTEST" not in triggers:
            triggers.append("ENDGAME_CONTEST")
            cats.append(ClutchCategory.ENDGAME_WINNING_TACTIC if vor.my_reachable >= vor.opp_reachable else ClutchCategory.DEFENSIVE_SURVIVAL)

    if not triggers:
        reason = "Routine position; Frozen Champion handles survival/territory without clutch overhead"
        if vor.territory_advantage <= deficit_trigger and not actionable_comeback:
            reason = "Behind in territory but no actionable tactical lever exists; refusing unnecessary clutch"
        return ClutchTriggerAssessment(False, (), (), reason)

    dedup_cats = tuple(dict.fromkeys(cats))
    return ClutchTriggerAssessment(True, tuple(triggers), dedup_cats, "")


def _map_role_to_category(
    ev: CandidateEvaluation,
    triggers: tuple[str, ...],
    fallback_cat: ClutchCategory,
) -> ClutchCategory:
    if ev.role == "EMERGENCY_ESCAPE" or "NEARLY_TRAPPED" in triggers and ev.survival_prob > 0.8:
        return ClutchCategory.EMERGENCY_ESCAPE
    if ev.role == "TERRAIN_CLEARING":
        return ClutchCategory.TERRAIN_CLEARING_CLUTCH
    if ev.role == "OPPONENT_TRAPPING" or ev.role == "STRATEGIC_BOMB":
        return ClutchCategory.OPPONENT_TRAPPING_CLUTCH
    if ev.role == "DEFENSIVE":
        return ClutchCategory.DEFENSIVE_SURVIVAL
    if ev.role == "TERRITORY_EXPANSION" and "SIGNIFICANT_TERRITORY_DEFICIT_WITH_LEVER" in triggers:
        return ClutchCategory.AGGRESSIVE_COMEBACK
    return fallback_cat


class ClutchEngine:
    """Conditional tactical intervention layer gated strictly by benefit threshold."""

    def __init__(
        self,
        *,
        planner: TacticalPlanner,
        intervention_threshold: float = 18.0,
    ) -> None:
        self.planner = planner
        self.intervention_threshold = float(intervention_threshold)

    def evaluate(
        self,
        *,
        world: SearchState,
        tracker: MatchStateTracker,
        obs: Any,
        champion_action: SimAction,
        game_phase: GamePhase,
        opp_probs: dict[SimAction, float] | None,
        territory_intel: TerritoryIntelligence,
        threats: MultiBombThreatReport,
        bomb_candidates: list[StrategicBombCandidate],
        opp_telemetry: OpponentBehaviorTelemetry | None,
        deficit_trigger: int = -7,
        budget_ms: float = 25.0,
    ) -> ClutchDecision:
        assessment = assess_clutch_triggers(
            tracker=tracker,
            obs=obs,
            game_phase=game_phase,
            territory_intel=territory_intel,
            threats=threats,
            bomb_candidates=bomb_candidates,
            opp_telemetry=opp_telemetry,
            deficit_trigger=deficit_trigger,
        )
        if not assessment.should_activate:
            return ClutchDecision(
                activated=False,
                overrode_champion=False,
                category=ClutchCategory.NONE,
                chosen_action=champion_action,
                champion_action=champion_action,
                triggers=(),
                champion_expected=0.0,
                candidate_expected=0.0,
                benefit_delta=0.0,
                champion_survival=1.0,
                candidate_survival=1.0,
                reason=assessment.decline_reason,
            )

        evals, champ_ev = self.planner.evaluate_candidates(
            world=world,
            tracker=tracker,
            obs=obs,
            champion_action=champion_action,
            opp_probs=opp_probs,
            territory_intel=territory_intel,
            threats=threats,
            bomb_candidates=bomb_candidates,
            budget_ms=budget_ms,
        )
        best_ev = evals[0]
        triggers = assessment.triggers

        # Condition 7 & 10: Check Champion risk / swing even if triggers fired
        champ_unacceptable_risk = champ_ev.survival_prob < 0.70 or champ_ev.mobility_after == 0
        delta = best_ev.expected_outcome - champ_ev.expected_outcome

        if best_ev.action == champion_action:
            return ClutchDecision(
                activated=True,
                overrode_champion=False,
                category=ClutchCategory.NONE,
                chosen_action=champion_action,
                champion_action=champion_action,
                triggers=triggers,
                champion_expected=champ_ev.expected_outcome,
                candidate_expected=champ_ev.expected_outcome,
                benefit_delta=0.0,
                champion_survival=champ_ev.survival_prob,
                candidate_survival=champ_ev.survival_prob,
                reason=f"Clutch assessed ({', '.join(triggers)}), but Frozen Champion move is already optimal.",
            )

        # Must preserve or improve survival unless Champion has high risk and alternative improves it
        safe_improvement = best_ev.survival_prob >= champ_ev.survival_prob - 0.05
        survival_rescue = champ_unacceptable_risk and (best_ev.survival_prob > champ_ev.survival_prob + 0.08)

        should_override = bool(
            (survival_rescue and delta > -50.0)
            or (safe_improvement and delta >= self.intervention_threshold)
        )

        if not should_override:
            return ClutchDecision(
                activated=True,
                overrode_champion=False,
                category=ClutchCategory.NONE,
                chosen_action=champion_action,
                champion_action=champion_action,
                triggers=triggers,
                champion_expected=champ_ev.expected_outcome,
                candidate_expected=best_ev.expected_outcome,
                benefit_delta=delta,
                champion_survival=champ_ev.survival_prob,
                candidate_survival=best_ev.survival_prob,
                reason=(
                    f"Declined override (delta={delta:+.2f} < {self.intervention_threshold:.1f} "
                    f"or survival {best_ev.survival_prob:.2f} vs {champ_ev.survival_prob:.2f})"
                ),
            )

        cat = _map_role_to_category(
            best_ev,
            triggers,
            assessment.candidate_categories[0] if assessment.candidate_categories else ClutchCategory.DEFENSIVE_SURVIVAL,
        )
        if champ_unacceptable_risk and survival_rescue:
            triggers = triggers + ("CHAMPION_HIGH_RISK",)
        elif delta >= 35.0:
            triggers = triggers + ("SINGLE_MOVE_SWING",)

        return ClutchDecision(
            activated=True,
            overrode_champion=True,
            category=cat,
            chosen_action=best_ev.action,
            champion_action=champion_action,
            triggers=tuple(dict.fromkeys(triggers)),
            champion_expected=champ_ev.expected_outcome,
            candidate_expected=best_ev.expected_outcome,
            benefit_delta=delta,
            champion_survival=champ_ev.survival_prob,
            candidate_survival=best_ev.survival_prob,
            reason=f"{cat.value}: overrode Champion {champion_action} -> {best_ev.action} (delta={delta:+.2f}, role={best_ev.role})",
        )
