"""Experimental Phase 12 Strategic Selector: Frozen Champion + Conditional Tactical Layer.

Operates strictly as:
    Frozen Phase 5 Champion (champion_negamax) + Experimental Phase 12 Layer

Every experimental intelligence component (Advanced Opening, Territory Intelligence,
Strategic Bombs / Terrain Clearing, Predictive Opponent, Adaptive Phases,
Tactical Search, Clutch Engine) can be enabled or disabled independently via
``StrategicPhase12Config``.

Normal Mode delegates directly to Frozen Phase 5 Champion.
Experimental modules intervene ONLY when active, justified by tactical triggers,
and projected to exceed configured expected-outcome thresholds inside the
strict turn budget.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from engine.advanced_opening import AdvancedOpeningDecision, AdvancedOpeningEngine
from engine.bitboard import coord_to_index
from engine.clutch_engine import ClutchCategory, ClutchDecision, ClutchEngine
from engine.config import AgentConfig, StrategicPhase12Config
from engine.movegen import blocked_mask, legal_move_pairs
from engine.negamax import NegamaxSearch
from engine.predictive_opponent import OpponentBehaviorTelemetry, PredictiveOpponentEngine
from engine.search import HybridSearchEngine, fast_safe_fallback
from engine.strategic_bombs import (
    MultiBombThreatReport,
    StrategicBombCandidate,
    analyze_bomb_threats,
    evaluate_strategic_bomb_candidates,
)
from engine.tactical_planner import GamePhase, TacticalPlanner, detect_game_phase
from engine.territory import analyze_territory_intelligence, analyze_voronoi_from_tracker
from simulator.match_state import MatchStateTracker
from simulator.sim import SimAction, move_action


@dataclass(frozen=True, slots=True)
class StrategicDecision:
    """Rich diagnostic output for one Phase 12 decision."""

    action: SimAction
    mode: str  # NORMAL_CHAMPION | OPENING_OVERRIDE | CLUTCH_<CAT> | FORCED_MOVE | SAFE_FALLBACK
    game_phase: GamePhase
    champion_action: SimAction
    clutch: ClutchDecision | None
    opening_decision: AdvancedOpeningDecision | None
    elapsed_ms: float
    detail: str


class StrategicSelector:
    """Phase 12 competitive agent layer wrapping Frozen Phase 5 Champion."""

    def __init__(
        self,
        *,
        config: StrategicPhase12Config | None = None,
        champion_config: AgentConfig | None = None,
    ) -> None:
        self.cfg = config if config is not None else StrategicPhase12Config()
        self.champ_cfg = champion_config if champion_config is not None else AgentConfig.champion_phase5()

        self.champion_negamax = NegamaxSearch(
            weights=self.champ_cfg.eval_weights,
            worst_case_far=self.champ_cfg.search.negamax_worst_weight_far,
        )
        self.world_builder = HybridSearchEngine(config=self.champ_cfg)
        self.opening_engine = AdvancedOpeningEngine()
        self.opponent_engine = PredictiveOpponentEngine(
            robust_uniform_mix=self.cfg.opp_robust_worst_mix
        )
        self.planner = TacticalPlanner(
            weights=self.champ_cfg.eval_weights,
            worst_mix=max(0.20, self.cfg.opp_robust_worst_mix),
            lookahead_depth=self.cfg.tactical_depth,
        )
        self.clutch_engine = ClutchEngine(
            planner=self.planner,
            intervention_threshold=self.cfg.clutch_intervention_threshold,
        )

        # Match telemetry
        self.decision_log: list[StrategicDecision] = []
        self.clutch_checked_turns: int = 0
        self.clutch_trigger_turns: int = 0
        self.clutch_override_turns: int = 0
        self.opening_override_turns: int = 0
        self.strategic_bomb_turns: int = 0
        self.phase_counts: dict[str, int] = {"OPENING": 0, "MIDGAME": 0, "ENDGAME": 0}
        self.clutch_records: list[dict[str, Any]] = []

    def reset_match(self) -> None:
        self.opponent_engine.reset()
        self.decision_log.clear()
        self.clutch_checked_turns = 0
        self.clutch_trigger_turns = 0
        self.clutch_override_turns = 0
        self.opening_override_turns = 0
        self.strategic_bomb_turns = 0
        self.phase_counts = {"OPENING": 0, "MIDGAME": 0, "ENDGAME": 0}
        self.clutch_records.clear()

    def choose_action(
        self,
        tracker: MatchStateTracker,
        obs: Any,
        *,
        budget_ms: float = 45.0,
    ) -> StrategicDecision:
        t0 = time.perf_counter()
        opp_idx = (
            coord_to_index(*tracker.opp_confirmed_pos)
            if tracker.opp_confirmed_pos is not None
            else -1
        )
        blk = blocked_mask(
            tracker.obstacles_bb,
            tracker.observed_trails_bb,
            opp_idx=opp_idx,
            bomb_idx=tracker.placed_pos_idx,
        )
        legal_pairs = legal_move_pairs(tracker.my_idx, blk)
        if not legal_pairs:
            fb = move_action("N")
            dec = StrategicDecision(fb, "SAFE_FALLBACK", GamePhase.ENDGAME, fb, None, None, (time.perf_counter() - t0) * 1000.0, "No legal moves")
            self.decision_log.append(dec)
            return dec

        safe_fb = fast_safe_fallback(
            my_idx=tracker.my_idx,
            obstacles_bb=tracker.obstacles_bb,
            trails_bb=tracker.observed_trails_bb,
            opp_idx=opp_idx,
            placed_bomb_idx=tracker.placed_pos_idx,
        )

        world = self.world_builder._build_primary_world(tracker, obs)

        # 1. Opponent observation & robust multi-action distribution
        opp_telemetry: OpponentBehaviorTelemetry | None = None
        opp_probs: dict[SimAction, float] | None = None
        if self.cfg.enable_predictive_opponent:
            opp_telemetry = self.opponent_engine.observe(tracker, obs)
            opp_probs = self.opponent_engine.predict_robust_distribution(world)

        # 2. Frozen Champion Baseline Search (respecting budget split)
        champ_budget = max(8.0, min(budget_ms * self.cfg.champion_budget_share, budget_ms - 5.0))
        champ_res = self.champion_negamax.search(
            world,
            max_depth=self.cfg.champion_depth,
            budget_ms=champ_budget,
        )
        champ_act = champ_res.action
        if not self._is_legal(champ_act, legal_pairs, obs.has_bomb, tracker.placed_pos_idx):
            champ_act = safe_fb

        # 3. Territory Intelligence & Board-Condition Game Phase
        vor = analyze_voronoi_from_tracker(tracker)
        opp_mask = (1 << opp_idx) if opp_idx >= 0 else tracker.opp_possible_mask
        if opp_mask.bit_count() > 16:
            opp_mask = 1 << coord_to_index(*tracker.opp_last_known_pos)

        if self.cfg.enable_territory_intelligence:
            tinfo = analyze_territory_intelligence(
                my_idx=tracker.my_idx,
                opp_mask=opp_mask,
                obstacles_bb=tracker.obstacles_bb,
                trails_bb=tracker.observed_trails_bb,
                placed_bomb_idx=tracker.placed_pos_idx,
                placed_turn=tracker.placed_turn,
                current_turn=int(obs.t),
                known_countdown=tracker.placed_cd,
                voronoi=vor,
                cell_weights=tracker.cell_confidence,
            )
        else:
            tinfo = analyze_territory_intelligence(
                my_idx=tracker.my_idx,
                opp_mask=opp_mask,
                obstacles_bb=tracker.obstacles_bb,
                trails_bb=tracker.observed_trails_bb,
                voronoi=vor,
            )

        if self.cfg.enable_adaptive_phases:
            game_phase, phase_reason = detect_game_phase(
                tracker,
                obs,
                territory_intel=tinfo,
                endgame_reach_threshold=self.cfg.endgame_reach_threshold,
            )
        else:
            game_phase, phase_reason = GamePhase.MIDGAME, "Adaptive phases disabled"
        self.phase_counts[game_phase.value] = self.phase_counts.get(game_phase.value, 0) + 1

        # 4. Strategic Bombs & Threat Assessment (respecting allow_obstacle_clearing=False default!)
        threats = analyze_bomb_threats(
            my_idx=tracker.my_idx,
            opp_idx=opp_idx,
            obstacles_bb=tracker.obstacles_bb,
            trails_bb=tracker.observed_trails_bb,
            placed_bomb_idx=tracker.placed_pos_idx,
            placed_turn=tracker.placed_turn,
            current_turn=int(obs.t),
            known_countdown=tracker.placed_cd,
            has_bomb_opp=tracker.opp_has_bomb_est,
        )
        bomb_candidates: list[StrategicBombCandidate] = []
        if self.cfg.enable_strategic_bombs and obs.has_bomb and tracker.placed_pos_idx < 0:
            bomb_candidates = evaluate_strategic_bomb_candidates(
                my_idx=tracker.my_idx,
                has_bomb=bool(obs.has_bomb),
                obstacles_bb=tracker.obstacles_bb,
                trails_bb=tracker.observed_trails_bb,
                opp_idx=opp_idx,
                existing_bomb_idx=tracker.placed_pos_idx,
                opp_action_probs=opp_probs,
                allow_obstacle_clearing=self.cfg.allow_obstacle_clearing,
                allow_last_resort=(len(legal_pairs) <= 1 and vor.my_reachable <= 2),
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rem_budget = budget_ms - elapsed_ms

        chosen = champ_act
        mode = "NORMAL_CHAMPION"
        clutch_dec: ClutchDecision | None = None
        open_dec: AdvancedOpeningDecision | None = None
        detail = f"phase={game_phase.value} ({phase_reason}); normal Champion {champ_act}"

        # 5. Conditional Clutch Intelligence Layer (highest priority experimental layer)
        if self.cfg.enable_clutch_engine and self.cfg.enable_tactical_search and rem_budget >= 5.0:
            self.clutch_checked_turns += 1
            clutch_dec = self.clutch_engine.evaluate(
                world=world,
                tracker=tracker,
                obs=obs,
                champion_action=champ_act,
                game_phase=game_phase,
                opp_probs=opp_probs,
                territory_intel=tinfo,
                threats=threats,
                bomb_candidates=bomb_candidates,
                opp_telemetry=opp_telemetry,
                deficit_trigger=self.cfg.territory_deficit_trigger,
                budget_ms=max(4.0, rem_budget - 2.0),
            )
            if clutch_dec.activated:
                self.clutch_trigger_turns += 1
            if clutch_dec.overrode_champion and self._is_legal(
                clutch_dec.chosen_action, legal_pairs, obs.has_bomb, tracker.placed_pos_idx
            ):
                chosen = clutch_dec.chosen_action
                mode = f"CLUTCH_{clutch_dec.category.value}"
                self.clutch_override_turns += 1
                detail = clutch_dec.reason
                self.clutch_records.append(
                    {
                        "turn": int(obs.t),
                        "category": clutch_dec.category.value,
                        "triggers": list(clutch_dec.triggers),
                        "champ_act": f"{champ_act.kind}:{champ_act.dir or champ_act.cd}",
                        "clutch_act": f"{chosen.kind}:{chosen.dir or chosen.cd}",
                        "benefit_delta": round(clutch_dec.benefit_delta, 2),
                        "terr_before": vor.territory_advantage,
                    }
                )

        # 6. Opening Intelligence Layer (only during OPENING when Clutch did not override)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rem_budget = budget_ms - elapsed_ms
        if (
            self.cfg.enable_advanced_opening
            and game_phase == GamePhase.OPENING
            and mode == "NORMAL_CHAMPION"
            and rem_budget >= 5.0
        ):
            dom_style = opp_telemetry.profile.dominant_style.value if opp_telemetry else None
            dom_conf = opp_telemetry.profile.confidence if opp_telemetry else 0.0
            open_dec = self.opening_engine.evaluate(
                tracker, obs, dominant_opp_style=dom_style, opp_confidence=dom_conf
            )
            if open_dec.best_action != champ_act and self._is_legal(
                open_dec.best_action, legal_pairs, obs.has_bomb, tracker.placed_pos_idx
            ):
                # Validate via TacticalPlanner so opening suggestion never overlooks tactical blunder!
                evals, champ_ev = self.planner.evaluate_candidates(
                    world=world,
                    tracker=tracker,
                    obs=obs,
                    champion_action=champ_act,
                    opp_probs=opp_probs,
                    territory_intel=tinfo,
                    threats=threats,
                    bomb_candidates=[],
                    extra_candidates=[("OPENING", open_dec.best_action)],
                    budget_ms=max(4.0, rem_budget - 2.0),
                )
                top = evals[0]
                open_gap = open_dec.best_score - open_dec.move_scores.get(champ_act, open_dec.best_score)
                if (
                    top.action == open_dec.best_action
                    and (top.expected_outcome - champ_ev.expected_outcome) >= self.cfg.opening_override_threshold
                    and top.survival_prob >= champ_ev.survival_prob - 0.02
                    and open_gap >= 2.0
                ):
                    chosen = open_dec.best_action
                    mode = f"OPENING_{open_dec.style.value}"
                    self.opening_override_turns += 1
                    detail = f"Opening {open_dec.style.value}: {open_dec.style_reason}"

        if not self._is_legal(chosen, legal_pairs, obs.has_bomb, tracker.placed_pos_idx):
            chosen = safe_fb
            mode = "SAFE_FALLBACK"

        if chosen.kind == "BOMB":
            self.strategic_bomb_turns += 1

        dec = StrategicDecision(
            action=chosen,
            mode=mode,
            game_phase=game_phase,
            champion_action=champ_act,
            clutch=clutch_dec,
            opening_decision=open_dec,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            detail=detail,
        )
        self.decision_log.append(dec)
        return dec

    @staticmethod
    def _is_legal(act: SimAction, legal_pairs: list[tuple[Any, int]], has_bomb: bool, placed_idx: int) -> bool:
        if act.kind == "MOVE":
            return any(d == act.dir for d, _ in legal_pairs)
        if act.kind == "BOMB":
            return bool(has_bomb and placed_idx < 0 and act.cd in (2, 3, 4, 5) and len(legal_pairs) > 0)
        return False


class ExperimentalPhase12Policy:
    """Standalone Fog-of-War policy wrapper compatible with ``GameSimulator`` & ``TournamentRunner``."""

    def __init__(
        self,
        *,
        config: StrategicPhase12Config | None = None,
        budget_ms: float = 45.0,
        destroy_obstacles: bool = False,
    ) -> None:
        self.cfg = config if config is not None else StrategicPhase12Config()
        self.budget_ms = budget_ms
        self.destroy_obstacles = destroy_obstacles
        self.selector = StrategicSelector(config=self.cfg)
        self.tracker: MatchStateTracker | None = None
        self.times_ms: list[float] = []
        self.match_stats: list[dict[str, Any]] = []

    def on_start(self, start: Any) -> None:
        self.tracker = MatchStateTracker(start, destroy_obstacles=self.destroy_obstacles)
        self.selector.reset_match()
        self.times_ms = []

    def __call__(self, obs: Any) -> SimAction:
        assert self.tracker is not None
        t0 = time.perf_counter()
        self.tracker.update(obs)
        dec = self.selector.choose_action(self.tracker, obs, budget_ms=self.budget_ms)
        self.tracker.record_action(obs.t, dec.action)
        self.times_ms.append((time.perf_counter() - t0) * 1000.0)
        return dec.action
