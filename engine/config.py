"""Central configuration system for AgentWars search, evaluation, opening, and opponent modeling.

Avoids scattering tunable hyperparameters across modules while keeping
Phase 5 ``champion_negamax`` completely frozen and reproducible.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from engine.evaluation import DEFAULT_WEIGHTS, EvalWeights


@dataclass(frozen=True, slots=True)
class OpeningConfig:
    """Tunable parameters for early-game opening strategy."""

    max_opening_turn: int = 6
    terr_mult: float = 1.0
    mob_mult: float = 1.0
    centre_mult: float = 1.0
    pressure_mult: float = 1.0
    bias_scale: float = 0.45
    bias_cap: float = 12.0


@dataclass(frozen=True, slots=True)
class OpponentModelConfig:
    """Tunable parameters for Bayesian opponent style tracking & action prediction."""

    prior_strength: float = 3.0
    decay: float = 0.92
    temp_base: float = 1.6
    exploration_floor: float = 0.08
    blend_weight: float = 1.0  # 1.0 = full predicted probs, 0.0 = Phase 5 rank-weighted


@dataclass(frozen=True, slots=True)
class SearchTuningConfig:
    """Tunable parameters for Negamax, MCTS, and adaptive hybrid budget allocation."""

    negamax_worst_weight_far: float = 0.55
    negamax_screen_depth: int = 3
    tactical_negamax_depth: int = 4
    negamax_time_share: float = 0.45
    adaptive_cutoff_ms: float = 110.0
    mcts_exploration_c: float = 1.25
    mcts_rollout_depth: int = 8
    mcts_sim_multiplier: float = 1.6
    mcts_max_simulations: int = 900
    mcts_blend_high: float = 0.45
    mcts_blend_low: float = 0.25


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Unified immutable configuration for an AgentWars search agent."""

    name: str = "custom_agent"
    version: str = "phase9-candidate"
    enable_opening: bool = True
    enable_opponent_model: bool = True
    eval_weights: EvalWeights = field(default_factory=EvalWeights)
    opening: OpeningConfig = field(default_factory=OpeningConfig)
    opponent_model: OpponentModelConfig = field(default_factory=OpponentModelConfig)
    search: SearchTuningConfig = field(default_factory=SearchTuningConfig)

    @classmethod
    def champion_phase5(cls) -> AgentConfig:
        """Return the exact frozen Phase 5 Negamax Champion configuration."""
        return cls(
            name="champion_negamax",
            version="phase5-v1",
            enable_opening=False,
            enable_opponent_model=False,
            eval_weights=DEFAULT_WEIGHTS,
            opening=OpeningConfig(),
            opponent_model=OpponentModelConfig(),
            search=SearchTuningConfig(),
        )

    @classmethod
    def challenger_phase6(cls) -> AgentConfig:
        """Return the baseline Phase 6 AdaptiveChallengerEngine configuration."""
        return cls(
            name="challenger_phase6",
            version="phase6-v1",
            enable_opening=True,
            enable_opponent_model=True,
            eval_weights=DEFAULT_WEIGHTS,
            opening=OpeningConfig(),
            opponent_model=OpponentModelConfig(),
            search=SearchTuningConfig(),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return {
            "name": self.name,
            "version": self.version,
            "enable_opening": self.enable_opening,
            "enable_opponent_model": self.enable_opponent_model,
            "eval_weights": asdict(self.eval_weights),
            "opening": asdict(self.opening),
            "opponent_model": asdict(self.opponent_model),
            "search": asdict(self.search),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentConfig:
        """Reconstruct ``AgentConfig`` from a serialized dictionary."""
        return cls(
            name=str(data.get("name", "custom_agent")),
            version=str(data.get("version", "phase9-candidate")),
            enable_opening=bool(data.get("enable_opening", True)),
            enable_opponent_model=bool(data.get("enable_opponent_model", True)),
            eval_weights=EvalWeights(**data.get("eval_weights", {})),
            opening=OpeningConfig(**data.get("opening", {})),
            opponent_model=OpponentModelConfig(**data.get("opponent_model", {})),
            search=SearchTuningConfig(**data.get("search", {})),
        )


@dataclass(frozen=True, slots=True)
class StrategicPhase12Config:
    """Configuration for experimental Phase 12 tactical intelligence modules.

    All intelligence layers can be enabled/disabled independently without altering
    the frozen Phase 5 Champion base engine.
    """

    name: str = "experimental_phase12"
    version: str = "phase12-exp-v1"
    enable_advanced_opening: bool = True
    enable_territory_intelligence: bool = True
    enable_strategic_bombs: bool = True
    enable_clutch_engine: bool = True
    enable_predictive_opponent: bool = True
    enable_adaptive_phases: bool = True
    enable_tactical_search: bool = True
    allow_obstacle_clearing: bool = False  # Strictly False per PDF p. 5 unless verified live
    clutch_intervention_threshold: float = 18.0
    opening_override_threshold: float = 14.0
    endgame_reach_threshold: int = 16
    territory_deficit_trigger: int = -7
    champion_depth: int = 3
    tactical_depth: int = 2
    champion_budget_share: float = 0.55
    opp_robust_worst_mix: float = 0.25

