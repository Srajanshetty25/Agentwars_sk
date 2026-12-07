"""Central parameter space definitions, bounds, seed splits, and evolutionary operators."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from engine.config import (
    AgentConfig,
    OpeningConfig,
    OpponentModelConfig,
    SearchTuningConfig,
)
from engine.evaluation import EvalWeights

# Strictly disjoint multi-seed evaluation splits (never overlap Phase 7/8 seeds either)
DEFAULT_TRAIN_SEEDS_FAST: tuple[int, ...] = (910001, 910002)
DEFAULT_TRAIN_SEEDS_FULL: tuple[int, ...] = (910001, 910002, 910003, 910004, 910005)
DEFAULT_VAL_SEEDS: tuple[int, ...] = (920001, 920002, 920003, 920004, 920005, 920006)
DEFAULT_HELD_OUT_TEST_SEEDS: tuple[int, ...] = (
    930001,
    930002,
    930003,
    930004,
    930005,
    930006,
    930007,
    930008,
)

# Historical Phase 7/8 seeds kept reserved to prevent any leakage
RESERVED_LEGACY_SEEDS: frozenset[int] = frozenset(
    {2026, 2027, 2028, 2029, 710001, 710002, 710003, 710004, 710005}
)


@dataclass(frozen=True, slots=True)
class ParamSpec:
    """Bounded specification for one tunable hyperparameter."""

    name: str
    kind: Literal["float", "int"]
    low: float
    high: float
    default: float
    group: str


DEFAULT_PARAM_SPECS: tuple[ParamSpec, ...] = (
    # Strategic evaluation weights
    ParamSpec("eval.territory", "float", 4.0, 22.0, 10.0, "evaluation"),
    ParamSpec("eval.reachable", "float", 1.0, 10.0, 3.5, "evaluation"),
    ParamSpec("eval.mobility", "float", 1.5, 12.0, 4.0, "evaluation"),
    ParamSpec("eval.two_ply_mobility", "float", 0.2, 3.0, 0.9, "evaluation"),
    ParamSpec("eval.dead_end_penalty", "float", 6.0, 45.0, 18.0, "evaluation"),
    ParamSpec("eval.bomb_danger_penalty", "float", 90.0, 320.0, 180.0, "evaluation"),
    ParamSpec("eval.escape_route_bonus", "float", 1.5, 18.0, 6.0, "evaluation"),
    ParamSpec("eval.centre_pickup_bonus", "float", 4.0, 36.0, 14.0, "evaluation"),
    ParamSpec("eval.bomb_hold_bonus", "float", 10.0, 60.0, 32.0, "evaluation"),
    ParamSpec("eval.trap_potential", "float", 4.0, 40.0, 18.0, "evaluation"),
    ParamSpec("eval.opponent_pressure", "float", 0.0, 8.0, 2.0, "evaluation"),
    ParamSpec("eval.survival_margin", "float", 4.0, 28.0, 12.0, "evaluation"),
    # Opening strategy parameters
    ParamSpec("opening.max_opening_turn", "int", 2, 7, 6, "opening"),
    ParamSpec("opening.terr_mult", "float", 0.5, 2.0, 1.0, "opening"),
    ParamSpec("opening.mob_mult", "float", 0.5, 2.0, 1.0, "opening"),
    ParamSpec("opening.centre_mult", "float", 0.4, 2.0, 1.0, "opening"),
    ParamSpec("opening.pressure_mult", "float", 0.3, 2.0, 1.0, "opening"),
    ParamSpec("opening.bias_scale", "float", 0.0, 0.75, 0.45, "opening"),
    # Opponent model parameters
    ParamSpec("opp_model.prior_strength", "float", 1.5, 6.0, 3.0, "opponent_model"),
    ParamSpec("opp_model.decay", "float", 0.75, 0.98, 0.92, "opponent_model"),
    ParamSpec("opp_model.temp_base", "float", 0.8, 3.5, 1.6, "opponent_model"),
    ParamSpec("opp_model.exploration_floor", "float", 0.03, 0.35, 0.08, "opponent_model"),
    ParamSpec("opp_model.blend_weight", "float", 0.0, 1.0, 1.0, "opponent_model"),
    # Search depth, risk, MCTS, and time allocation parameters
    ParamSpec("search.negamax_worst_weight_far", "float", 0.35, 0.85, 0.55, "search"),
    ParamSpec("search.negamax_screen_depth", "int", 2, 4, 3, "search"),
    ParamSpec("search.tactical_negamax_depth", "int", 3, 5, 4, "search"),
    ParamSpec("search.negamax_time_share", "float", 0.25, 0.75, 0.45, "search"),
    ParamSpec("search.adaptive_cutoff_ms", "float", 0.0, 120.0, 110.0, "search"),
    ParamSpec("search.mcts_exploration_c", "float", 0.6, 2.0, 1.25, "search"),
    ParamSpec("search.mcts_rollout_depth", "int", 4, 12, 8, "search"),
    ParamSpec("search.mcts_sim_multiplier", "float", 0.8, 3.0, 1.6, "search"),
    ParamSpec("search.mcts_blend_high", "float", 0.10, 0.65, 0.45, "search"),
)

PARAM_SPEC_BY_NAME: dict[str, ParamSpec] = {sp.name: sp for sp in DEFAULT_PARAM_SPECS}


def validate_seed_splits(
    train_seeds: tuple[int, ...] | list[int],
    val_seeds: tuple[int, ...] | list[int],
    test_seeds: tuple[int, ...] | list[int],
) -> None:
    """Ensure train, validation, and held-out test seeds are strictly disjoint."""
    tr = set(train_seeds)
    va = set(val_seeds)
    te = set(test_seeds)
    if tr & va:
        raise ValueError(f"Training and validation seeds overlap: {sorted(tr & va)}")
    if tr & te:
        raise ValueError(f"Training and held-out test seeds overlap: {sorted(tr & te)}")
    if va & te:
        raise ValueError(f"Validation and held-out test seeds overlap: {sorted(va & te)}")
    if (tr | va | te) & RESERVED_LEGACY_SEEDS:
        overlap = sorted((tr | va | te) & RESERVED_LEGACY_SEEDS)
        raise ValueError(f"Seeds overlap reserved Phase 7/8 seeds: {overlap}")


def default_params_dict() -> dict[str, float | int]:
    """Return a clean dictionary of default hyperparameter values."""
    return {
        sp.name: (int(round(sp.default)) if sp.kind == "int" else float(sp.default))
        for sp in DEFAULT_PARAM_SPECS
    }


def clamp_params(params: dict[str, float | int]) -> dict[str, float | int]:
    """Clamp and type-cast all hyperparameters to valid ``DEFAULT_PARAM_SPECS`` bounds."""
    out: dict[str, float | int] = {}
    for sp in DEFAULT_PARAM_SPECS:
        raw = params.get(sp.name, sp.default)
        val = max(sp.low, min(sp.high, float(raw)))
        if sp.kind == "int":
            out[sp.name] = int(round(val))
        else:
            out[sp.name] = round(val, 4)
    return out


def agent_config_to_params(cfg: AgentConfig) -> dict[str, float | int]:
    """Extract flat parameter dictionary from an ``AgentConfig``."""
    raw: dict[str, float | int] = {
        "eval.territory": cfg.eval_weights.territory,
        "eval.reachable": cfg.eval_weights.reachable,
        "eval.mobility": cfg.eval_weights.mobility,
        "eval.two_ply_mobility": cfg.eval_weights.two_ply_mobility,
        "eval.dead_end_penalty": cfg.eval_weights.dead_end_penalty,
        "eval.bomb_danger_penalty": cfg.eval_weights.bomb_danger_penalty,
        "eval.escape_route_bonus": cfg.eval_weights.escape_route_bonus,
        "eval.centre_pickup_bonus": cfg.eval_weights.centre_pickup_bonus,
        "eval.bomb_hold_bonus": cfg.eval_weights.bomb_hold_bonus,
        "eval.trap_potential": cfg.eval_weights.trap_potential,
        "eval.opponent_pressure": cfg.eval_weights.opponent_pressure,
        "eval.survival_margin": cfg.eval_weights.survival_margin,
        "opening.max_opening_turn": cfg.opening.max_opening_turn,
        "opening.terr_mult": cfg.opening.terr_mult,
        "opening.mob_mult": cfg.opening.mob_mult,
        "opening.centre_mult": cfg.opening.centre_mult,
        "opening.pressure_mult": cfg.opening.pressure_mult,
        "opening.bias_scale": cfg.opening.bias_scale if cfg.enable_opening else 0.0,
        "opp_model.prior_strength": cfg.opponent_model.prior_strength,
        "opp_model.decay": cfg.opponent_model.decay,
        "opp_model.temp_base": cfg.opponent_model.temp_base,
        "opp_model.exploration_floor": cfg.opponent_model.exploration_floor,
        "opp_model.blend_weight": cfg.opponent_model.blend_weight if cfg.enable_opponent_model else 0.0,
        "search.negamax_worst_weight_far": cfg.search.negamax_worst_weight_far,
        "search.negamax_screen_depth": cfg.search.negamax_screen_depth,
        "search.tactical_negamax_depth": cfg.search.tactical_negamax_depth,
        "search.negamax_time_share": cfg.search.negamax_time_share,
        "search.adaptive_cutoff_ms": cfg.search.adaptive_cutoff_ms,
        "search.mcts_exploration_c": cfg.search.mcts_exploration_c,
        "search.mcts_rollout_depth": cfg.search.mcts_rollout_depth,
        "search.mcts_sim_multiplier": cfg.search.mcts_sim_multiplier,
        "search.mcts_blend_high": cfg.search.mcts_blend_high,
    }
    return clamp_params(raw)


def params_to_agent_config(
    params: dict[str, float | int],
    *,
    name: str = "challenger_phase9",
    version: str = "phase9-opt",
) -> AgentConfig:
    """Build an immutable ``AgentConfig`` from a clamped parameter dictionary."""
    c = clamp_params(params)
    eval_w = EvalWeights(
        territory=float(c["eval.territory"]),
        reachable=float(c["eval.reachable"]),
        mobility=float(c["eval.mobility"]),
        two_ply_mobility=float(c["eval.two_ply_mobility"]),
        dead_end_penalty=float(c["eval.dead_end_penalty"]),
        bomb_danger_penalty=float(c["eval.bomb_danger_penalty"]),
        escape_route_bonus=float(c["eval.escape_route_bonus"]),
        centre_pickup_bonus=float(c["eval.centre_pickup_bonus"]),
        bomb_hold_bonus=float(c["eval.bomb_hold_bonus"]),
        trap_potential=float(c["eval.trap_potential"]),
        opponent_pressure=float(c["eval.opponent_pressure"]),
        survival_margin=float(c["eval.survival_margin"]),
    )
    bias_scale = float(c["opening.bias_scale"])
    blend_weight = float(c["opp_model.blend_weight"])
    opening = OpeningConfig(
        max_opening_turn=int(c["opening.max_opening_turn"]),
        terr_mult=float(c["opening.terr_mult"]),
        mob_mult=float(c["opening.mob_mult"]),
        centre_mult=float(c["opening.centre_mult"]),
        pressure_mult=float(c["opening.pressure_mult"]),
        bias_scale=bias_scale,
    )
    opp_model = OpponentModelConfig(
        prior_strength=float(c["opp_model.prior_strength"]),
        decay=float(c["opp_model.decay"]),
        temp_base=float(c["opp_model.temp_base"]),
        exploration_floor=float(c["opp_model.exploration_floor"]),
        blend_weight=blend_weight,
    )
    search = SearchTuningConfig(
        negamax_worst_weight_far=float(c["search.negamax_worst_weight_far"]),
        negamax_screen_depth=int(c["search.negamax_screen_depth"]),
        tactical_negamax_depth=int(c["search.tactical_negamax_depth"]),
        negamax_time_share=float(c["search.negamax_time_share"]),
        adaptive_cutoff_ms=float(c["search.adaptive_cutoff_ms"]),
        mcts_exploration_c=float(c["search.mcts_exploration_c"]),
        mcts_rollout_depth=int(c["search.mcts_rollout_depth"]),
        mcts_sim_multiplier=float(c["search.mcts_sim_multiplier"]),
        mcts_blend_high=float(c["search.mcts_blend_high"]),
    )
    return AgentConfig(
        name=name,
        version=version,
        enable_opening=(bias_scale > 0.0),
        enable_opponent_model=(blend_weight > 0.0),
        eval_weights=eval_w,
        opening=opening,
        opponent_model=opp_model,
        search=search,
    )


def sample_random_params(rng: random.Random) -> dict[str, float | int]:
    """Uniformly sample one reproducible valid candidate inside parameter bounds."""
    raw: dict[str, float | int] = {}
    for sp in DEFAULT_PARAM_SPECS:
        if sp.kind == "int":
            raw[sp.name] = rng.randint(int(sp.low), int(sp.high))
        else:
            raw[sp.name] = rng.uniform(sp.low, sp.high)
    return clamp_params(raw)


def perturb_params(
    base: dict[str, float | int],
    rng: random.Random,
    *,
    scale: float = 0.18,
    mutation_prob: float = 0.40,
) -> dict[str, float | int]:
    """Create a Gaussian/discrete neighbor around ``base`` within parameter bounds."""
    out = dict(clamp_params(base))
    mutated = False
    for sp in DEFAULT_PARAM_SPECS:
        if rng.random() > mutation_prob:
            continue
        mutated = True
        span = sp.high - sp.low
        if sp.kind == "int":
            step = rng.choice((-1, 1)) if span <= 4 else rng.randint(-1, 1)
            out[sp.name] = int(out[sp.name]) + step
        else:
            delta = rng.gauss(0.0, scale * span)
            out[sp.name] = float(out[sp.name]) + delta
    if not mutated:
        sp = rng.choice(DEFAULT_PARAM_SPECS)
        span = sp.high - sp.low
        if sp.kind == "int":
            out[sp.name] = int(out[sp.name]) + rng.choice((-1, 1))
        else:
            out[sp.name] = float(out[sp.name]) + rng.gauss(0.0, scale * span)
    return clamp_params(out)


def crossover_params(
    parent_a: dict[str, float | int],
    parent_b: dict[str, float | int],
    rng: random.Random,
) -> dict[str, float | int]:
    """Perform blend/uniform crossover between two valid parameter dictionaries."""
    ca = clamp_params(parent_a)
    cb = clamp_params(parent_b)
    child: dict[str, float | int] = {}
    for sp in DEFAULT_PARAM_SPECS:
        if sp.kind == "int":
            child[sp.name] = ca[sp.name] if rng.random() < 0.5 else cb[sp.name]
        else:
            alpha = rng.uniform(0.2, 0.8) if rng.random() < 0.7 else (1.0 if rng.random() < 0.5 else 0.0)
            child[sp.name] = alpha * float(ca[sp.name]) + (1.0 - alpha) * float(cb[sp.name])
    return clamp_params(child)


def save_agent_config(cfg: AgentConfig, path: str | Path, *, metadata: dict[str, Any] | None = None) -> Path:
    """Save an ``AgentConfig`` + metadata to JSON safely."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": cfg.to_dict(),
        "params": agent_config_to_params(cfg),
        "metadata": metadata or {},
    }
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p


def load_agent_config(path: str | Path) -> AgentConfig:
    """Load an ``AgentConfig`` saved by ``save_agent_config``."""
    p = Path(path)
    payload = json.loads(p.read_text(encoding="utf-8"))
    return AgentConfig.from_dict(payload["config"])
