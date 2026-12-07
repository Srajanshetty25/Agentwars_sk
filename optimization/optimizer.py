"""Reproducible multi-objective evolutionary hyperparameter optimizer for AgentWars."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from engine.config import AgentConfig
from optimization.parameter_space import (
    clamp_params,
    crossover_params,
    default_params_dict,
    params_to_agent_config,
    perturb_params,
    sample_random_params,
)
from tournament.runner import CompetitorSpec, MatchRecord, TournamentConfig, TournamentRunner
from tournament.statistics import (
    PairedComparison,
    bootstrap_confidence_interval,
    compute_decisive_win_rate,
    compute_overall_win_rate,
    compute_score_rate,
    paired_comparison_stats,
    wilson_confidence_interval,
)

CORE_LEAGUE_OPPONENTS: tuple[str, ...] = (
    "greedy",
    "territorial",
    "aggressive",
    "defensive",
    "bomb_focused",
    "random",
)


def default_opponent_specs(
    names: Sequence[str] = CORE_LEAGUE_OPPONENTS,
    *,
    budget_ms: float = 35.0,
) -> tuple[CompetitorSpec, ...]:
    """Build ``CompetitorSpec`` entries for opponent baselines."""
    version_map = {
        "champion_negamax": "phase5-v1",
        "challenger_phase6": "phase6-v1",
        "experimental_rl": "phase7-v1",
    }
    return tuple(
        CompetitorSpec(
            name=n,
            kind=n,
            version=version_map.get(n, "1.0"),
            budget_ms=budget_ms,
        )
        for n in names
    )


@dataclass(frozen=True, slots=True)
class LeagueEvalMetrics:
    """Multi-objective evaluation summary for one agent against a league of opponents."""

    agent_name: str
    matches: int
    wins: int
    draws: int
    losses: int
    overall_wr: float
    decisive_wr: float
    score_rate: float
    wilson_ci_95: tuple[float, float]
    bootstrap_ci_95: tuple[float, float]
    avg_ms: float
    max_ms: float
    timeouts: int
    invalid_actions: int
    avg_turns: float
    avg_territory_adv: float
    per_opponent_wdl: dict[str, tuple[int, int, int]]
    per_opponent_wr: dict[str, float]
    objective_score: float
    match_outcomes: dict[tuple[str, int, str], float] = field(repr=False)
    elapsed_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class CandidateRecord:
    """Full trace of one evaluated candidate across train/val stages."""

    candidate_id: str
    generation: int
    params: dict[str, float | int]
    train_fast: LeagueEvalMetrics
    train_full: LeagueEvalMetrics | None = None
    validation: LeagueEvalMetrics | None = None
    overfit_rejected: bool = False
    overfit_reason: str = ""


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """Complete output of an evolutionary optimization run."""

    best_config: AgentConfig
    best_params: dict[str, float | int]
    best_record: CandidateRecord
    champion_train_fast: LeagueEvalMetrics
    champion_train_full: LeagueEvalMetrics
    champion_validation: LeagueEvalMetrics
    candidates: tuple[CandidateRecord, ...]
    total_matches: int
    elapsed_seconds: float
    paired_val_vs_champion: PairedComparison | None = None


def compute_multi_objective_score(
    *,
    overall_wr: float,
    decisive_wr: float,
    per_opponent_wr: dict[str, float],
    avg_ms: float,
    max_ms: float,
    timeouts: int,
    invalid_actions: int,
    budget_ms: float,
) -> float:
    """Combine win rate, worst-style robustness, strong-bot performance, and latency safety."""
    if timeouts > 0 or invalid_actions > 0:
        return -5000.0 - 1000.0 * (timeouts + invalid_actions)

    style_wrs = [wr for name, wr in per_opponent_wr.items() if name in CORE_LEAGUE_OPPONENTS]
    min_style_wr = min(style_wrs) if style_wrs else overall_wr

    # Penalize falling below 50% vs any baseline archetype to avoid brittle specialization
    weakness_penalty = sum(max(0.0, 50.0 - wr) * 0.40 for wr in style_wrs)
    strong_pair_bonus = 0.12 * (
        per_opponent_wr.get("greedy", overall_wr)
        + per_opponent_wr.get("territorial", overall_wr)
    )

    # Soft budget adherence penalty + safety margin well under 3000ms
    avg_over = max(0.0, avg_ms - max(budget_ms * 0.90, 5.0))
    max_over = max(0.0, max_ms - max(budget_ms * 2.5, 250.0))
    hard_tail = 500.0 if max_ms > 2200.0 else 0.0
    latency_penalty = avg_over * 0.45 + max_over * 0.05 + hard_tail

    return (
        overall_wr
        + 0.12 * decisive_wr
        + 0.25 * min_style_wr
        + strong_pair_bonus
        - weakness_penalty
        - latency_penalty
    )


def evaluate_spec_against_opponents(
    spec: CompetitorSpec,
    opponents: Sequence[CompetitorSpec],
    *,
    seeds: tuple[int, ...],
    budget_ms: float,
    paired_mirrored_seats: bool = True,
    timeout_threshold_ms: float = 2900.0,
    runner: TournamentRunner | None = None,
) -> LeagueEvalMetrics:
    """Evaluate one agent spec directly against ``opponents`` on paired deterministic seeds."""
    t0 = time.perf_counter()
    trn = runner if runner is not None else TournamentRunner()
    cfg = TournamentConfig(
        seeds=seeds,
        paired_mirrored_seats=paired_mirrored_seats,
        turn_budget_ms=budget_ms,
        timeout_threshold_ms=timeout_threshold_ms,
    )

    wins = 0
    draws = 0
    losses = 0
    win_flags: list[float] = []
    turns_list: list[int] = []
    terr_list: list[float] = []
    avg_ms_list: list[float] = []
    max_ms = 0.0
    timeouts = 0
    strikes = 0
    per_opp_wdl: dict[str, list[int]] = {o.name: [0, 0, 0] for o in opponents}
    match_outcomes: dict[tuple[str, int, str], float] = {}

    for opp in opponents:
        for seed in seeds:
            seat_pairs = [("A", spec, opp), ("B", opp, spec)] if paired_mirrored_seats else [("A", spec, opp)]
            for seat_tag, sa, sb in seat_pairs:
                rec: MatchRecord = trn._run_one_match(
                    match_id=f"{spec.name}_vs_{opp.name}_s{seed}_{seat_tag}",
                    seed=seed,
                    spec_a=sa,
                    spec_b=sb,
                    config=cfg,
                )
                if rec.failed:
                    losses += 1
                    win_flags.append(0.0)
                    per_opp_wdl[opp.name][2] += 1
                    match_outcomes[(opp.name, seed, seat_tag)] = 0.0
                    continue

                is_a = (sa is spec)
                my_avg = rec.avg_ms_a if is_a else rec.avg_ms_b
                my_max = rec.max_ms_a if is_a else rec.max_ms_b
                my_to = rec.timeouts_a if is_a else rec.timeouts_b
                my_strk = rec.strikes_a if is_a else rec.strikes_b
                my_terr = rec.terr_adv_a if is_a else rec.terr_adv_b

                turns_list.append(rec.turns)
                terr_list.append(my_terr)
                avg_ms_list.append(my_avg)
                max_ms = max(max_ms, my_max)
                timeouts += my_to
                strikes += my_strk

                if rec.winner_name is None:
                    draws += 1
                    w_flag = 0.0
                    per_opp_wdl[opp.name][1] += 1
                elif rec.winner_name == spec.name:
                    wins += 1
                    w_flag = 1.0
                    per_opp_wdl[opp.name][0] += 1
                else:
                    losses += 1
                    w_flag = 0.0
                    per_opp_wdl[opp.name][2] += 1
                win_flags.append(w_flag)
                match_outcomes[(opp.name, seed, seat_tag)] = w_flag

    tot = wins + draws + losses
    overall_wr = compute_overall_win_rate(wins, tot)
    decisive_wr = compute_decisive_win_rate(wins, losses)
    score_rt = compute_score_rate(wins, draws, tot)
    w_ci = wilson_confidence_interval(wins, tot)
    b_ci = bootstrap_confidence_interval([wf * 100.0 for wf in win_flags], seed=42)
    per_opp_wr = {
        name: compute_overall_win_rate(wdl[0], sum(wdl))
        for name, wdl in per_opp_wdl.items()
    }
    avg_ms = sum(avg_ms_list) / max(1, len(avg_ms_list))
    obj = compute_multi_objective_score(
        overall_wr=overall_wr,
        decisive_wr=decisive_wr,
        per_opponent_wr=per_opp_wr,
        avg_ms=avg_ms,
        max_ms=max_ms,
        timeouts=timeouts,
        invalid_actions=strikes,
        budget_ms=budget_ms,
    )

    return LeagueEvalMetrics(
        agent_name=spec.name,
        matches=tot,
        wins=wins,
        draws=draws,
        losses=losses,
        overall_wr=overall_wr,
        decisive_wr=decisive_wr,
        score_rate=score_rt,
        wilson_ci_95=w_ci,
        bootstrap_ci_95=b_ci,
        avg_ms=avg_ms,
        max_ms=max_ms,
        timeouts=timeouts,
        invalid_actions=strikes,
        avg_turns=sum(turns_list) / max(1, len(turns_list)),
        avg_territory_adv=sum(terr_list) / max(1, len(terr_list)),
        per_opponent_wdl={k: (v[0], v[1], v[2]) for k, v in per_opp_wdl.items()},
        per_opponent_wr=per_opp_wr,
        objective_score=obj,
        match_outcomes=match_outcomes,
        elapsed_seconds=time.perf_counter() - t0,
    )


def paired_eval_metrics_comparison(
    cand: LeagueEvalMetrics,
    champ: LeagueEvalMetrics,
    *,
    exclude_opponents: tuple[str, ...] = ("champion_negamax",),
) -> PairedComparison:
    """Compute paired statistical comparison on shared ``(opponent, seed, seat)`` keys."""
    keys = sorted(
        k
        for k in (set(cand.match_outcomes.keys()) & set(champ.match_outcomes.keys()))
        if k[0] not in exclude_opponents
    )
    scores_a = [cand.match_outcomes[k] for k in keys]
    scores_b = [champ.match_outcomes[k] for k in keys]
    return paired_comparison_stats(cand.agent_name, champ.agent_name, scores_a, scores_b)


def _domain_informed_priors() -> list[dict[str, float | int]]:
    """Build structured starting configurations spanning Champion, Challenger, and tactical hypotheses."""
    base = default_params_dict()

    # 1. Phase 6 baseline
    p6 = dict(base)

    # 2. Hybrid-Champion prior: Phase 5 Negamax+MCTS schedule with mild opening + conservative opp model
    hyb_champ = dict(base)
    hyb_champ["opening.bias_scale"] = 0.15
    hyb_champ["opening.max_opening_turn"] = 4
    hyb_champ["opp_model.blend_weight"] = 0.35
    hyb_champ["opp_model.temp_base"] = 2.0
    hyb_champ["opp_model.exploration_floor"] = 0.12
    hyb_champ["search.adaptive_cutoff_ms"] = 20.0  # Use Negamax+MCTS at 30-50ms like Champion

    # 3. Territory-dominant searcher (aimed at beating Territorial & Greedy)
    terr_dom = dict(hyb_champ)
    terr_dom["eval.territory"] = 14.5
    terr_dom["eval.reachable"] = 5.0
    terr_dom["eval.two_ply_mobility"] = 1.4
    terr_dom["eval.dead_end_penalty"] = 24.0
    terr_dom["eval.escape_route_bonus"] = 8.0
    terr_dom["eval.trap_potential"] = 22.0
    terr_dom["opening.terr_mult"] = 1.35
    terr_dom["opening.bias_scale"] = 0.22
    terr_dom["search.negamax_worst_weight_far"] = 0.60

    # 4. Safe Tactical Trapper (balanced bomb control + high survival)
    trapper = dict(hyb_champ)
    trapper["eval.territory"] = 12.0
    trapper["eval.mobility"] = 5.2
    trapper["eval.centre_pickup_bonus"] = 20.0
    trapper["eval.bomb_hold_bonus"] = 38.0
    trapper["eval.trap_potential"] = 26.0
    trapper["eval.bomb_danger_penalty"] = 210.0
    trapper["opening.centre_mult"] = 1.35
    trapper["opp_model.blend_weight"] = 0.55

    # 5. Deep Adaptive Negamax (depth-focused tactical search)
    deep_nm = dict(base)
    deep_nm["eval.territory"] = 13.0
    deep_nm["eval.reachable"] = 4.5
    deep_nm["eval.two_ply_mobility"] = 1.2
    deep_nm["opening.bias_scale"] = 0.18
    deep_nm["opp_model.blend_weight"] = 0.45
    deep_nm["search.adaptive_cutoff_ms"] = 85.0
    deep_nm["search.negamax_worst_weight_far"] = 0.50

    return [clamp_params(p) for p in (hyb_champ, terr_dom, trapper, deep_nm, p6)]


def _params_signature(params: dict[str, float | int]) -> tuple[tuple[str, float | int], ...]:
    return tuple(sorted(params.items()))


class EvolutionaryOptimizer:
    """Reproducible evolutionary + local perturbation optimizer with train/validation overfit defense."""

    def __init__(self, *, seed: int = 2029) -> None:
        self.rng = random.Random(seed)

    def optimize(
        self,
        *,
        train_seeds_fast: tuple[int, ...],
        train_seeds_full: tuple[int, ...],
        val_seeds: tuple[int, ...],
        opponents_train: tuple[CompetitorSpec, ...],
        opponents_val: tuple[CompetitorSpec, ...],
        population_size: int = 8,
        generations: int = 3,
        elite_k: int = 3,
        top_k_full_train: int = 5,
        top_k_validation: int = 3,
        budget_ms_train: float = 28.0,
        budget_ms_val: float = 35.0,
    ) -> OptimizationResult:
        """Execute multi-generation evolutionary search with separate train/validation evaluation."""
        t_start = time.perf_counter()
        runner = TournamentRunner()
        champion_spec = CompetitorSpec("champion_negamax", "champion_negamax", "phase5-v1", budget_ms=budget_ms_train)
        champion_val_spec = CompetitorSpec("champion_negamax", "champion_negamax", "phase5-v1", budget_ms=budget_ms_val)

        champ_tf = evaluate_spec_against_opponents(
            champion_spec, opponents_train, seeds=train_seeds_fast, budget_ms=budget_ms_train, runner=runner
        )
        champ_full = evaluate_spec_against_opponents(
            champion_spec, opponents_train, seeds=train_seeds_full, budget_ms=budget_ms_train, runner=runner
        )
        champ_val = evaluate_spec_against_opponents(
            champion_val_spec, opponents_val, seeds=val_seeds, budget_ms=budget_ms_val, runner=runner
        )
        total_matches = champ_tf.matches + champ_full.matches + champ_val.matches

        # Initial generation: domain priors + reproducible random exploration
        priors = _domain_informed_priors()
        initial_pop: list[dict[str, float | int]] = list(priors[:population_size])
        while len(initial_pop) < population_size:
            initial_pop.append(sample_random_params(self.rng))

        seen: set[tuple[tuple[str, float | int], ...]] = set()
        records_by_sig: dict[tuple[tuple[str, float | int], ...], CandidateRecord] = {}
        all_records: list[CandidateRecord] = []

        def _eval_fast(params: dict[str, float | int], gen: int, idx: int) -> CandidateRecord | None:
            sig = _params_signature(params)
            if sig in seen:
                return None
            seen.add(sig)
            cid = f"cand_g{gen}_i{idx}"
            cfg = params_to_agent_config(params, name=cid, version=f"phase9-g{gen}")
            spec = CompetitorSpec(cid, "configured", cfg.version, budget_ms=budget_ms_train, agent_config=cfg)
            m = evaluate_spec_against_opponents(
                spec, opponents_train, seeds=train_seeds_fast, budget_ms=budget_ms_train, runner=runner
            )
            rec = CandidateRecord(candidate_id=cid, generation=gen, params=params, train_fast=m)
            records_by_sig[sig] = rec
            all_records.append(rec)
            return rec

        pop_recs: list[CandidateRecord] = []
        for idx, p in enumerate(initial_pop):
            r = _eval_fast(p, 0, idx)
            if r is not None:
                pop_recs.append(r)
                total_matches += r.train_fast.matches

        # Evolutionary generations
        for gen in range(1, max(1, generations)):
            pop_recs.sort(key=lambda r: r.train_fast.objective_score, reverse=True)
            elites = pop_recs[: max(1, min(elite_k, len(pop_recs)))]
            next_params: list[dict[str, float | int]] = []
            mut_scale = max(0.08, 0.22 - 0.05 * (gen - 1))

            while len(next_params) + len(elites) < population_size:
                if len(elites) >= 2 and self.rng.random() < 0.60:
                    pa = self.rng.choice(elites).params
                    pb = self.rng.choice(elites).params
                    child = perturb_params(crossover_params(pa, pb, self.rng), self.rng, scale=mut_scale)
                elif self.rng.random() < 0.80:
                    pa = self.rng.choice(elites).params
                    child = perturb_params(pa, self.rng, scale=mut_scale)
                else:
                    child = sample_random_params(self.rng)
                if _params_signature(child) not in seen:
                    next_params.append(child)

            new_recs: list[CandidateRecord] = list(elites)
            for idx, p in enumerate(next_params):
                r = _eval_fast(p, gen, idx)
                if r is not None:
                    new_recs.append(r)
                    total_matches += r.train_fast.matches
            pop_recs = new_recs

        # Full multi-seed training evaluation on top distinct candidates
        ranked_fast = sorted(all_records, key=lambda r: r.train_fast.objective_score, reverse=True)
        promoted_full: list[CandidateRecord] = []
        for rec in ranked_fast[: max(1, min(top_k_full_train, len(ranked_fast)))]:
            cfg = params_to_agent_config(rec.params, name=rec.candidate_id, version=f"phase9-g{rec.generation}")
            spec = CompetitorSpec(rec.candidate_id, "configured", cfg.version, budget_ms=budget_ms_train, agent_config=cfg)
            m_full = evaluate_spec_against_opponents(
                spec, opponents_train, seeds=train_seeds_full, budget_ms=budget_ms_train, runner=runner
            )
            total_matches += m_full.matches
            updated = CandidateRecord(
                candidate_id=rec.candidate_id,
                generation=rec.generation,
                params=rec.params,
                train_fast=rec.train_fast,
                train_full=m_full,
            )
            promoted_full.append(updated)

        # Replace records cleanly in summary list
        promoted_map = {r.candidate_id: r for r in promoted_full}
        ranked_full = sorted(
            promoted_full,
            key=lambda r: r.train_full.objective_score if r.train_full else -1e9,
            reverse=True,
        )

        # Validation stage on disjoint seeds + overfit screening
        validated: list[CandidateRecord] = []
        champ_shift = champ_full.overall_wr - champ_val.overall_wr
        for rec in ranked_full[: max(1, min(top_k_validation, len(ranked_full)))]:
            cfg = params_to_agent_config(rec.params, name=rec.candidate_id, version=f"phase9-g{rec.generation}")
            spec = CompetitorSpec(rec.candidate_id, "configured", cfg.version, budget_ms=budget_ms_val, agent_config=cfg)
            m_val = evaluate_spec_against_opponents(
                spec, opponents_val, seeds=val_seeds, budget_ms=budget_ms_val, runner=runner
            )
            total_matches += m_val.matches

            tr_wr = rec.train_full.overall_wr if rec.train_full is not None else rec.train_fast.overall_wr
            drop = tr_wr - m_val.overall_wr
            overfit = False
            reason = ""
            if m_val.timeouts > 0 or m_val.invalid_actions > 0:
                overfit = True
                reason = f"Safety violation in validation (timeouts={m_val.timeouts}, strikes={m_val.invalid_actions})"
            elif drop > max(12.0, champ_shift + 8.0) and m_val.overall_wr < champ_val.overall_wr + 1.0:
                overfit = True
                reason = (
                    f"Overfit drop: train={tr_wr:.1f}% -> val={m_val.overall_wr:.1f}% "
                    f"(drop={drop:.1f}%, Champion val={champ_val.overall_wr:.1f}%)"
                )

            val_rec = CandidateRecord(
                candidate_id=rec.candidate_id,
                generation=rec.generation,
                params=rec.params,
                train_fast=rec.train_fast,
                train_full=rec.train_full,
                validation=m_val,
                overfit_rejected=overfit,
                overfit_reason=reason,
            )
            validated.append(val_rec)
            promoted_map[rec.candidate_id] = val_rec

        final_all = tuple(promoted_map.get(r.candidate_id, r) for r in all_records)

        non_overfit = [r for r in validated if not r.overfit_rejected and r.validation is not None]
        pool = non_overfit if non_overfit else validated
        best_rec = max(pool, key=lambda r: r.validation.objective_score if r.validation else -1e9)
        best_cfg = params_to_agent_config(best_rec.params, name="challenger_phase9", version="phase9-opt")
        paired_val = (
            paired_eval_metrics_comparison(best_rec.validation, champ_val)
            if best_rec.validation is not None
            else None
        )

        return OptimizationResult(
            best_config=best_cfg,
            best_params=best_rec.params,
            best_record=best_rec,
            champion_train_fast=champ_tf,
            champion_train_full=champ_full,
            champion_validation=champ_val,
            candidates=final_all,
            total_matches=total_matches,
            elapsed_seconds=time.perf_counter() - t_start,
            paired_val_vs_champion=paired_val,
        )
