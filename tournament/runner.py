"""Automated Multi-Seed Round-Robin Tournament Runner & Promotion Gate."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from engine.evaluation import evaluate_tracker_state
from simulator.match_state import MatchStateTracker
from simulator.sim import GameSimulator, SimConfig
from training.rl_agent import LinearRLAgent, RLCheckpoint
from training.self_play import LeaguePolicy
from tournament.statistics import (
    AgentStatistics,
    PairedComparison,
    ScoringConfig,
    bootstrap_confidence_interval,
    compute_decisive_win_rate,
    compute_elo_ratings,
    compute_overall_win_rate,
    compute_score_rate,
    paired_comparison_stats,
    wilson_confidence_interval,
)

DEFAULT_RL_CHECKPOINT_PATH = Path("training/checkpoints/best_rl_checkpoint.json")


@dataclass(frozen=True, slots=True)
class CompetitorSpec:
    """Definition of one tournament competitor."""

    name: str
    kind: str
    version: str = "1.0"
    budget_ms: float | None = None
    rl_checkpoint_path: str | None = None
    agent_config: Any = None


def default_nine_competitors(
    *,
    budget_ms: float = 35.0,
    rl_checkpoint_path: str | None = None,
) -> tuple[CompetitorSpec, ...]:
    """Return the standard 9-agent AgentWars tournament roster."""
    ckpt = rl_checkpoint_path or (
        str(DEFAULT_RL_CHECKPOINT_PATH) if DEFAULT_RL_CHECKPOINT_PATH.exists() else None
    )
    return (
        CompetitorSpec("random", "random", "1.0", budget_ms=budget_ms),
        CompetitorSpec("greedy", "greedy", "1.0", budget_ms=budget_ms),
        CompetitorSpec("aggressive", "aggressive", "1.0", budget_ms=budget_ms),
        CompetitorSpec("defensive", "defensive", "1.0", budget_ms=budget_ms),
        CompetitorSpec("bomb_focused", "bomb_focused", "1.0", budget_ms=budget_ms),
        CompetitorSpec("territorial", "territorial", "1.0", budget_ms=budget_ms),
        CompetitorSpec("champion_negamax", "champion_negamax", "phase5-v1", budget_ms=budget_ms),
        CompetitorSpec("challenger_phase6", "challenger_phase6", "phase6-v1", budget_ms=budget_ms),
        CompetitorSpec("experimental_rl", "experimental_rl", "phase7-v1", budget_ms=budget_ms, rl_checkpoint_path=ckpt),
    )


@dataclass(frozen=True, slots=True)
class TournamentConfig:
    """Configuration for reproducible multi-seed tournaments."""

    seeds: tuple[int, ...] = (710001, 710002, 710003, 710004)
    paired_mirrored_seats: bool = True  # Run both (A vs B) and (B vs A) per seed
    alternate_seats: bool = True  # Used when paired_mirrored_seats=False
    turn_budget_ms: float = 35.0
    timeout_threshold_ms: float = 2900.0
    destroy_obstacles: bool = False  # Unverified flag kept explicit
    num_obstacles: int | None = None
    bomb_spawn_turn: int | None = None
    scoring: ScoringConfig = ScoringConfig()


@dataclass(frozen=True, slots=True)
class MatchRecord:
    """Complete record of one completed or failed tournament match."""

    match_id: str
    seed: int
    agent_a: str
    agent_b: str
    winner_name: str | None
    reason: str
    turns: int
    terr_adv_a: float
    terr_adv_b: float
    avg_ms_a: float
    max_ms_a: float
    avg_ms_b: float
    max_ms_b: float
    timeouts_a: int
    timeouts_b: int
    strikes_a: int
    strikes_b: int
    failed: bool = False
    error: str | None = None


@dataclass(frozen=True, slots=True)
class PromotionDecision:
    """Result of evaluating Challenger against Champion under strict promotion criteria."""

    approved: bool
    champion_name: str
    challenger_name: str
    champion_version: str
    challenger_version: str
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]


@dataclass(slots=True)
class TournamentResult:
    """Aggregated outputs of a round-robin tournament."""

    config: TournamentConfig
    competitors: tuple[CompetitorSpec, ...]
    matches: list[MatchRecord]
    failed_matches: int
    agent_stats: dict[str, AgentStatistics]
    pairwise_wdl: dict[tuple[str, str], tuple[int, int, int]]
    seed_win_rates: dict[int, dict[str, float]]
    elapsed_seconds: float
    warnings: list[str] = field(default_factory=list)


class _ObservedLeaguePolicy(LeaguePolicy):
    """Extends ``LeaguePolicy`` to capture per-turn territory advantage cleanly."""

    def __init__(self, *args: Any, timeout_threshold_ms: float = 2900.0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.timeout_threshold_ms = timeout_threshold_ms
        self.terr_advs: list[int] = []
        self.hard_timeouts: int = 0

    def on_start(self, start: Any) -> None:
        super().on_start(start)
        self.terr_advs = []
        self.hard_timeouts = 0

    def __call__(self, obs: Any) -> Any:
        act = super().__call__(obs)
        if self.times_ms and self.times_ms[-1] >= self.timeout_threshold_ms:
            self.hard_timeouts += 1
        if self.tracker is not None:
            ev = evaluate_tracker_state(
                self.tracker, has_bomb_my=bool(obs.has_bomb), pickup_active=bool(obs.pickup)
            )
            self.terr_advs.append(ev.voronoi.territory_advantage)
        return act


class TournamentRunner:
    """Executes deterministic multi-seed round-robin tournaments."""

    def __init__(self) -> None:
        self._rl_cache: dict[str, LinearRLAgent] = {}

    def _get_rl_agent(self, spec: CompetitorSpec) -> LinearRLAgent:
        key = spec.rl_checkpoint_path or "__default_prior__"
        if key not in self._rl_cache:
            if spec.rl_checkpoint_path and Path(spec.rl_checkpoint_path).exists():
                ckpt = RLCheckpoint.load(spec.rl_checkpoint_path)
                self._rl_cache[key] = LinearRLAgent.from_checkpoint(ckpt)
            else:
                self._rl_cache[key] = LinearRLAgent(seed=42)
        return self._rl_cache[key]

    def _make_policy(
        self,
        spec: CompetitorSpec,
        *,
        seed: int,
        config: TournamentConfig,
    ) -> _ObservedLeaguePolicy:
        budget = spec.budget_ms if spec.budget_ms is not None else config.turn_budget_ms
        rl_agent = self._get_rl_agent(spec) if spec.kind == "experimental_rl" else None
        return _ObservedLeaguePolicy(
            spec.kind,
            seed=seed,
            budget_ms=budget,
            rl_agent=rl_agent,
            epsilon=0.0,
            collect_trace=False,
            agent_config=spec.agent_config,
            timeout_threshold_ms=config.timeout_threshold_ms,
        )

    def _run_one_match(
        self,
        *,
        match_id: str,
        seed: int,
        spec_a: CompetitorSpec,
        spec_b: CompetitorSpec,
        config: TournamentConfig,
    ) -> MatchRecord:
        try:
            p_a = self._make_policy(spec_a, seed=seed + 1, config=config)
            p_b = self._make_policy(spec_b, seed=seed + 2, config=config)
            sim_cfg = SimConfig(
                seed=seed,
                num_obstacles=config.num_obstacles,
                bomb_spawn_turn=config.bomb_spawn_turn,
                destroy_obstacles=config.destroy_obstacles,
            )
            res = GameSimulator.run_match(
                p_a, p_b, sim_cfg, on_start_a=p_a.on_start, on_start_b=p_b.on_start
            )
            winner_name: str | None = None
            if res.winner == "A":
                winner_name = spec_a.name
            elif res.winner == "B":
                winner_name = spec_b.name

            return MatchRecord(
                match_id=match_id,
                seed=seed,
                agent_a=spec_a.name,
                agent_b=spec_b.name,
                winner_name=winner_name,
                reason=res.reason,
                turns=res.turns,
                terr_adv_a=sum(p_a.terr_advs) / max(1, len(p_a.terr_advs)),
                terr_adv_b=sum(p_b.terr_advs) / max(1, len(p_b.terr_advs)),
                avg_ms_a=sum(p_a.times_ms) / max(1, len(p_a.times_ms)),
                max_ms_a=max(p_a.times_ms) if p_a.times_ms else 0.0,
                avg_ms_b=sum(p_b.times_ms) / max(1, len(p_b.times_ms)),
                max_ms_b=max(p_b.times_ms) if p_b.times_ms else 0.0,
                timeouts_a=p_a.hard_timeouts,
                timeouts_b=p_b.hard_timeouts,
                strikes_a=res.final_state.strikes_a,
                strikes_b=res.final_state.strikes_b,
                failed=False,
                error=None,
            )
        except Exception as exc:
            return MatchRecord(
                match_id=match_id,
                seed=seed,
                agent_a=spec_a.name,
                agent_b=spec_b.name,
                winner_name=None,
                reason="match_error",
                turns=0,
                terr_adv_a=0.0,
                terr_adv_b=0.0,
                avg_ms_a=0.0,
                max_ms_a=0.0,
                avg_ms_b=0.0,
                max_ms_b=0.0,
                timeouts_a=0,
                timeouts_b=0,
                strikes_a=0,
                strikes_b=0,
                failed=True,
                error=repr(exc),
            )

    def run_round_robin(
        self,
        competitors: Sequence[CompetitorSpec],
        config: TournamentConfig | None = None,
    ) -> TournamentResult:
        """Execute a complete reproducible round-robin tournament."""
        t0 = time.perf_counter()
        cfg = config if config is not None else TournamentConfig()
        specs = tuple(competitors)
        names = [s.name for s in specs]
        version_by_name = {s.name: s.version for s in specs}

        # Preload RL models once
        for s in specs:
            if s.kind == "experimental_rl":
                self._get_rl_agent(s)

        matches: list[MatchRecord] = []
        pairwise: dict[tuple[str, str], list[int]] = {}
        for a in names:
            for b in names:
                if a != b:
                    pairwise[(a, b)] = [0, 0, 0]

        for i in range(len(specs)):
            for j in range(i + 1, len(specs)):
                sa = specs[i]
                sb = specs[j]
                for s_idx, seed in enumerate(cfg.seeds):
                    if cfg.paired_mirrored_seats:
                        rec1 = self._run_one_match(
                            match_id=f"{sa.name}_vs_{sb.name}_s{seed}_AB",
                            seed=seed,
                            spec_a=sa,
                            spec_b=sb,
                            config=cfg,
                        )
                        rec2 = self._run_one_match(
                            match_id=f"{sb.name}_vs_{sa.name}_s{seed}_BA",
                            seed=seed,
                            spec_a=sb,
                            spec_b=sa,
                            config=cfg,
                        )
                        matches.extend((rec1, rec2))
                    else:
                        first, second = (sa, sb) if (not cfg.alternate_seats or s_idx % 2 == 0) else (sb, sa)
                        rec = self._run_one_match(
                            match_id=f"{first.name}_vs_{second.name}_s{seed}",
                            seed=seed,
                            spec_a=first,
                            spec_b=second,
                            config=cfg,
                        )
                        matches.append(rec)

        # Aggregate statistics cleanly
        elo_outcomes: list[tuple[str, str, float]] = []
        per_agent_wins: dict[str, list[float]] = {n: [] for n in names}
        per_agent_turns: dict[str, list[int]] = {n: [] for n in names}
        per_agent_terr: dict[str, list[float]] = {n: [] for n in names}
        per_agent_avg_ms: dict[str, list[float]] = {n: [] for n in names}
        per_agent_max_ms: dict[str, float] = {n: 0.0 for n in names}
        per_agent_to: dict[str, int] = {n: 0 for n in names}
        per_agent_strk: dict[str, int] = {n: 0 for n in names}
        per_agent_wdl: dict[str, list[int]] = {n: [0, 0, 0] for n in names}
        seed_wins: dict[int, dict[str, list[float]]] = {s: {n: [] for n in names} for s in cfg.seeds}
        failed_count = 0
        warnings: list[str] = []

        for rec in matches:
            if rec.failed:
                failed_count += 1
                warnings.append(f"Match {rec.match_id} failed: {rec.error}")
                continue

            a, b = rec.agent_a, rec.agent_b
            if rec.winner_name is None:
                sa_score, sb_score = 0.5, 0.5
                wa_flag, wb_flag = 0.0, 0.0
                per_agent_wdl[a][1] += 1
                per_agent_wdl[b][1] += 1
                pairwise[(a, b)][1] += 1
                pairwise[(b, a)][1] += 1
            elif rec.winner_name == a:
                sa_score, sb_score = 1.0, 0.0
                wa_flag, wb_flag = 1.0, 0.0
                per_agent_wdl[a][0] += 1
                per_agent_wdl[b][2] += 1
                pairwise[(a, b)][0] += 1
                pairwise[(b, a)][2] += 1
            else:
                sa_score, sb_score = 0.0, 1.0
                wa_flag, wb_flag = 0.0, 1.0
                per_agent_wdl[a][2] += 1
                per_agent_wdl[b][0] += 1
                pairwise[(a, b)][2] += 1
                pairwise[(b, a)][0] += 1

            elo_outcomes.append((a, b, sa_score))
            per_agent_wins[a].append(wa_flag)
            per_agent_wins[b].append(wb_flag)
            seed_wins.setdefault(rec.seed, {n: [] for n in names})
            seed_wins[rec.seed][a].append(wa_flag)
            seed_wins[rec.seed][b].append(wb_flag)

            per_agent_turns[a].append(rec.turns)
            per_agent_turns[b].append(rec.turns)
            per_agent_terr[a].append(rec.terr_adv_a)
            per_agent_terr[b].append(rec.terr_adv_b)
            per_agent_avg_ms[a].append(rec.avg_ms_a)
            per_agent_avg_ms[b].append(rec.avg_ms_b)
            per_agent_max_ms[a] = max(per_agent_max_ms[a], rec.max_ms_a)
            per_agent_max_ms[b] = max(per_agent_max_ms[b], rec.max_ms_b)
            per_agent_to[a] += rec.timeouts_a
            per_agent_to[b] += rec.timeouts_b
            per_agent_strk[a] += rec.strikes_a
            per_agent_strk[b] += rec.strikes_b

        elos = compute_elo_ratings(elo_outcomes, agent_names=names)
        stats_map: dict[str, AgentStatistics] = {}
        for n in names:
            w, d, l = per_agent_wdl[n]
            tot = w + d + l
            pts = w * cfg.scoring.win_points + d * cfg.scoring.draw_points + l * cfg.scoring.loss_points
            max_pts = tot * cfg.scoring.win_points
            overall_wr = compute_overall_win_rate(w, tot)
            decisive_wr = compute_decisive_win_rate(w, l)
            strict_wr = overall_wr
            score_rt = compute_score_rate(w, d, tot)
            wilson = wilson_confidence_interval(w, tot)
            boot = bootstrap_confidence_interval([win * 100.0 for win in per_agent_wins[n]], seed=42)
            stats_map[n] = AgentStatistics(
                name=n,
                version=version_by_name[n],
                matches=tot,
                wins=w,
                draws=d,
                losses=l,
                overall_win_rate=overall_wr,
                decisive_win_rate=decisive_wr,
                strict_win_rate=strict_wr,
                draw_rate=d / max(1, tot) * 100.0,
                loss_rate=l / max(1, tot) * 100.0,
                points=pts,
                points_pct=(pts / max(1e-9, max_pts) * 100.0) if tot > 0 else 0.0,
                wilson_ci_95=wilson,
                bootstrap_ci_95=boot,
                elo=elos[n],
                avg_turns=sum(per_agent_turns[n]) / max(1, len(per_agent_turns[n])),
                avg_territory_adv=sum(per_agent_terr[n]) / max(1, len(per_agent_terr[n])),
                avg_ms=sum(per_agent_avg_ms[n]) / max(1, len(per_agent_avg_ms[n])),
                max_ms=per_agent_max_ms[n],
                timeouts=per_agent_to[n],
                invalid_actions=per_agent_strk[n],
                score_rate=score_rt,
            )
            if per_agent_to[n] > 0:
                warnings.append(f"Agent {n} incurred {per_agent_to[n]} timeout(s)")
            if per_agent_strk[n] > 0:
                warnings.append(f"Agent {n} incurred {per_agent_strk[n]} invalid-action strike(s)")

        seed_wr_map: dict[int, dict[str, float]] = {}
        for seed, mp in seed_wins.items():
            seed_wr_map[seed] = {
                n: (sum(vals) / max(1, len(vals)) * 100.0) for n, vals in mp.items()
            }

        return TournamentResult(
            config=cfg,
            competitors=specs,
            matches=matches,
            failed_matches=failed_count,
            agent_stats=stats_map,
            pairwise_wdl={k: tuple(v) for k, v in pairwise.items()},  # type: ignore[misc]
            seed_win_rates=seed_wr_map,
            elapsed_seconds=time.perf_counter() - t0,
            warnings=warnings,
        )

    @staticmethod
    def paired_scores_for_agents(
        result: TournamentResult,
        agent_a: str,
        agent_b: str,
        *,
        use_win_only: bool = True,
    ) -> PairedComparison:
        """Compute paired comparison between ``agent_a`` and ``agent_b`` across shared opponents/seeds."""
        by_key_a: dict[tuple[str, int, str], float] = {}
        by_key_b: dict[tuple[str, int, str], float] = {}

        for rec in result.matches:
            if rec.failed:
                continue
            for target_name, map_target in ((agent_a, by_key_a), (agent_b, by_key_b)):
                if rec.agent_a == target_name and rec.agent_b not in (agent_a, agent_b):
                    if use_win_only:
                        sc = 1.0 if rec.winner_name == target_name else 0.0
                    else:
                        sc = 0.5 if rec.winner_name is None else (1.0 if rec.winner_name == target_name else 0.0)
                    map_target[(rec.agent_b, rec.seed, "A")] = sc
                elif rec.agent_b == target_name and rec.agent_a not in (agent_a, agent_b):
                    if use_win_only:
                        sc = 1.0 if rec.winner_name == target_name else 0.0
                    else:
                        sc = 0.5 if rec.winner_name is None else (1.0 if rec.winner_name == target_name else 0.0)
                    map_target[(rec.agent_a, rec.seed, "B")] = sc

        common_keys = sorted(set(by_key_a.keys()) & set(by_key_b.keys()))
        scores_a = [by_key_a[k] for k in common_keys]
        scores_b = [by_key_b[k] for k in common_keys]
        return paired_comparison_stats(agent_a, agent_b, scores_a, scores_b)

    @staticmethod
    def evaluate_promotion_gate(
        champion_name: str,
        challenger_name: str,
        result: TournamentResult,
        *,
        min_win_rate_gain: float = 2.0,
        max_allowed_ms: float = 2500.0,
    ) -> PromotionDecision:
        """Apply strict multi-seed, style-coverage, safety, and statistical promotion gate."""
        ch_stat = result.agent_stats[champion_name]
        cl_stat = result.agent_stats[challenger_name]
        paired = TournamentRunner.paired_scores_for_agents(result, challenger_name, champion_name)

        reasons: list[str] = []
        warnings: list[str] = []
        approved = True

        # 1. Multi-seed overall win-rate improvement + statistical evidence
        wr_diff = cl_stat.overall_win_rate - ch_stat.overall_win_rate
        if wr_diff < min_win_rate_gain:
            approved = False
            reasons.append(
                f"Overall win-rate gain {wr_diff:+.2f}% is below threshold +{min_win_rate_gain:.1f}% "
                f"(Challenger {cl_stat.overall_win_rate:.1f}% vs Champion {ch_stat.overall_win_rate:.1f}%)"
            )
        if not paired.statistically_significant or paired.mean_diff_pct <= 0.0:
            approved = False
            reasons.append(
                f"Paired comparison not statistically significant (mean diff {paired.mean_diff_pct:+.2f}%, "
                f"95% CI [{paired.bootstrap_ci_95[0]:+.2f}%, {paired.bootstrap_ci_95[1]:+.2f}%], n={paired.paired_count})"
            )

        # 2. Competitive against all major opponent styles (no major drop vs Champion)
        for spec in result.competitors:
            if spec.name in (champion_name, challenger_name):
                continue
            cw, cd, cl = result.pairwise_wdl.get((champion_name, spec.name), (0, 0, 0))
            lw, ld, ll = result.pairwise_wdl.get((challenger_name, spec.name), (0, 0, 0))
            c_tot = max(1, cw + cd + cl)
            l_tot = max(1, lw + ld + ll)
            c_wr = compute_overall_win_rate(cw, c_tot)
            l_wr = compute_overall_win_rate(lw, l_tot)
            if l_wr < c_wr - 15.0:
                warnings.append(
                    f"Regression vs {spec.name}: Challenger {l_wr:.1f}% vs Champion {c_wr:.1f}%"
                )
                if l_wr < 45.0:
                    approved = False
                    reasons.append(f"Unacceptable regression vs {spec.name} ({l_wr:.1f}% < 45%)")

        # 3. Zero invalid-action regression
        if cl_stat.invalid_actions > ch_stat.invalid_actions or cl_stat.invalid_actions > 0:
            approved = False
            reasons.append(
                f"Invalid actions detected: Challenger={cl_stat.invalid_actions} (Champion={ch_stat.invalid_actions})"
            )

        # 4. Zero timeouts & safe decision latency
        if cl_stat.timeouts > 0:
            approved = False
            reasons.append(f"Challenger timed out {cl_stat.timeouts} time(s)")
        if cl_stat.max_ms > max_allowed_ms:
            approved = False
            reasons.append(f"Challenger max latency {cl_stat.max_ms:.1f}ms exceeds {max_allowed_ms:.0f}ms")

        if approved:
            reasons.append(
                f"APPROVED: Challenger outperforms Champion across {paired.paired_count} paired matches "
                f"(+{wr_diff:.2f}%, 95% CI [{paired.bootstrap_ci_95[0]:+.2f}%, {paired.bootstrap_ci_95[1]:+.2f}%]) "
                f"with 0 timeouts and 0 strikes."
            )

        return PromotionDecision(
            approved=approved,
            champion_name=champion_name,
            challenger_name=challenger_name,
            champion_version=ch_stat.version,
            challenger_version=cl_stat.version,
            reasons=tuple(reasons),
            warnings=tuple(warnings),
        )
