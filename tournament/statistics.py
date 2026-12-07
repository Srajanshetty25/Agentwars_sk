"""Statistical analysis, confidence intervals, paired tests, and Elo ratings."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ScoringConfig:
    """Configurable tournament point system."""

    win_points: float = 3.0
    draw_points: float = 1.0
    loss_points: float = 0.0


@dataclass(frozen=True, slots=True)
class PairedComparison:
    """Paired statistical comparison between two agents evaluated on identical seeds."""

    agent_a: str
    agent_b: str
    paired_count: int
    mean_diff_pct: float
    std_err_pct: float
    bootstrap_ci_95: tuple[float, float]
    a_better_count: int
    ties_count: int
    b_better_count: int
    statistically_significant: bool


@dataclass(frozen=True, slots=True)
class AgentStatistics:
    """Comprehensive statistical performance summary for one competitor."""

    name: str
    version: str
    matches: int
    wins: int
    draws: int
    losses: int
    overall_win_rate: float  # W / N * 100
    decisive_win_rate: float  # W / (W + L) * 100 (excluding draws)
    strict_win_rate: float  # Alias for W / N * 100
    draw_rate: float
    loss_rate: float
    points: float
    points_pct: float
    wilson_ci_95: tuple[float, float]
    bootstrap_ci_95: tuple[float, float]
    elo: float
    avg_turns: float
    avg_territory_adv: float
    avg_ms: float
    max_ms: float
    timeouts: int
    invalid_actions: int
    score_rate: float = 0.0  # (W + 0.5 * D) / N * 100


def compute_overall_win_rate(wins: int, matches: int) -> float:
    """Compute overall win rate percentage ``W / N * 100`` (draws count as non-wins)."""
    if matches <= 0:
        return 0.0
    return (wins / matches) * 100.0


def compute_decisive_win_rate(wins: int, losses: int) -> float:
    """Compute decisive win rate percentage ``W / (W + L) * 100`` excluding draws."""
    decisive = wins + losses
    if decisive <= 0:
        return 0.0
    return (wins / decisive) * 100.0


def compute_score_rate(wins: int, draws: int, matches: int) -> float:
    """Compute half-credit match score percentage ``(W + 0.5 * D) / N * 100``."""
    if matches <= 0:
        return 0.0
    return ((wins + 0.5 * draws) / matches) * 100.0


def wilson_confidence_interval(
    wins: float,
    n: int,
    *,
    z: float = 1.96,
) -> tuple[float, float]:
    """Compute 95% Wilson score confidence interval (returned as percentages ``0..100``)."""
    if n <= 0:
        return (0.0, 0.0)
    p = max(0.0, min(1.0, wins / n))
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0))


def _quantile_sorted(sorted_vals: list[float], q: float) -> float:
    """Compute linear-interpolated quantile ``q`` in ``[0, 1]`` from a sorted list."""
    m = len(sorted_vals)
    if m == 0:
        return 0.0
    if m == 1:
        return sorted_vals[0]
    q_clamped = max(0.0, min(1.0, q))
    pos = q_clamped * (m - 1)
    lo = int(math.floor(pos))
    hi = min(m - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bootstrap_confidence_interval(
    values: list[float],
    *,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute deterministic percentile bootstrap CI for the mean of ``values``."""
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        return (values[0], values[0])
    first = values[0]
    if all(v == first for v in values):
        return (first, first)
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(max(1, n_boot)):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    return (
        _quantile_sorted(means, alpha / 2.0),
        _quantile_sorted(means, 1.0 - alpha / 2.0),
    )


def paired_comparison_stats(
    agent_a: str,
    agent_b: str,
    scores_a: list[float],
    scores_b: list[float],
    *,
    seed: int = 42,
) -> PairedComparison:
    """Compare two agents on paired seeds where each entry is in ``{0.0, 0.5, 1.0}``."""
    n = min(len(scores_a), len(scores_b))
    if n == 0:
        return PairedComparison(agent_a, agent_b, 0, 0.0, 0.0, (0.0, 0.0), 0, 0, 0, False)

    diffs = [(scores_a[i] - scores_b[i]) * 100.0 for i in range(n)]
    mean_d = sum(diffs) / n
    if n > 1:
        var = sum((x - mean_d) ** 2 for x in diffs) / (n - 1)
        se = math.sqrt(var / n)
    else:
        se = 0.0
    ci = bootstrap_confidence_interval(diffs, n_boot=1000, seed=seed)
    a_better = sum(1 for d in diffs if d > 1e-9)
    b_better = sum(1 for d in diffs if d < -1e-9)
    ties = n - a_better - b_better
    sig = n >= 16 and (ci[0] > 0.0 or ci[1] < 0.0)
    return PairedComparison(
        agent_a=agent_a,
        agent_b=agent_b,
        paired_count=n,
        mean_diff_pct=mean_d,
        std_err_pct=se,
        bootstrap_ci_95=ci,
        a_better_count=a_better,
        ties_count=ties,
        b_better_count=b_better,
        statistically_significant=sig,
    )


def compute_elo_ratings(
    outcomes: list[tuple[str, str, float]],
    *,
    agent_names: list[str] | tuple[str, ...] | None = None,
    initial_elo: float = 1500.0,
    k_factor: float = 20.0,
    passes: int = 12,
) -> dict[str, float]:
    """Compute order-stabilized Elo ratings from ``(agent_a, agent_b, score_a)`` tuples.

    Uses alternating forward/backward sweeps so match ordering does not bias ratings.
    """
    ratings: dict[str, float] = {}
    if agent_names is not None:
        for name in agent_names:
            ratings[name] = initial_elo
    for a, b, _ in outcomes:
        ratings.setdefault(a, initial_elo)
        ratings.setdefault(b, initial_elo)

    if not outcomes:
        return ratings

    for p in range(passes):
        seq = outcomes if (p % 2 == 0) else list(reversed(outcomes))
        step_k = k_factor / max(1.0, (passes ** 0.5))
        for a, b, score_a in seq:
            ra = ratings[a]
            rb = ratings[b]
            exp_a = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
            delta = step_k * (score_a - exp_a)
            ratings[a] = ra + delta
            ratings[b] = rb - delta

    return ratings
