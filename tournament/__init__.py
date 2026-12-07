"""Automated round-robin tournament, statistical analysis, leaderboard, and profiling."""

from .leaderboard import (
    LeaderboardEntry,
    build_leaderboard,
    recalculate_historical_reports,
    recalculate_leaderboard_row,
    save_leaderboard,
)
from .profiling import DifficultScenarioResult, LatencyProfile, profile_agent_scenarios
from .runner import (
    CompetitorSpec,
    MatchRecord,
    PromotionDecision,
    TournamentConfig,
    TournamentResult,
    TournamentRunner,
    default_nine_competitors,
)
from .statistics import (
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

__all__ = [
    "AgentStatistics",
    "CompetitorSpec",
    "DifficultScenarioResult",
    "LatencyProfile",
    "LeaderboardEntry",
    "MatchRecord",
    "PairedComparison",
    "PromotionDecision",
    "ScoringConfig",
    "TournamentConfig",
    "TournamentResult",
    "TournamentRunner",
    "bootstrap_confidence_interval",
    "build_leaderboard",
    "compute_decisive_win_rate",
    "compute_elo_ratings",
    "compute_overall_win_rate",
    "compute_score_rate",
    "default_nine_competitors",
    "paired_comparison_stats",
    "profile_agent_scenarios",
    "recalculate_historical_reports",
    "recalculate_leaderboard_row",
    "save_leaderboard",
    "wilson_confidence_interval",
]
