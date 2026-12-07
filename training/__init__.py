"""Offline self-play, reward shaping, dataset collection, and RL training modules."""

from .dataset import DecisionSample, load_samples_jsonl, save_samples_jsonl
from .rewards import RewardBreakdown, RewardConfig, compute_match_returns, compute_step_reward
from .rl_agent import FEATURE_NAMES, LinearRLAgent, RLCheckpoint
from .self_play import LEAGUE_OPPONENTS, MatchTrace, SelfPlayConfig, SelfPlayRunner, SelfPlaySummary

__all__ = [
    "FEATURE_NAMES",
    "LEAGUE_OPPONENTS",
    "DecisionSample",
    "LinearRLAgent",
    "MatchTrace",
    "RLCheckpoint",
    "RewardBreakdown",
    "RewardConfig",
    "SelfPlayConfig",
    "SelfPlayRunner",
    "SelfPlaySummary",
    "compute_match_returns",
    "compute_step_reward",
    "load_samples_jsonl",
    "save_samples_jsonl",
]
