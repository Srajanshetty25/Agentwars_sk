"""Configurable, anti-hackable reward shaping for AgentWars RL training.

Design principles:
- Terminal match outcomes (win = +10.0, loss = -10.0) strictly dominate all
  intermediate shaping signals so the agent never prefers stalling over winning.
- Territory and escape shaping use bounded *deltas* (step-to-step changes) rather
  than raw absolute totals every turn, preventing reward farming.
- Unsafe bomb placements and self-elimination carry strong negative penalties.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RewardConfig:
    """Independently configurable reward component weights."""

    win_reward: float = 10.0
    loss_reward: float = -10.0
    draw_reward: float = 0.0
    opp_elim_bonus: float = 1.5
    self_elim_penalty: float = -2.0
    invalid_action_penalty: float = -3.0

    # Bounded intermediate shaping
    territory_delta_weight: float = 0.03
    territory_delta_clip: float = 0.45
    mobility_delta_weight: float = 0.02
    escape_bonus_weight: float = 0.02
    pickup_collect_bonus: float = 0.35
    bomb_trap_bonus: float = 0.60
    unsafe_bomb_penalty: float = -1.25
    dead_end_entry_penalty: float = -0.25
    survival_step_bonus: float = 0.0  # Keep 0.0 by default to avoid stall hacking


DEFAULT_REWARD_CONFIG = RewardConfig()


@dataclass(frozen=True, slots=True)
class RewardBreakdown:
    """Decomposed reward components for a single decision step."""

    total: float
    terminal: float
    territory_shaping: float
    mobility_escape_shaping: float
    bomb_pickup_shaping: float
    penalties: float


def compute_step_reward(
    *,
    prev_territory_adv: int,
    cur_territory_adv: int,
    prev_mobility: int,
    cur_mobility: int,
    safe_escape_count: int,
    collected_pickup: bool = False,
    placed_safe_trap_bomb: bool = False,
    placed_unsafe_bomb: bool = False,
    entered_dead_end: bool = False,
    incurred_strike: bool = False,
    match_done: bool = False,
    is_win: bool = False,
    is_loss: bool = False,
    is_draw: bool = False,
    eliminated_opp_by_blast: bool = False,
    self_eliminated_by_blast: bool = False,
    config: RewardConfig = DEFAULT_REWARD_CONFIG,
) -> RewardBreakdown:
    """Compute decomposed anti-hackable reward for one turn transition."""
    terminal = 0.0
    if match_done:
        if is_win:
            terminal += config.win_reward
        elif is_loss:
            terminal += config.loss_reward
        elif is_draw:
            terminal += config.draw_reward
        if eliminated_opp_by_blast and not self_eliminated_by_blast:
            terminal += config.opp_elim_bonus
        if self_eliminated_by_blast:
            terminal += config.self_elim_penalty
    else:
        terminal += config.survival_step_bonus

    raw_terr = (cur_territory_adv - prev_territory_adv) * config.territory_delta_weight
    terr_shaping = max(-config.territory_delta_clip, min(config.territory_delta_clip, raw_terr))

    mob_delta = cur_mobility - prev_mobility
    mob_shaping = max(-0.20, min(0.20, mob_delta * config.mobility_delta_weight))
    mob_shaping += min(4, max(0, safe_escape_count)) * config.escape_bonus_weight

    bomb_shaping = 0.0
    if collected_pickup:
        bomb_shaping += config.pickup_collect_bonus
    if placed_safe_trap_bomb:
        bomb_shaping += config.bomb_trap_bonus

    penalties = 0.0
    if placed_unsafe_bomb:
        penalties += config.unsafe_bomb_penalty
    if entered_dead_end and not match_done:
        penalties += config.dead_end_entry_penalty
    if incurred_strike:
        penalties += config.invalid_action_penalty

    total = terminal + terr_shaping + mob_shaping + bomb_shaping + penalties
    return RewardBreakdown(
        total=total,
        terminal=terminal,
        territory_shaping=terr_shaping,
        mobility_escape_shaping=mob_shaping,
        bomb_pickup_shaping=bomb_shaping,
        penalties=penalties,
    )


def compute_match_returns(step_rewards: list[float], gamma: float = 0.96) -> list[float]:
    """Compute discounted Monte Carlo returns ``G_t`` backward from match end."""
    n = len(step_rewards)
    returns = [0.0] * n
    g = 0.0
    for idx in range(n - 1, -1, -1):
        g = step_rewards[idx] + gamma * g
        returns[idx] = g
    return returns
