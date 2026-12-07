"""Unit tests for reward shaping system (training/rewards.py)."""

from __future__ import annotations

import unittest

from training.rewards import RewardConfig, compute_match_returns, compute_step_reward


class TestRewards(unittest.TestCase):
    def test_terminal_win_dominates_intermediate_shaping(self) -> None:
        cfg = RewardConfig()
        win_r = compute_step_reward(
            prev_territory_adv=0,
            cur_territory_adv=2,
            prev_mobility=4,
            cur_mobility=4,
            safe_escape_count=2,
            match_done=True,
            is_win=True,
            config=cfg,
        )
        loss_r = compute_step_reward(
            prev_territory_adv=0,
            cur_territory_adv=10,
            prev_mobility=4,
            cur_mobility=6,
            safe_escape_count=4,
            collected_pickup=True,
            match_done=True,
            is_loss=True,
            config=cfg,
        )
        self.assertGreater(win_r.total, 9.0)
        self.assertLess(loss_r.total, -8.5)
        self.assertGreater(win_r.total, loss_r.total + 15.0)

    def test_unsafe_bomb_and_invalid_action_penalized(self) -> None:
        r_unsafe = compute_step_reward(
            prev_territory_adv=0,
            cur_territory_adv=0,
            prev_mobility=4,
            cur_mobility=4,
            safe_escape_count=1,
            placed_unsafe_bomb=True,
            incurred_strike=True,
        )
        self.assertLess(r_unsafe.penalties, -4.0)
        self.assertLess(r_unsafe.total, -3.5)

    def test_no_infinite_movement_stall_reward_by_default(self) -> None:
        # Neutral moves with zero territory/mobility change yield near-zero reward
        r_idle = compute_step_reward(
            prev_territory_adv=2,
            cur_territory_adv=2,
            prev_mobility=5,
            cur_mobility=5,
            safe_escape_count=0,
        )
        self.assertEqual(r_idle.total, 0.0)

    def test_discounted_returns_computation(self) -> None:
        rets = compute_match_returns([0.0, 0.0, 10.0], gamma=0.5)
        self.assertAlmostEqual(rets[2], 10.0)
        self.assertAlmostEqual(rets[1], 5.0)
        self.assertAlmostEqual(rets[0], 2.5)


if __name__ == "__main__":
    unittest.main()
