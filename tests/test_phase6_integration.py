"""Integration tests for Phase 6 Opening + OpponentModel + Search engines."""

from __future__ import annotations

import unittest

from engine.search import AdaptiveChallengerEngine, HybridSearchEngine
from simulator.match_state import MatchStateTracker
from simulator.sim import GameSimulator, SimConfig


class TestPhase6Integration(unittest.TestCase):
    def test_adaptive_challenger_plays_full_fog_of_war_match_with_zero_strikes(self) -> None:
        challenger = AdaptiveChallengerEngine(seed=10, critical_budget_ms=200.0, ordinary_budget_ms=100.0)
        baseline = HybridSearchEngine(seed=20)

        state = GameSimulator.create_match(SimConfig(seed=77, num_obstacles=4))
        tr_a = MatchStateTracker(GameSimulator.start_observation(state, "A"))
        tr_b = MatchStateTracker(GameSimulator.start_observation(state, "B"))
        challenger.reset_match()

        while not state.done:
            obs_a = GameSimulator.observe(state, "A")
            obs_b = GameSimulator.observe(state, "B")
            tr_a.update(obs_a)
            tr_b.update(obs_b)

            dec_a = challenger.choose_action(tr_a, obs_a, budget_ms=40.0)
            dec_b = baseline.choose_action(tr_b, obs_b, budget_ms=25.0)
            self.assertLess(dec_a.elapsed_ms, 500.0)
            tr_a.record_action(obs_a.t, dec_a.action)
            tr_b.record_action(obs_b.t, dec_b.action)
            GameSimulator.step_turn(state, dec_a.action, dec_b.action)

        self.assertEqual(state.strikes_a, 0)
        self.assertEqual(state.strikes_b, 0)
        self.assertGreater(challenger.opponent_model.observations_count, 0)

    def test_champion_phase5_hybrid_preserved_when_phase6_flags_disabled(self) -> None:
        eng = HybridSearchEngine()
        self.assertFalse(eng.enable_opening)
        self.assertFalse(eng.enable_opponent_model)


if __name__ == "__main__":
    unittest.main()
