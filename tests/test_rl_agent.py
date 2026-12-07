"""Unit tests for the Linear Q-Learning RL agent (training/rl_agent.py)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from simulator.match_state import MatchStateTracker
from simulator.sim import AgentObservation, SimPlacedBombView, StartObservation
from training.rl_agent import FEATURE_NAMES, LinearRLAgent, RLCheckpoint, extract_action_features


class TestRLAgent(unittest.TestCase):
    def test_selects_only_legal_actions_and_never_placed_bomb(self) -> None:
        start = StartObservation("A", 9, (4, 3), (8, 8), ((3, 3),))
        tracker = MatchStateTracker(start)
        obs = AgentObservation(
            t=5,
            you="A",
            pos=(4, 3),
            opp=None,
            trails=((5, 3),),
            pickup=False,
            has_bomb=False,
            placed=SimPlacedBombView((4, 4), pt=4, cd=None),
            strikes=0,
        )
        tracker.update(obs)
        agent = LinearRLAgent()
        act, feats, _, legal = agent.select_action(tracker, obs, epsilon=0.0)
        self.assertIn(act, legal)
        self.assertNotEqual(act.dir, "E")  # (4,4) has placed bomb
        self.assertNotEqual(act.dir, "NW")  # (3,3) is obstacle
        self.assertNotEqual(act.dir, "S")   # (5,3) is trail
        self.assertEqual(len(feats), len(FEATURE_NAMES))

    def test_weight_update_and_checkpoint_roundtrip(self) -> None:
        agent = LinearRLAgent(learning_rate=0.05, seed=11)
        w_before = list(agent.weights)
        feats = [[1.0] + [0.2] * (len(FEATURE_NAMES) - 1)]
        td_err = agent.update_from_trajectory(feats, [10.0], [10.0], [0.0])
        self.assertGreater(td_err, 0.0)
        self.assertNotEqual(agent.weights, w_before)

        ckpt = agent.to_checkpoint(
            version=1,
            train_matches=10,
            training_config={"seed": 11},
            reward_config={"win": 10.0},
            eval_results={"overall_win_rate": 62.5},
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "ckpt.json"
            ckpt.save(p)
            loaded = RLCheckpoint.load(p)
            restored = LinearRLAgent.from_checkpoint(loaded)
            self.assertEqual(restored.weights, agent.weights)
            self.assertEqual(loaded.eval_results["overall_win_rate"], 62.5)


if __name__ == "__main__":
    unittest.main()
