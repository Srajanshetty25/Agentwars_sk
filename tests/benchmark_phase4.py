"""Performance benchmark for Phase 4: GameSimulator and MatchStateTracker."""

from __future__ import annotations

import random
import time

from engine.bitboard import DIR_DELTAS, DIRECTIONS, coord_to_index
from engine.movegen import blocked_mask, legal_move_directions
from simulator.match_state import MatchStateTracker
from simulator.sim import GameSimulator, SimConfig, move_action


def run_benchmark() -> None:
    rng = random.Random(2026)

    def fast_policy(obs):
        r, c = obs.pos
        blk = 0
        for tr in obs.trails:
            blk |= 1 << coord_to_index(*tr)
        if obs.opp is not None:
            blk |= 1 << coord_to_index(*obs.opp)
        if obs.placed is not None:
            blk |= 1 << coord_to_index(*obs.placed.pos)
        dirs = legal_move_directions(coord_to_index(r, c), blk)
        if not dirs:
            return move_action("N")
        return move_action(rng.choice(dirs))

    n_matches = 200
    t0 = time.perf_counter()
    total_turns = 0
    for i in range(n_matches):
        res = GameSimulator.run_match(fast_policy, fast_policy, SimConfig(seed=i))
        total_turns += res.turns
    sim_ms = (time.perf_counter() - t0) * 1000.0

    # Benchmark MatchStateTracker.update per turn
    state = GameSimulator.create_match(SimConfig(seed=99))
    tracker = MatchStateTracker(GameSimulator.start_observation(state, "A"))
    tracker_times_us: list[float] = []
    while not state.done:
        obs_a = GameSimulator.observe(state, "A")
        obs_b = GameSimulator.observe(state, "B")
        u0 = time.perf_counter()
        tracker.update(obs_a)
        tracker_times_us.append((time.perf_counter() - u0) * 1_000_000.0)
        act_a = fast_policy(obs_a)
        tracker.record_action(state.turn, act_a)
        act_b = fast_policy(obs_b)
        GameSimulator.step_turn(state, act_a, act_b)

    avg_update_us = sum(tracker_times_us) / len(tracker_times_us)
    max_update_us = max(tracker_times_us)

    print("Phase 4 Performance Benchmark:")
    print(f"  Full Fog-of-War matches ({n_matches}) : {sim_ms:7.2f} ms ({sim_ms/n_matches:.3f} ms/match, {total_turns} total turns)")
    print(f"  Match throughput               : {n_matches / (sim_ms / 1000.0):.1f} matches/sec ({total_turns / (sim_ms / 1000.0):.1f} turns/sec)")
    print(f"  MatchStateTracker.update       : avg {avg_update_us:.2f} us/turn | max {max_update_us:.2f} us/turn")


if __name__ == "__main__":
    run_benchmark()
