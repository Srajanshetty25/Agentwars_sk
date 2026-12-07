"""Performance benchmark for Phase 3: movegen and bomb_logic."""

from __future__ import annotations

import time

from engine.bitboard import coord_to_index, coords_to_bitboard
from engine.bomb_logic import (
    analyze_mobility,
    evaluate_bomb_placement,
    find_escape_routes,
    simulate_bomb_turn,
)
from engine.movegen import blocked_mask, legal_dest_mask, legal_move_directions


def run_benchmark() -> None:
    obs = coords_to_bitboard([(1, 1), (1, 7), (7, 1), (7, 7)])
    trails = coords_to_bitboard([(4, 2), (4, 3), (3, 3), (5, 5), (5, 6)])
    my_idx = coord_to_index(4, 4)
    opp_idx = coord_to_index(4, 6)
    bomb_idx = coord_to_index(3, 4)
    blk = blocked_mask(obs, trails, opp_idx=opp_idx, bomb_idx=bomb_idx)

    # 1. Legal move generation (bitmask vs direction list)
    iters_mg = 100_000
    t0 = time.perf_counter()
    acc = 0
    for _ in range(iters_mg):
        acc += legal_dest_mask(my_idx, blk).bit_count()
    t_mask_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    acc2 = 0
    for _ in range(iters_mg):
        acc2 += len(legal_move_directions(my_idx, blk))
    t_dirs_ms = (time.perf_counter() - t0) * 1000.0
    assert acc == acc2

    # 2. Bomb countdown simulation
    iters_sim = 100_000
    t0 = time.perf_counter()
    det = 0
    for turn in range(iters_sim):
        res = simulate_bomb_turn(
            bomb_idx=bomb_idx,
            placed_turn=5,
            countdown=3,
            current_turn=5 + (turn % 4),
            trails_bb=trails,
            obstacles_bb=obs,
            my_idx_after_move=my_idx,
            opp_idx_after_move=opp_idx,
        )
        if res.detonated:
            det += 1
    t_sim_ms = (time.perf_counter() - t0) * 1000.0
    assert det > 0

    # 3. Escape-route detection (cd=2 and cd=3)
    iters_esc = 500
    t0 = time.perf_counter()
    ok = 0
    for _ in range(iters_esc):
        esc = find_escape_routes(
            start_idx=my_idx,
            bomb_idx=my_idx,
            countdown=2,
            obstacles_bb=obs,
            trails_bb=trails,
            opp_idx=opp_idx,
        )
        if esc.can_escape:
            ok += 1
    t_esc2_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    for _ in range(iters_esc):
        find_escape_routes(
            start_idx=my_idx,
            bomb_idx=my_idx,
            countdown=3,
            obstacles_bb=obs,
            trails_bb=trails,
            opp_idx=opp_idx,
        )
    t_esc3_ms = (time.perf_counter() - t0) * 1000.0

    iters_esc_deep = 50
    t0 = time.perf_counter()
    for _ in range(iters_esc_deep):
        find_escape_routes(
            start_idx=my_idx,
            bomb_idx=my_idx,
            countdown=4,
            obstacles_bb=obs,
            trails_bb=trails,
            opp_idx=opp_idx,
        )
    t_esc4_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    for _ in range(iters_esc_deep):
        find_escape_routes(
            start_idx=my_idx,
            bomb_idx=my_idx,
            countdown=5,
            obstacles_bb=obs,
            trails_bb=trails,
            opp_idx=opp_idx,
        )
    t_esc5_ms = (time.perf_counter() - t0) * 1000.0
    assert ok == iters_esc

    # 4. Mobility / Forced-movement detection + Tactical evaluation
    iters_eval = 500
    t0 = time.perf_counter()
    for _ in range(iters_eval):
        analyze_mobility(
            pos_idx=my_idx,
            obstacles_bb=obs,
            trails_bb=trails,
            other_idx=opp_idx,
        )
    t_mob_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    for _ in range(iters_eval):
        evaluate_bomb_placement(
            my_idx=my_idx,
            countdown=2,
            has_bomb=True,
            obstacles_bb=obs,
            trails_bb=trails,
            opp_idx=opp_idx,
        )
    t_tac_ms = (time.perf_counter() - t0) * 1000.0

    print("Phase 3 Performance Benchmark:")
    print(f"  legal_dest_mask (100k)          : {t_mask_ms:7.2f} ms ({t_mask_ms/iters_mg*1000:.3f} us/call)")
    print(f"  legal_move_directions (100k)    : {t_dirs_ms:7.2f} ms ({t_dirs_ms/iters_mg*1000:.3f} us/call)")
    print(f"  simulate_bomb_turn (100k)       : {t_sim_ms:7.2f} ms ({t_sim_ms/iters_sim*1000:.3f} us/call)")
    print(f"  find_escape_routes cd=2 (500)   : {t_esc2_ms:7.2f} ms ({t_esc2_ms/iters_esc:.3f} ms/call)")
    print(f"  find_escape_routes cd=3 (500)   : {t_esc3_ms:7.2f} ms ({t_esc3_ms/iters_esc:.3f} ms/call)")
    print(f"  find_escape_routes cd=4 (50)    : {t_esc4_ms:7.2f} ms ({t_esc4_ms/iters_esc_deep:.3f} ms/call)")
    print(f"  find_escape_routes cd=5 (50)    : {t_esc5_ms:7.2f} ms ({t_esc5_ms/iters_esc_deep:.3f} ms/call)")
    print(f"  analyze_mobility (500)          : {t_mob_ms:7.2f} ms ({t_mob_ms/iters_eval:.3f} ms/call)")
    print(f"  evaluate_bomb_placement cd=2 (500): {t_tac_ms:7.2f} ms ({t_tac_ms/iters_eval:.3f} ms/call)")


if __name__ == "__main__":
    run_benchmark()
