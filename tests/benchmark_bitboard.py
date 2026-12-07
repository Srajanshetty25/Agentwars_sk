"""Performance benchmark: 81-bit Bitboard vs. Python set[Coord] representation."""

from __future__ import annotations

import random
import sys
import time
import tracemalloc

from engine.bitboard import (
    BOARD_SIZE,
    DIR_DELTAS,
    FULL_BOARD_MASK,
    Coord,
    bitboard_to_coords,
    blast_mask,
    clear_cell,
    combine_boards,
    coords_to_bitboard,
    count_cells,
    empty_cells,
    expand_neighbors,
    intersect_boards,
    is_occupied,
    set_cell,
    vision_mask,
)

ALL_COORDS: set[Coord] = {(r, c) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)}
DELTAS = tuple(DIR_DELTAS.values())


def set_expand_neighbors(cells: set[Coord]) -> set[Coord]:
    out: set[Coord] = set()
    for r, c in cells:
        for dr, dc in DELTAS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                out.add((nr, nc))
    return out


def set_vision_coords(cr: int, cc: int) -> set[Coord]:
    return {
        (r, c)
        for r in range(max(0, cr - 2), min(BOARD_SIZE, cr + 3))
        for c in range(max(0, cc - 2), min(BOARD_SIZE, cc + 3))
    }


def set_blast_coords(cr: int, cc: int) -> set[Coord]:
    return {
        (r, c)
        for r in range(max(0, cr - 1), min(BOARD_SIZE, cr + 2))
        for c in range(max(0, cc - 1), min(BOARD_SIZE, cc + 2))
    }


def run_benchmark(iterations: int = 100_000) -> None:
    rng = random.Random(42)
    coords_list = list(ALL_COORDS)
    sample_a = set(rng.sample(coords_list, 25))
    sample_b = set(rng.sample(coords_list, 25))
    bb_a = coords_to_bitboard(sample_a)
    bb_b = coords_to_bitboard(sample_b)

    print(f"Benchmarking {iterations:,} iterations per operation (Python {sys.version.split()[0]})\n")

    # 1. Union + Intersection + Empty + Count
    t0 = time.perf_counter()
    acc = 0
    for _ in range(iterations):
        u = combine_boards(bb_a, bb_b)
        inter = intersect_boards(bb_a, bb_b)
        emp = empty_cells(u)
        acc += count_cells(emp) + count_cells(inter)
    t_bb_setops = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    acc_s = 0
    for _ in range(iterations):
        u_s = sample_a | sample_b
        inter_s = sample_a & sample_b
        emp_s = ALL_COORDS - u_s
        acc_s += len(emp_s) + len(inter_s)
    t_set_setops = (time.perf_counter() - t0) * 1000.0
    assert acc == acc_s

    # 2. Set / Clear / Membership check
    t0 = time.perf_counter()
    tmp_bb = bb_a
    hits_bb = 0
    for i in range(iterations):
        r, c = i % 9, (i * 3) % 9
        tmp_bb = set_cell(tmp_bb, r, c)
        if is_occupied(tmp_bb, r, c):
            hits_bb += 1
        tmp_bb = clear_cell(tmp_bb, r, c)
    t_bb_cell = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    tmp_s = set(sample_a)
    hits_s = 0
    for i in range(iterations):
        r, c = i % 9, (i * 3) % 9
        s_copy = set(tmp_s)
        s_copy.add((r, c))
        if (r, c) in s_copy:
            hits_s += 1
        s_copy.discard((r, c))
        tmp_s = s_copy
    t_set_cell = (time.perf_counter() - t0) * 1000.0
    assert hits_bb == hits_s

    # 3. 8-way neighbor expansion (BFS frontier step)
    bfs_iters = iterations // 2
    t0 = time.perf_counter()
    cnt_bb = 0
    for _ in range(bfs_iters):
        nxt = expand_neighbors(bb_a) & ~bb_b & FULL_BOARD_MASK
        cnt_bb += nxt.bit_count()
    t_bb_bfs = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    cnt_s = 0
    for _ in range(bfs_iters):
        nxt_s = set_expand_neighbors(sample_a) - sample_b
        cnt_s += len(nxt_s)
    t_set_bfs = (time.perf_counter() - t0) * 1000.0
    assert cnt_bb == cnt_s

    # 4. 5x5 Vision & 3x3 Blast Masking
    t0 = time.perf_counter()
    mask_acc_bb = 0
    for i in range(iterations):
        r, c = i % 9, (i * 5) % 9
        vis = bb_a & vision_mask(r, c)
        rem = bb_a & ~blast_mask(r, c)
        mask_acc_bb += vis.bit_count() + rem.bit_count()
    t_bb_masks = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    mask_acc_s = 0
    for i in range(iterations):
        r, c = i % 9, (i * 5) % 9
        vis_s = sample_a & set_vision_coords(r, c)
        rem_s = sample_a - set_blast_coords(r, c)
        mask_acc_s += len(vis_s) + len(rem_s)
    t_set_masks = (time.perf_counter() - t0) * 1000.0
    assert mask_acc_bb == mask_acc_s

    # 5. Memory comparison for storing 1,000 board states
    n_states = 1_000
    tracemalloc.start()
    snap1 = tracemalloc.take_snapshot()
    bb_states = [coords_to_bitboard(rng.sample(coords_list, 30)) for _ in range(n_states)]
    snap2 = tracemalloc.take_snapshot()
    bb_mem_kb = sum(stat.size_diff for stat in snap2.compare_to(snap1, "lineno")) / 1024.0

    snap3 = tracemalloc.take_snapshot()
    set_states = [set(bitboard_to_coords(b)) for b in bb_states]
    snap4 = tracemalloc.take_snapshot()
    set_mem_kb = sum(stat.size_diff for stat in snap4.compare_to(snap3, "lineno")) / 1024.0
    tracemalloc.stop()

    single_bb_bytes = sys.getsizeof(bb_states[0])
    single_set_bytes = sys.getsizeof(set_states[0]) + sum(sys.getsizeof(x) for x in set_states[0])

    print(f"{'Operation':<34} {'Bitboard (ms)':>14} {'Set (ms)':>12} {'Speedup':>10}")
    print("-" * 74)
    rows = [
        ("Union/Intersect/Empty/Count", t_bb_setops, t_set_setops),
        ("Set/Check/Clear Cell (immut.)", t_bb_cell, t_set_cell),
        ("8-Way Neighbor Expansion (BFS)", t_bb_bfs, t_set_bfs),
        ("5x5 Vision & 3x3 Blast Masking", t_bb_masks, t_set_masks),
    ]
    for label, t_b, t_s in rows:
        speedup = t_s / t_b if t_b > 0 else 0.0
        print(f"{label:<34} {t_b:>14.2f} {t_s:>12.2f} {speedup:>9.2f}x")

    print("\nMemory Footprint:")
    print(f"  Single 30-cell state : bitboard = {single_bb_bytes} B | set[Coord] ~= {single_set_bytes} B")
    print(f"  1,000 states traced  : bitboard = {bb_mem_kb:.1f} KB | set[Coord] = {set_mem_kb:.1f} KB")


if __name__ == "__main__":
    run_benchmark()
