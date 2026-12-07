# AgentWars: Isolation Arena — Strategic & Development Plan

Target SDK: [`SinisterDeveloper/AgentWars-py`](https://github.com/SinisterDeveloper/AgentWars-py) | Turn Budget: **`< 3000ms`** | Language: **Pure Python 3.11** (zero external runtime dependencies beyond SDK's `websockets>=12.0`).

---

## Development Progress Tracker

- [x] **PHASE 1:** Inspect the official SDK and existing project (`client/` untouched, quirks documented).
- [x] **PHASE 2:** Clone SDK and implement + test + benchmark the 81-bit bitboard engine (`engine/bitboard.py`).
- [x] **PHASE 3:** Implement bomb-aware legal move generation (`engine/movegen.py`) and bomb logic (`engine/bomb_logic.py`).
- [x] **PHASE 4:** Build verified local simulator (`simulator/sim.py`) and partial-observability match-state tracker (`simulator/match_state.py`).
- [x] **PHASE 5:** Implement Voronoi territory analysis, evaluation, Negamax, MCTS, endgame solver, and hybrid time-managed search (`engine/`).
- [x] **PHASE 6:** Develop opening strategy (`engine/opening.py`), opponent modeling (`engine/opponent_model.py`), and adaptive search integration (`engine/`).
- [x] **PHASE 7:** Implement self-play, reward shaping, and lightweight RL experiments (`training/`).
- [x] **PHASE 8:** Build automated tournament & multi-seed benchmark suite.
- [x] **PHASE 9:** Run parameter optimization (`optimization/`) with champion-vs-challenger validation.
- [x] **PHASE 10:** Integrate into `play.py`, verify SDK lifecycle locally (`MODE=practice` / `client.profile` require `websockets>=12.0`, `TEAM_TOKEN`, and server).
- [x] **PHASE 11:** Final verification, backup champion checkpoint (`checkpoints/champion_phase5_backup.json`), and competition packaging (`dist/agentwars_champion_phase5.zip`).
- [x] **PHASE 12:** Competitive intelligence & tactical evolution (`engine/advanced_opening.py`, `engine/strategic_bombs.py`, `engine/predictive_opponent.py`, `engine/tactical_planner.py`, `engine/clutch_engine.py`, `engine/strategic_selector.py`, `engine/territory.py`, `engine/config.py`, `tests/benchmark_phase12.py`); Frozen Phase 5 Champion retained in production `play.py`.

---

## SDK Integration & Critical Quirks

1. **Preserve `client/`:** All agent code lives outside `client/`, integrated via `setup_match`, `on_turn`, and `on_match_end` in `play.py`.
2. **Quirk 1 (`client/board.py`):** `state.board.legal_moves()` checks bounds, `obstacles`, `trails`, and `opp`, **but does NOT exclude `state.placed.pos`**. Phase 3 `movegen.py` must filter `state.placed.pos`.
3. **Quirk 2 (`client/board.py`):** `BoardState.update_from_turn()` only clears bomb-destroyed trails inside the `5×5` FOV. `simulator/match_state.py` must clear the `3×3` blast zone on detonation even outside vision.
4. **Quirk 3 (Rule Discrepancy — Blast vs. Obstacles):** PDF p. 5 states blasts remove trails only (not fixed obstacles), while `play.py`/`client/types.py` docstrings state *"destroying trails and obstacles"*. Parameterize via a flag and verify against `MODE=practice` / `end.final_board` before large-scale RL.
5. **Quirk 4 (Time Limit `< 3000ms`):** Measure elapsed turn time locally with `time.perf_counter()` (avoiding clock skew on `state.deadline_ms`), capping critical turns at `1500–1800ms` and forced moves at `< 50ms`.
6. **Quirk 5 (Dependency Isolation):** Keep `engine/` independent of `client.runner` (`websockets`) so core engine, tests, and offline simulation run in pure standard-library Python.

---

## Phase 2 Documentation: 81-Bit Bitboard Engine (`engine/bitboard.py`)

### 1. 81-Bit Board Representation
- Grid dimensions: `BOARD_SIZE = 9`, `NUM_CELLS = 81`.
- Mapping: `index = row * 9 + col` (`0..80`), `bit = 1 << index`.
  - Corners: `(0, 0) -> 0`, `(0, 8) -> 8`, `(8, 0) -> 72`, `(8, 8) -> 80`.
  - Centre bomb square: `(4, 4) -> 40` (`CENTRE_BIT = 1 << 40`).
- Boundary mask: `FULL_BOARD_MASK = (1 << 81) - 1` ensures all bitboard outputs remain strictly within bits `0..80`.
- Edge masks: `COL_0_MASK`, `COL_8_MASK`, `ROW_0_MASK`, `ROW_8_MASK`, `NOT_COL_0_MASK`, `NOT_COL_8_MASK`.

### 2. Implemented Functions (`engine/bitboard.py`)
- **Coordinate & Bit Conversions:** `in_bounds`, `coord_to_index`, `index_to_coord`, `coord_to_bit`, `bit_to_index`, `bit_to_coord`, `coords_to_bitboard`, `bitboard_to_coords`, `iter_bits`, `iter_indices`.
- **Cell & Set Operations:** `set_cell`, `clear_cell`, `is_occupied`, `combine_boards`, `intersect_boards`, `empty_cells`, `count_cells` (using Python 3.11 native `int.bit_count()`).
- **Directional Bitwise Shifts (No Row/Col Wrapping):**
  - `shift_north` (`>> 9`), `shift_south` (`<< 9 & FULL_BOARD_MASK`)
  - `shift_east` (`(bb & NOT_COL_8_MASK) << 1`), `shift_west` (`(bb & NOT_COL_0_MASK) >> 1`)
  - `shift_north_east` (`(bb & NOT_COL_8_MASK) >> 8`), `shift_north_west` (`(bb & NOT_COL_0_MASK) >> 10`)
  - `shift_south_east` (`((bb & NOT_COL_8_MASK) << 10) & FULL_BOARD_MASK`), `shift_south_west` (`((bb & NOT_COL_0_MASK) << 8) & FULL_BOARD_MASK`)
  - `shift_direction`, `expand_neighbors` (8-way parallel frontier expansion), `step_coord`.
- **Reusable Precomputed Masks (81-entry tuples):**
  - `NEIGHBOR_MASKS` / `neighbors_mask(row, col)`
  - `VISION_MASKS` / `vision_mask(row, col)` / `vision_mask_index(index)` (`5×5`, `|dr| <= 2, |dc| <= 2`)
  - `BLAST_MASKS` / `blast_mask(row, col)` / `blast_mask_index(index)` (`3×3`, `|dr| <= 1, |dc| <= 1`)
- **Visualization:** `format_board(...)` rendering a 9×9 grid with obstacles, trails, agents, pickup, and placed bomb.

### 3. Test Results (`tests/test_bitboard.py`)
- Command: `python -m unittest discover -s tests -v`
- Result: **22 / 22 tests passed in 0.100s** (all 81 coordinate round-trips, corners/edges/centre, out-of-bounds validation, overflow clipping, all 8 directional shifts individually tested against reference coordinates, `expand_neighbors`, `VISION_MASKS`, `BLAST_MASKS`, and 250 randomized set-equivalence property tests).

### 4. Benchmark Results (`tests/benchmark_bitboard.py`)
Measured on Python 3.11.9 (`100,000` iterations per operation, `50,000` for BFS neighbor expansion):

| Operation | Bitboard (ms) | `set[Coord]` (ms) | Speedup |
| :--- | ---: | ---: | ---: |
| Union / Intersect / Empty / Count | 49.73 | 244.84 | **4.92x** |
| Set / Check / Clear Cell (helper calls) | 87.57 | 57.34 | 0.65x |
| 8-Way Neighbor Expansion (BFS step) | 31.76 | 2141.07 | **67.41x** |
| 5×5 Vision & 3×3 Blast Masking | 52.20 | 791.11 | **15.16x** |

Memory footprint (`tracemalloc` & `sys.getsizeof`):
- Single 30-cell state: **36 B** (bitboard) vs **~3,944 B** (`set[Coord]`)
- 1,000 states traced: **48.7 KB** (bitboard) vs **3,857.4 KB** (`set[Coord]`, **~79x** smaller)

### 5. Remaining Limitations (Phase 2 Scope)
- **Single-cell helper overhead:** Calling `set_cell`/`is_occupied`/`clear_cell` with `(row, col)` tuples in tight inner loops incurs Python function-call + `coord_to_index` validation overhead (`0.65x` vs. raw `set` mutation). Inner search/BFS loops in Phase 3–5 should operate directly on flat indices (`0..80`) and bitwise operators (`|`, `&`, `~`) rather than `(row, col)` helper wrappers.
- **Scope:** Move legality (obstacles, trails, opponent, placed bomb), bomb countdown simulation, partial-observability memory, and search/RL are intentionally deferred to Phases 3–7.
- **Runtime SDK dependency:** `websockets` is not installed in the base Python environment yet; a `.venv` with `requirements.txt` will be needed in Phase 10 for live server / `client.profile` execution.

---

## Phase 3 Documentation: Legal Move Generation & Bomb Logic

### 1. New Files Created
- `engine/movegen.py` — Bitboard move generation and SDK-safe `BoardState` wrapper.
- `engine/bomb_logic.py` — Bomb placement validation, countdown simulation, blast evaluation, escape-route DFS, forced-movement analysis, and tactical trap scoring.
- `tests/test_movegen.py` — 10 unit tests covering all 8 directions, boundaries, obstacles, trails, opponent, placed-bomb blocking, and zero-move checks.
- `tests/test_bomb_logic.py` — 13 unit tests covering valid/invalid countdowns, PDF Figure 9 countdown progression, corner/edge blasts, escape routes, self-elimination prevention, single-corridor escape timing, and opponent trap scoring.
- `tests/benchmark_phase3.py` — `time.perf_counter()` performance benchmark for Phase 3 functions.

### 2. Implemented Functions
- **`engine/movegen.py`:** `blocked_mask`, `legal_dest_mask`, `has_legal_move`, `count_legal_moves`, `neighbor_indices`, `neighbor_coords`, `is_legal_move_idx`, `legal_neighbor_indices`, `legal_move_directions`, `legal_move_pairs`, `legal_moves_from_coords`, `legal_moves_from_board_state` (using precomputed `NEIGHBOR_TRANSITIONS` and `STEP_INDEX_TABLE`).
- **`engine/bomb_logic.py`:**
  - Reachability: `flood_fill_bb`, `min_distance_bb`
  - Validation: `validate_bomb_placement`
  - Countdown & Blast: `detonation_turn`, `remaining_fuse`, `possible_countdowns`, `active_danger_mask`, `apply_explosion`, `simulate_bomb_turn`, `evaluate_explosion_consequences`
  - Escape & Mobility: `find_escape_routes`, `has_safe_escape`, `analyze_mobility`, `can_escape_bomb_zone`
  - Trap Evaluation: `evaluate_bomb_placement`, `score_bomb_placements`

### 3. Verified Game Mechanics
- Confirmed directly in `client/board.py` (`simulate_move`, lines 156–161) that the SDK checks bounds, `obstacles`, `trails`, and `opp`, **and omits `board.placed`**. `engine/movegen.py` explicitly blocks `placed_bomb_pos`.
- Verified countdown progression against PDF Figure 9 (`pt=8, cd=3 -> Turn 9 (2 left), Turn 10 (1 left), Turn 11 (Blast after movement)`).
- Parameterized `destroy_obstacles: bool = False` (matching PDF p. 5) so live `MODE=practice` testing in Phase 4/10 can toggle if server behavior follows `client/types.py` docstrings instead.

### 4. Test & Benchmark Results
- `python -m py_compile engine/*.py`: **exited 0**.
- `python -m unittest discover -s tests -v`: **45 / 45 tests passed in 0.134s** (22 bitboard + 10 movegen + 13 bomb logic).
- Phase 3 Benchmarks (`tests/benchmark_phase3.py`):
  - `legal_dest_mask` (100k): **20.82 ms** (`0.208 µs/call`)
  - `legal_move_directions` (100k): **83.11 ms** (`0.831 µs/call`)
  - `simulate_bomb_turn` (100k): **194.94 ms** (`1.949 µs/call`)
  - `find_escape_routes` `cd=2`: **0.031 ms/call** | `cd=3`: **0.162 ms/call** | `cd=4`: **0.829 ms/call** | `cd=5`: **3.920 ms/call**
  - `analyze_mobility`: **0.009 ms/call**
  - `evaluate_bomb_placement` (`cd=2`): **0.197 ms/call**

### 5. Remaining Limitations (Phase 3 Scope)
- **Full simultaneous-turn resolution** (same-square collision blocking + pickup spawn/delay on `(4, 4)` + 5×5 FOV observation generation + hidden-cell belief tracking) belongs to Phase 4 (`simulator/`).
- **Blast vs. Fixed Obstacles (`destroy_obstacles`):** Still relies on PDF rulebook (`False`) vs. `client/types.py` docstring (`True`) until tested against the live server in `MODE=practice`.
- **Escape-route interference:** `find_escape_routes` tracks exact self-trail accumulation and marks opponent-reachable safe endpoints as contested, rather than running full multi-ply joint minimax (handled by Phase 5 search).

---

## Phase 4 Documentation: Local Simulator & Partial-Observability Tracker

### 1. New Files Created
- `simulator/__init__.py` — Exports simulator and match-state tracker APIs.
- `simulator/sim.py` — Bitboard-backed `GameSimulator`, `SimState`, `SimConfig`, `SimAction`, `StartObservation`, `AgentObservation`, `SimResult`, and `generate_symmetric_obstacles`.
- `simulator/match_state.py` — Persistent Fog-of-War `MatchStateTracker` and `OpponentEstimate`.
- `tests/test_simulator.py` — 12 unit tests covering normal/invalid movement, simultaneous collisions, pickup destruction, delayed/expired bomb spawns, countdowns, blasts, victory conditions, Fog of War, and seeded match determinism.
- `tests/test_match_state.py` — 4 unit tests covering FOV boundaries, unobserved-cell non-assumption, memory retention, confidence decay, out-of-vision blast trail cleanup, and global-event opponent localization.
- `tests/benchmark_phase4.py` — Throughput and latency benchmark for `GameSimulator` and `MatchStateTracker`.

### 2. Verified Turn Resolution & Partial Observability Rules
- **Turn Sequence (PDF p. 6):** `1. Start` (bomb spawn/delay/expiry in Turns `3..12`, centre trail removal on spawn, 0-move loss/draw check) -> `2. Choose` (simultaneous actions) -> `3. Move` (same-square collision blocks both & leaves trail on chosen square + destroys pickup if present; vacated cells become trails; pickup collection) -> `4. Place` (stay in place without trail, start countdown) -> `5. Blast` (`t == placed_turn + countdown` clears 3×3 trails and eliminates agents inside).
- **5×5 Fog of War (`VISION_MASKS`):** Agents only observe `opp` and `trails` inside `|dr| <= 2, |dc| <= 2`; only the bomb owner sees `placed.cd`.
- **Persistent Memory (`MatchStateTracker`):**
  - Never marks unexplored cells (`last_seen_turn < 0`) as confirmed empty.
  - Decays confidence of previously seen empty cells outside current FOV over time and opponent proximity.
  - Clears `BLAST_MASKS[prev_placed]` trails on confirmed detonations even outside 5×5 FOV.
  - Deduces opponent location strictly from valid observations & global events (5×5 sightings, negative FOV exclusion, pickup collection on `(4, 4)`, bomb placement at `pt == t - 1`, collisions, and newly discovered trails) without fabricating single positions or unknown countdowns.

### 3. Official Rule Verification Status (`destroy_obstacles`)
- **Live Practice Server Check:** `TEAM_TOKEN` and `SERVER_URL` are unset and `127.0.0.1:8080` is not listening (`TcpTestSucceeded = False`), so live `MODE=practice` verification could not be executed locally yet.
- **Status:** **`destroy_obstacles` remains UNVERIFIED against a live server.**
  - **PDF Rulebook (p. 5):** Explicitly states *"It removes trails, but not fixed obstacles. Obstacles do not stop a blast."*
  - **Protocol Evidence (`client/board.py` & `client/types.py`):** `TurnState` has no `obstacles` field and `BoardState.obstacles` is initialized once in `from_start()` and never updated per turn, which aligns with obstacles being permanent.
  - **Contradicting Docstrings:** `play.py` (line 23) and `client/types.py` (line 96) docstrings say *"destroying trails and obstacles"*.
  - `SimConfig.destroy_obstacles` and `MatchStateTracker.destroy_obstacles` default to `False` and remain explicitly parameterized pending a live practice-server check.

### 4. Test & Benchmark Results
- `python -m py_compile engine/*.py simulator/*.py`: **exited 0**.
- `python -m unittest discover -s tests -v`: **61 / 61 tests passed in 0.114s** (`22` bitboard + `10` movegen + `13` bomb logic + `12` simulator + `4` match-state).
- Phase 4 Benchmarks (`tests/benchmark_phase4.py`):
  - Full Fog-of-War matches (200 matches, 3,218 turns): **71.55 ms** (`0.358 ms/match`, **2,795.4 matches/sec**, **44,978.2 turns/sec**).
  - `MatchStateTracker.update`: **avg 57.89 µs/turn** (`max 153.00 µs/turn`).

### 5. Remaining Limitations (Phase 4 Scope)
- **Live Practice Verification:** `destroy_obstacles` and exact server strike-recovery behavior on invalid moves (whether an invalid move forfeits immediately, costs 1 strike and stays put, or triggers fallback) should be verified once a practice server & `TEAM_TOKEN` are available.
- **Deductive vs. Probabilistic Opponent Mask:** `MatchStateTracker` maintains exact deductive `opp_possible_mask` + uniform probabilities; weighted Bayesian / particle-filter priors over opponent movement preferences belong to Phase 5–6 (`engine/opponent_model.py` & search).

---

## Phase 5 Documentation: Strategic Evaluation, Voronoi & Hybrid Search

### 1. New Files Created
- `engine/territory.py` — Pure bitboard 8-way Voronoi territory analysis (`analyze_voronoi_bb`, `analyze_voronoi_from_tracker`, `VoronoiResult`).
- `engine/evaluation.py` — 9-component strategic evaluation (`evaluate_board_state`, `evaluate_tracker_state`, `fast_eval_bb`, `EvalWeights`, `EvalBreakdown`).
- `engine/negamax.py` — Time-limited Iterative-Deepening Alpha-Beta Negamax with transposition table, move ordering, and exact simultaneous-action joint root (`NegamaxSearch`, `SearchState`, `step_simultaneous_bb`).
- `engine/mcts.py` — Determinized Simultaneous-Move UCT MCTS (`MCTSSearch`, `sample_determinized_worlds`) with multi-style rollout policies.
- `engine/endgame.py` — Exact/bounded disconnected chamber longest-path DFS (`longest_path_from_idx`, `EndgameSolver.solve_disconnected_endgame`) and bounded joint tactical solver (`EndgameSolver.solve_tactical_endgame`).
- `engine/search.py` — Adaptive `HybridSearchEngine` and `fast_safe_fallback` respecting `< 3000 ms` turn limit via `time.perf_counter()`.
- `tests/test_territory.py`, `tests/test_evaluation.py`, `tests/test_negamax.py`, `tests/test_mcts.py`, `tests/test_endgame.py`, `tests/test_search.py` (22 new unit tests).
- `tests/benchmark_phase5.py` — 5-agent Fog-of-War round-robin tournament + difficult-position stress test.

### 2. Implemented Weights (`EvalWeights`)
- `territory=10.0`, `reachable=3.5`, `mobility=4.0`, `two_ply_mobility=0.9`, `dead_end_penalty=18.0`, `bomb_danger_penalty=180.0`, `escape_route_bonus=6.0`, `centre_pickup_bonus=14.0`, `bomb_hold_bonus=32.0`, `trap_potential=18.0`, `opponent_pressure=2.0`, `survival_margin=12.0`.

### 3. Test & Benchmark Results
- `python -m py_compile engine/*.py simulator/*.py`: **exited 0**.
- `python -m unittest discover -s tests -v`: **83 / 83 tests passed in 0.434s**.
- Round-Robin Benchmark (`tests/benchmark_phase5.py`, 10 matches/pair = 100 Fog-of-War matches, `budget=45ms`):
  - **Champion (45 ms slice): `negamax`** — `26W-3D-11L` (**68.8%** win rate), avg `18.18 ms`, max `46.39 ms`, `0` timeouts, `0` strikes.
  - **`hybrid`**: `24W-3D-13L` (**63.7%** win rate; `10-0` vs `random`, `7-1-2` vs `mcts`, `5-0-5` vs `negamax`, `2-2-6` vs `greedy`), avg `26.02 ms`, max `44.78 ms`, `0` timeouts, `0` strikes.
  - **`greedy`**: `20W-3D-17L` (**53.8%**), avg `0.33 ms`, `0` timeouts, `0` strikes.
  - **`mcts`**: `16W-6D-18L` (**47.5%**), avg `36.16 ms`, `0` timeouts, `0` strikes.
  - **`random`**: `5W-3D-32L` (**16.2%**), avg `0.08 ms`, `0` timeouts, `0` strikes.
- Full-Budget Difficult-Position Stress Check (`critical_budget_ms=1550.0`, `< 3000 ms` limit):
  - Opening Contest (`TACTICAL_NEGAMAX`): **308.08 ms**
  - Midgame Bomb + Hidden Opp (`HYBRID_NEGAMAX_MCTS`): **446.84 ms**
  - Close Duel With Active Bomb (`TACTICAL_NEGAMAX`): **0.52 ms**
  - **Worst-case difficult turn time:** **446.84 ms** (`2,553.16 ms` safety margin under `3000 ms`).

### 4. Remaining Limitations (Phase 5 Scope)
- **Alternating Sub-Tree Approximation:** Below the simultaneous root, `NegamaxSearch` uses alternating plies for alpha-beta pruning speed, which can be slightly conservative in multi-turn close-range collision sequences beyond ply 1.
- **Short-Budget MCTS Noise:** Under tight `45 ms` per-turn benchmark caps, splitting time between Negamax and MCTS leaves MCTS with limited rollouts, explaining why pure `Negamax` (`68.8%`) outperformed `MCTS` (`47.5%`) and slightly edged `Hybrid` (`63.7%`) in overall win rate (though `Hybrid` tied `Negamax` `5-0-5` head-to-head).
- **No Opening Book or Opponent Classifier Yet:** Early-game moves and opponent playstyle adaptation belong to Phase 6.

---

## Phase 6 Documentation: Opening Strategy & Adaptive Opponent Modeling

### 1. New & Modified Files
- **Created:**
  - `engine/opening.py` — Early-game `OpeningEngine`, `OpeningStyle` (`BALANCED`, `AGGRESSIVE_TERRITORY`, `DEFENSIVE_SURVIVAL`, `CENTRE_ORIENTED`, `OPPONENT_PRESSURE`), `select_opening_style`, `OpeningRecommendation`, and `OpeningMoveBreakdown`.
  - `engine/opponent_model.py` — Lightweight Bayesian-smoothed `OpponentModel` classifying 6 opponent styles (`AGGRESSIVE`, `DEFENSIVE`, `TERRITORIAL`, `BOMB_FOCUSED`, `OPPORTUNISTIC`, `UNPREDICTABLE`) and `predict_opponent_actions` with unknown-opponent safety fallback.
  - `tests/test_opening.py`, `tests/test_opponent_model.py`, `tests/test_opponent_prediction.py`, `tests/test_phase6_integration.py` (14 new tests).
  - `tests/benchmark_phase6.py` — Champion vs Challenger suite across 6 opponent archetypes + head-to-head.
- **Modified (backward-compatible):**
  - `engine/evaluation.py` (`opening_bonus`, `opponent_risk_penalty` in `evaluate_tracker_state`), `engine/negamax.py` (`opp_action_probs`, `opening_bias` in `NegamaxSearch.search`), `engine/mcts.py` (`opp_action_probs`, `opp_rollout_style` in `MCTSSearch.search_worlds`), `engine/search.py` (`enable_opening`, `enable_opponent_model`, `AdaptiveChallengerEngine`, `reset_match`).

### 2. Test & Benchmark Results
- `python -m py_compile engine/*.py simulator/*.py`: **exited 0**.
- `python -m unittest discover -s tests -v`: **97 / 97 tests passed in 0.498s**.
- **Champion vs Challenger Benchmark (`tests/benchmark_phase6.py`, 12 matches/opp = 72 suite matches + 16 H2H, `budget=55ms`):**
  - `random`: Champion `10-0-2 (83.3%)` vs Challenger **`12-0-0 (100.0%)`**
  - `greedy`: Champion `5-2-5 (50.0%)` vs Challenger `3-3-6 (37.5%)`
  - `aggressive`: Champion `10-1-1 (87.5%)` vs Challenger `10-0-2 (83.3%)`
  - `defensive`: Champion `6-2-4 (58.3%)` vs Challenger `7-0-5 (58.3%)`
  - `bomb_focused`: Champion `10-0-2 (83.3%)` vs Challenger `10-0-2 (83.3%)`
  - `territorial`: Champion `5-2-5 (50.0%)` vs Challenger `6-0-6 (50.0%)`
  - **Overall Suite:** Champion **`46-7-19 (68.8%)`** (avg `18.49ms`, max `67.68ms`) vs Challenger **`48-3-21 (68.8%)`** (avg `32.58ms`, max `55.19ms`).
  - **Head-to-Head (Challenger vs Champion):** **`9W-2D-5L` (`62.5%` Challenger score, `0` strikes)**.
- **Promotion Decision:** Challenger won head-to-head (`62.5%`) and hit `100%` vs `random`, but tied Overall Suite (`68.8%` vs `68.8%`) and trailed against `greedy` (`37.5%` vs `50.0%`). Per Champion-vs-Challenger policy, **Phase 5 `Negamax` remains Champion** until Phase 7–9 tuning/self-play delivers a decisive suite improvement.

### 3. Remaining Limitations (Phase 6 Scope)
- **Within-match adaptation only:** `OpponentModel` resets per match (`reset_match`); cross-match opponent memory in `tournament_state` is deferred to Phase 10 SDK integration.
- **Against `greedy` & `territorial` baselines (`50%` / `37.5%`):** Evaluation weights (`territory`, `two_ply_mobility`, `centre_pickup_bonus`) and search depth/tactical cutoff thresholds need systematic self-play & parameter optimization (Phases 7–9).

---

## Phase 7 Documentation: Self-Play & Reinforcement Learning Experiments

### 1. New Files Created
- `training/__init__.py` — Exports self-play, dataset, reward, and RL APIs.
- `training/rewards.py` — Configurable anti-hackable `RewardConfig`, `compute_step_reward`, and `compute_match_returns`.
- `training/dataset.py` — Traceable `DecisionSample` dataclass and deduplicated JSONL serialization (`save_samples_jsonl`, `load_samples_jsonl`).
- `training/rl_agent.py` — Pure-Python 18-feature `LinearRLAgent` (Semi-Gradient Q-Learning + Monte Carlo return blending) and `RLCheckpoint`.
- `training/self_play.py` — Fog-of-War `SelfPlayRunner` and 9-bot `LeaguePolicy` (`random`, `greedy`, `aggressive`, `defensive`, `bomb_focused`, `territorial`, `champion_negamax`, `challenger_phase6`, `experimental_rl`).
- `training/train.py` — Reproducible training pipeline (`TrainingConfig`, `run_training`) with held-out validation gating.
- Generated artifacts: `training/checkpoints/best_rl_checkpoint.json` (`rl_v1..v4.json`), `training/datasets/self_play_seed2026.jsonl`, `training/experiment_logs/train_seed2026.json`.
- Unit tests (10 new tests): `tests/test_rewards.py`, `tests/test_dataset.py`, `tests/test_self_play.py`, `tests/test_rl_agent.py`, `tests/test_training.py`.
- Evaluation script: `tests/benchmark_phase7.py`.

### 2. Training & Evaluation Results (`tests/benchmark_phase7.py`)
- **Training Run (`TrainingConfig(seed=2026, epochs=4, matches_per_opponent_per_epoch=5, val_matches_per_opponent=4, budget_ms=30.0)`):**
  - Matches simulated in training: **180** train + **112** validation (**292** matches total) in **22.43s**.
  - Samples collected: **3,805** (`training/datasets/self_play_seed2026.jsonl`).
  - Validation win rate by epoch: **`[42.86%, 55.36%, 60.71%, 64.29%]`** (best **`64.29%`**, `promoted=True`).
- **Held-Out Evaluation (`12` matches/opp × `6` opponents = `72` matches/agent + `36` H2H = `252` eval matches, `budget=45ms`):**
  - **Champion (`Negamax`, Ph5):** `59W-3D-10L` — **84.0%** (95% CI `[73.9%, 90.7%]`), Draw `4.2%`, AvgT `21.0`, TerrAdv `-0.82`, AvgMs `19.37`, MaxMs `46.73`, `0` timeouts, `0` strikes.
  - **Challenger (`AdaptiveChallengerEngine`, Ph6):** `52W-8D-12L` — **77.8%** (95% CI `[66.9%, 85.8%]`), Draw `11.1%`, AvgT `22.5`, TerrAdv `-3.36`, AvgMs `27.86`, MaxMs `48.63`, `0` timeouts, `0` strikes.
  - **Experimental (`LinearRLAgent`, Ph7):** `38W-9D-25L` — **59.0%** (95% CI `[47.5%, 69.6%]`), Draw `12.5%`, AvgT `22.2`, TerrAdv `-5.59`, AvgMs **`0.53`**, MaxMs `20.57`, `0` timeouts, `0` strikes.
  - **Head-to-Head (`12` matches each):** `experimental_rl` vs `champion_negamax` `7W-0D-5L (58.3%)`; `experimental_rl` vs `challenger_phase6` `3W-0D-9L (25.0%)`; `challenger_phase6` vs `champion_negamax` `6W-1D-5L (54.2%)`.
- **Promotion Status:** **Phase 5 `Negamax` remains Champion (`84.0%`)**; Experimental RL (`59.0%`) is retained in `training/` as an ultra-fast (`0.53 ms/turn`) learned baseline.

### 3. Test Results
- `python -m py_compile engine/*.py simulator/*.py training/*.py`: **exited 0**.
- `python -m unittest discover -s tests -v`: **107 / 107 tests passed in 7.111s**.

### 4. Remaining Limitations (Phase 7 Scope)
- **1-ply Horizon of Linear Q-Agent:** Without lookahead search, a 1-ply linear `Q(s, a)` loses tactical territory battles against `territorial` (`29.2%`) and `greedy` (`41.7%`).
- **Live Server Obstacle Rule Unverified:** `destroy_obstacles` remains parameterized (`False` default) until verified on a live practice server.

---

## Phase 8 Documentation: Automated Tournament & Multi-Seed Benchmarking

### 1. Files Created & Modified
- `tournament/__init__.py` — Exports tournament runner, statistics, leaderboard, and profiling APIs.
- `tournament/runner.py` — Automated round-robin `TournamentRunner`, `TournamentConfig`, `CompetitorSpec`, `default_nine_competitors`, per-match isolation, paired mirrored seats, RL checkpoint caching, and strict `evaluate_promotion_gate`.
- `tournament/statistics.py` — `ScoringConfig` (`3/1/0`), `AgentStatistics`, `wilson_confidence_interval`, `bootstrap_confidence_interval`, `paired_comparison_stats`, and multi-pass `compute_elo_ratings`.
- `tournament/leaderboard.py` — `LeaderboardEntry`, `build_leaderboard`, and non-overwriting CSV/JSON + append-only `leaderboard_history.jsonl` writer (`save_leaderboard`).
- `tournament/profiling.py` — `summarize_latencies`, `difficult_scenarios` (6 edge-case scenarios), and `profile_agent_scenarios`.
- `engine/search.py` — Lowered low-budget fallback cutoff (`rem_budget_ms <= 40.0` -> `<= 16.0`) so `25–50ms` challenger turns run multi-ply search instead of falling back to 1-ply.
- Unit tests (9 new tests): `tests/test_statistics.py`, `tests/test_leaderboard.py`, `tests/test_profiling.py`, `tests/test_tournament.py`.
- Benchmark suite: `tests/benchmark_phase8.py` and generated reports in `tournament/results/` (`leaderboard_phase8_eval_2.json/csv`, `leaderboard_history.jsonl`, `phase8_report.json/md`).

### 2. Round-Robin Tournament Results (`tests/benchmark_phase8.py`)
- **Configuration:** 9 competitors, 5 disjoint evaluation seeds (`710001..710005`), `paired_mirrored_seats=True` (`10` matches/pair, `80` matches/agent, **`360` matches total**, `failed=0`, `budget=50.0ms`, `elapsed=89.57s`).
- **Leaderboard (corrected `W / N` Overall WR% & Wilson CIs verified in Phase 9 audit):**
  1. `champion_negamax` (`phase5-v1`): `57-3-20` — **71.25%** WR (Decisive `74.03%`, 95% Wilson CI `[60.54%, 80.01%]`, Bootstrap `[61.25%, 81.25%]`), `174` pts, Elo **1674.7**, AvgMs `19.54`, MaxMs `58.68`, `0` timeouts, `0` strikes.
  2. `challenger_phase6` (`phase6-v1`): `54-4-22` — **67.50%** WR (Decisive `71.05%`, 95% Wilson CI `[56.64%, 76.76%]`), `166` pts, Elo **1649.7**, AvgMs `31.54`, MaxMs `61.11`, `0` timeouts, `0` strikes.
  3. `territorial` (`1.0`): `54-3-23` — **67.50%** WR (Decisive `70.13%`, 95% Wilson CI `[56.64%, 76.76%]`), `165` pts, Elo **1645.6**, AvgMs `1.09`, MaxMs `14.23`, `0` TO/Strk.
  4. `experimental_rl` (`phase7-v1`): `44-7-29` — **55.00%** WR (Decisive `60.27%`, 95% Wilson CI `[44.12%, 65.42%]`), `139` pts, Elo **1570.6**, AvgMs `0.56`, MaxMs `28.33`, `0` TO/Strk.
  5. `greedy` (`1.0`): `44-5-31` — **55.00%** WR (Decisive `58.67%`), `137` pts, Elo **1562.1**, AvgMs `0.47`, `0` TO/Strk.
  6. `bomb_focused`: `27-5-48` (**33.75%**, Elo `1404.8`) | 7. `aggressive`: `26-4-50` (**32.50%**, Elo `1391.4`) | 8. `defensive`: `19-5-56` (**23.75%**, Elo `1327.8`) | 9. `random`: `15-4-61` (**18.75%**, Elo `1273.4`).
- **Champion vs Challenger Gate (`approved=False`):**
  - Paired comparison (`n=70`): mean diff `-3.57%` (SE `6.70%`), 95% Bootstrap CI `[-15.71%, +8.57%]`, significant=`False`.
  - Direct H2H: **`4W-2D-4L`**.
  - Rejected due to negative overall WR delta, non-significant paired bootstrap CI, and regression vs `territorial` (`40.0% < 45%` gate; Champion `60.0%`) and `random` (`80.0%` vs Champion `100.0%`). **Phase 5 `champion_negamax` remains Champion.**

### 3. Latency Profiling & Verification
- **6 Difficult Scenarios (`1550ms` cap):**
  - Champion: `mean=56.55ms`, `median=10.60ms`, `p95=233.66ms`, `p99=233.66ms`, `max=233.66ms`, `timeouts=0`.
  - Challenger: `mean=140.08ms`, `median=12.44ms`, `p95=586.99ms`, `p99=586.99ms`, `max=586.99ms`, `timeouts=0`.
- **Verification:** `py_compile` clean, `116 / 116` unit tests passing, `git diff --stat client/` empty (`client/` untouched).

### 4. Remaining Limitations (Phase 8 Scope)
- **Challenger vs `territorial` & `random` Variance:** Under 5 seeds (`50ms`), `challenger_phase6` lost `4-6` to `territorial` and `8-2` to `random`, reinforcing the need for systematic Phase 9 parameter optimization (`evaluation.py`, `opening.py`, `search.py` thresholds) and a larger validation seed set.
- **Turn Budget vs MCTS Cost:** Under a `1550ms` cap in `hidden_opponent`, Challenger spent `586.99ms` in `HYBRID_NEGAMAX_MCTS`; time-allocation balance between Negamax and MCTS needs tuning in Phase 9.
- **Offline Simulator Only (`destroy_obstacles=False`):** Live server verification via `MODE=practice` and `client.profile` remains deferred to Phase 10.

---

## Phase 9 Documentation: Parameter Optimization & Champion Improvement

### 1. Statistics & Leaderboard Corrections (Audit Completed Prior to Optimization)
- Fixed `tournament/statistics.py`, `tournament/runner.py`, and `tournament/leaderboard.py` so `overall_win_rate` strictly equals `W / N * 100` (e.g., `57 / 80 = 71.25%` instead of legacy half-credit `(W + 0.5*D) / N`), `decisive_win_rate = W / (W + L) * 100` excludes draws, half-credit is preserved separately as `score_rate`, and Wilson (`wilson_confidence_interval(w, tot)`) + Bootstrap CIs (`[100.0 if win else 0.0]`) + `seed_win_rates` all align with true win rate.
- Added `recalculate_leaderboard_row` and `recalculate_historical_reports` and updated historical Phase 8 artifacts in `tournament/results/` (`leaderboard_phase8_eval*.json/csv`, `leaderboard_history.jsonl`, `phase8_report.json`).

### 2. Central Configuration & Optimization Architecture
- `engine/config.py` — Unified `AgentConfig` combining `EvalWeights`, `OpeningConfig`, `OpponentModelConfig`, and `SearchTuningConfig`, wired cleanly into `engine/opening.py`, `engine/opponent_model.py`, `engine/negamax.py`, `engine/search.py`, `training/self_play.py`, `tournament/runner.py`, and `tournament/profiling.py` with Phase 5 Champion left frozen.
- `optimization/parameter_space.py` — Defines 32 bounded parameters (`DEFAULT_PARAM_SPECS`), `validate_seed_splits`, clamping, random sampling, Gaussian mutation, blend crossover, and JSON checkpointing.
- `optimization/optimizer.py` — Multi-objective `EvolutionaryOptimizer` (overall WR + decisive WR + min style WR + strong-bot bonus − weakness & latency penalties) with fast screening, multi-seed training promotion, disjoint validation, and overfit rejection.
- `optimization/experiments.py` — Full pipeline (`run_phase9_experiment`, `evaluate_phase9_promotion`) saving frozen Champion (`optimization/checkpoints/champion_phase5_frozen.json`), best Challenger (`optimization/checkpoints/best_challenger_config.json`), and experiment logs (`optimization/results/phase9_experiments.json`, `phase9_report.md`).
- Tests & Benchmark: `tests/test_parameter_space.py`, `tests/test_optimization.py`, `tests/benchmark_phase9.py`.

### 3. Multi-Split Optimization Results (`tests/benchmark_phase9.py`)
- **Configuration:** 32 tunable parameters, **18** distinct candidates across 3 evolutionary generations, **1,408 total matches** in `634.07s` over strictly disjoint seed splits (`train_fast=(910001..910002)`, `train_full=(910001..910005)`, `val=(920001..920006)`, `held_out_test=(930001..930008)`).
- **Overfitting Protection in Action:** 2 of 3 validation finalists (`cand_g0_i5` and `cand_g2_i0`) were rejected for train-to-val overfitting (`-16.9%` and `-17.9%` drops); `cand_g2_i3` survived.
- **Train Full (5 seeds, 60m, `25ms`):** Champion **`63.33%`** (`AvgMs=15.80`) vs Challenger **`78.33%`** (`AvgMs=17.47`, `MaxMs=39.12`).
- **Validation (6 seeds, 84m, `35ms`):** Champion **`83.33%`** (`AvgMs=16.53`) vs Challenger **`66.67%`** (`AvgMs=23.45`, `MaxMs=38.10`).
- **Held-Out Test (8 seeds, 128m, `45ms`):**
  - Champion (`champion_negamax`): `80-8-40` — **62.50%** WR (Decisive `66.67%`, 95% Wilson CI `[53.86%, 70.41%]`, Bootstrap `[53.91%, 70.31%]`, `AvgMs=17.80`, `MaxMs=50.53`, `0` TO, `0` strikes).
  - Challenger (`challenger_phase9`): `79-15-34` — **61.72%** WR (Decisive `69.91%`, 95% Wilson CI `[53.07%, 69.68%]`, Bootstrap `[53.11%, 70.31%]`, `AvgMs=29.24`, `MaxMs=67.55`, `0` TO, `0` strikes).
  - Held-Out Per-Opponent WR (Champ vs Chall): `greedy` `56.25%` vs `37.50%`, `territorial` `31.25%` vs `43.75%`, `aggressive` `75.00%` vs `62.50%`, `defensive` `68.75%` vs `68.75%`, `bomb_focused` `81.25%` vs `75.00%`, `random` `93.75%` vs `93.75%`, `challenger_phase6` `37.50%` vs `56.25%`.
  - Direct H2H (`challenger_phase9` vs `champion_negamax`): **`9W-1D-6L`**.
  - Paired Held-Out Comparison (`n=112`): mean diff **`-0.89%`**, 95% Bootstrap CI `[-12.50%, +10.74%]`, `significant=False`.
- **Promotion Gate Decision (`approved=False`):** Rejected due to Validation regression (`66.67% < 83.33%`), non-significant held-out delta (`-0.78%` overall, `p`-CI spans 0), and matchup regression vs `greedy` (`37.5%` vs Champion `56.2%`). **Frozen Phase 5 `champion_negamax` remains the active Champion.**
- **6-Scenario Stress Profiling (`1550ms` cap):** Champion `mean=54.47ms`, `max=227.99ms`, `0` TO; Challenger `mean=144.28ms`, `max=605.21ms`, `0` TO.

---

## Phase 10 Documentation: Live SDK Integration (`play.py` & `engine/sdk_adapter.py`)

### 1. Files Created & Modified
- `engine/sdk_adapter.py` — Implements `ChampionSDKSession`, `load_verified_champion_config` (verifying `optimization/checkpoints/champion_phase5_frozen.json` against `AgentConfig.champion_phase5()`), safe `StartInfo`/`TurnState`/`EndInfo` coercion, bitboard + `BoardState` legality checks (excluding `state.placed.pos`), `time.perf_counter()` budgeting, stderr-only logging, and emergency fallback recovery.
- `play.py` — Integrates Frozen Phase 5 `champion_negamax` into `setup_match`, `on_turn`, `on_match_end`, and persistent `tournament_state` (silent `stdout`, exception guards, bounded history, memory cleanup on match end).
- `tests/test_sdk_integration.py` — 5 new SDK lifecycle, schema (`AgentConfig.from_env()`), parity, bomb/movement, and malformed-observation recovery tests.
- `tests/benchmark_phase10.py` & `optimization/results/phase10_verification.json` — Local SDK harness parity & CPU/wall/memory benchmark.

### 2. Local SDK Verification & Parity Results
- **Champion Config Parity:** `CHAMPION_VERIFIED=True` (`EvalWeights`, `negamax_screen_depth=3`, `negamax_worst_weight_far=0.55`, `enable_opening=False`, `enable_opponent_model=False`).
- **48-Match Local SDK Harness vs Reference Frozen Champion (`980001..980004`, `budget=45.0ms`):**
  - Integrated SDK (`play.py` hooks): **`39W-2D-7L` — `81.25%` WR** (`Decisive 84.78%`), `invalid_actions=0`, `fallbacks=0`, `bombs_placed=3`, `peak_mem=264.6 KB`, Wall `mean=19.448ms`, `p95=45.302ms`, `max=64.005ms`, `timeouts=0`, CPU `mean=19.112ms`, `p95=46.875ms`, `max=46.875ms`.
  - Reference `champion_negamax`: **`39W-3D-6L` — `81.25%` WR** (`Decisive 86.67%`), `AvgMs=20.15ms`, `MaxMs=50.87ms`, `timeouts=0`, `invalid_actions=0`.
- **Live Server / CLI Practice Status:** `websockets>=12.0`, `TEAM_TOKEN`, and `SERVER_URL` are not present in this local environment; therefore `MODE=practice python play.py` and `python -m client.profile --matches 1` cleanly fail at `import websockets`, and live server connectivity remains unverified until run in a configured competition environment.

---

## Phase 11 Documentation: Backup Champion Checkpoint & Competition Packaging

### 1. Frozen Champion Backup & Dependencies
- **Production Agent:** `champion_negamax` (`phase5-v1`, Frozen Phase 5 Champion).
- **Backup Checkpoint:** `checkpoints/champion_phase5_backup.json` (`sha256_config=b9ff157e47cf090f0ac6ac478a8476c36dfab9164a053586c22023c5d98427ee`, file SHA-256 `6e85a12a9d29cb6a2ee1eb942fda80c4cbdb8c66ad756c0d383ea001c4d301a7`), verified equal to `optimization/checkpoints/champion_phase5_frozen.json` and `AgentConfig.champion_phase5()`.
- **Clean Venv Dependency Check:** Verified `Python 3.11.9` + `pip install -r requirements.txt` -> `websockets==17.4` installed cleanly in isolated venv.
- **Competition ZIP:** `dist/agentwars_champion_phase5.zip` (`92,375 bytes`, `28` files covering `play.py`, `requirements.txt`, `README.md`, `checkpoints/champion_phase5_backup.json`, `client/`, `engine/`, `simulator/`; excluding `training/`, `optimization/`, `tournament/`, `tests/`, caches; `zip_sha256=dc737e8294c091d012e26cd0f9d3576f1b122b5aec2684c90ca54ac25e7b64fb`). Extraction, `py_compile`, and Champion load parity verified inside isolated temp extraction.

### 2. Final 8-Opponent Tournament Benchmark (`tests/benchmark_phase11.py`, 4 Seeds × 2 Seats = 64 Matches Each, `45ms`)
- **Integrated SDK (`play.py`):** `42W-4D-18L` — **65.62% WR** (Decisive `70.00%`, Draw `6.25%`), `invalid_actions=0`, `timeouts=0`, Wall `mean=21.145ms`, `median=17.778ms`, `p95=45.657ms`, `max=90.378ms`.
  - Per-Opponent: `random 87.5%`, `greedy 37.5%`, `territorial 62.5%`, `aggressive 87.5%`, `defensive 75.0%`, `bomb_focused 75.0%`, `challenger_phase6 50.0%`, `challenger_phase9 50.0%`.
- **Reference Frozen Champion:** `42W-5D-17L` — **65.62% WR** (Decisive `71.19%`, Draw `7.81%`), `invalid_actions=0`, `timeouts=0`, Wall `mean=19.593ms`, `median=17.650ms`, `p95=45.552ms`, `max=47.862ms`.
- **Multi-Match Memory Stability (8 consecutive matches):** `peak=188.97 KB`, bounded retained heap (`54.45..132.90 KB`, end `116.92 KB`, zero leak).

### 3. Readiness Status
- **Status:** **`READY FOR LOCAL TESTING ONLY`** (all local compilation, 129 unit & SDK integration tests with genuine `websockets==17.4` venv, benchmark parity, and ZIP package checks pass; live WebSocket `MODE=practice` verification against a live AgentWars server remains **PENDING** because `TEAM_TOKEN` and live `SERVER_URL` are not available locally).

---

## Phase 12 Documentation: Competitive Intelligence & Tactical Evolution

### 1. Experimental Architecture Added (Frozen Champion Preserved)
- **Production Safety:** `play.py`, `AgentConfig.champion_phase5()`, `checkpoints/champion_phase5_backup.json`, and `optimization/checkpoints/champion_phase5_frozen.json` remain completely untouched and frozen.
- **Configuration (`engine/config.py`):** Added `StrategicPhase12Config` with independent toggle flags for every experimental subsystem (`allow_obstacle_clearing=False` by default).
- **Territory Intelligence (`engine/territory.py`):** Extended `VoronoiResult` with `TerritoryIntelligence` and `analyze_territory_intelligence` computing dead ends (`deg <= 1`), 8-way corridors (`deg <= 3`), partition bridge bottlenecks, blast-aware safe move count, and future expansion hubs.
- **Chess-Style Opening Engine (`engine/advanced_opening.py`):** 6 non-hardcoded adaptive styles (`CENTRAL_EXPANSION`, `DEFENSIVE_EXPANSION`, `AGGRESSIVE_TERRITORY`, `CORRIDOR_CONTROL`, `BOMB_PREPARATION`, `ADAPTIVE_OPENING`) scored across Centre Control, Development, Safety, Tempo Advantage, and Corridor Control.
- **Strategic Bomb & Terrain-Clearing Engine (`engine/strategic_bombs.py`):** Implemented 10-step `analyze_terrain_clearing` (`TerrainClearingPlan`), multi-bomb threat detection (`analyze_bomb_threats` -> `MultiBombThreatReport`), and tactical bomb evaluation (`evaluate_strategic_bomb_candidates`: `TERRAIN_CLEARING`, `OPPONENT_TRAPPING`, `PREDICTIVE_BOMBING`, `CORRIDOR_DENIAL`, `ESCAPE_CREATION`, `LAST_RESORT`).
  - **Verified Mechanics:** 3×3 trail clearing is confirmed in PDF rulebook p. 5, `client/board.py`, and `simulator/sim.py`. Fixed-obstacle clearing is contradicted by PDF p. 5 (`"It removes trails, but not fixed obstacles."`), unverified on a live server, and therefore strictly gated behind `allow_obstacle_clearing=True` (default `False`).
- **Predictive Opponent Engine (`engine/predictive_opponent.py`):** `PredictiveOpponentEngine` tracks bomb frequency, centre affinity, risk tolerance, directional repeat rate, mistake detection, and blends predicted opponent distributions (`predict_robust_distribution`).
- **Tactical Planner (`engine/tactical_planner.py`):** Board-condition `detect_game_phase` (`OPENING`, `MIDGAME`, `ENDGAME`) and simultaneous-action `TacticalPlanner` with 1-ply Negamax joint-action lookahead over up to 8 candidate roles.
- **Clutch Engine (`engine/clutch_engine.py`):** Conditional `ClutchEngine` + `assess_clutch_triggers` across 10 critical conditions and 6 intervention categories (`EMERGENCY_ESCAPE`, `TERRAIN_CLEARING_CLUTCH`, `OPPONENT_TRAPPING_CLUTCH`, `AGGRESSIVE_COMEBACK`, `DEFENSIVE_SURVIVAL`, `ENDGAME_WINNING_TACTIC`), refusing activation on routine losing boards without an actionable lever.
- **Selector (`engine/strategic_selector.py`):** `StrategicSelector` and `ExperimentalPhase12Policy` combine Frozen Champion baseline with gated Phase 12 intelligence and telemetry.

### 2. Multi-Split Benchmark & Promotion Result (`tests/benchmark_phase12.py`, 372 Total Matches)
- **Disjoint Seed Splits:** Train `[1010001..1010003]` (72 matches across clutch thresholds `12.0`, `22.0`, `35.0`), Validation `[1020001..1020004]` (96 matches), Held-Out Test `[1030001..1030006]` (`108` Experimental Phase 12 matches vs `96` Frozen Champion matches).
- **Calibration Selection:** `selected_threshold = 22.0` (Validation `22.0`: `21W-3D-8L`, `65.62%` WR, Decisive `72.41%`; note `1` host timeout anomaly with `max=408467.914ms` vs `median=22.068ms`, `p95=35.069ms`).
- **Held-Out Evaluation (`optimization/results/phase12_report.json`):**
  - **Experimental Phase 12 (108 matches):** `60W-13D-35L` — **55.56% Overall WR** (Decisive `63.16%`, Wilson 95% CI `[46.15%, 64.58%]`, Bootstrap `[46.30%, 65.74%]`), `invalid_actions=0`, `timeouts=0`, Latency `mean=18.245ms`, `p95=39.133ms`, `max=52.828ms`.
  - **Frozen Champion (96 matches):** `53W-6D-37L` — **55.21% Overall WR** (Decisive `58.89%`, Wilson 95% CI `[45.25%, 64.76%]`, Bootstrap `[44.79%, 64.58%]`), `invalid_actions=0`, `timeouts=0`, Latency `mean=17.026ms`, `p95=45.144ms`, `max=54.957ms`.
  - **Direct Head-to-Head vs Champion:** `8W-1D-3L` (`66.67%`).
  - **Paired Comparison (96 shared opponent matches):** Mean difference `-1.04%`, Bootstrap 95% CI `[-13.54%, +11.46%]`, `statistically_significant=False` (`19` Phase 12 better, `57` ties, `20` Champion better). Regression against `greedy` (`33.33%` vs `66.67%`) and `territorial` (`25.00%` vs `50.00%`) offset gains against `random` (`83.33%` vs `58.33%`), `bomb_focused` (`75.00%` vs `50.00%`), `challenger_phase6` (`41.67%` vs `16.67%`), and `challenger_phase9` (`58.33%` vs `50.00%`).
  - **Clutch Telemetry (Held-Out):** `871/2573` turns triggered screening; `118` clutch overrides (`4.59%`); `64` matches with clutch (`36W-8D-20L`, `56.25%` WR, `95.31%` post-clutch survival); `77` opening overrides; `53` strategic bombs.
- **Promotion Decision:** **`promotion_approved = False`**. Retain **Frozen Phase 5 Champion (`champion_negamax`)** in production `play.py`.


