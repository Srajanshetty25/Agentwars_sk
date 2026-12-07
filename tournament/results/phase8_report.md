# Phase 8 Automated Tournament & Benchmark Report

- **Competitors:** 9
- **Seeds:** [710001, 710002, 710003, 710004, 710005] (`paired_mirrored_seats=True`, 8 matches/pair)
- **Total Matches Completed:** 360 (failed: 0) in 89.57s

## 1. Leaderboard

| Rank | Agent | Version | Matches | W-D-L | Overall WR% | Decisive WR% | Pts | Pts% | Elo | 95% Wilson CI | AvgT | AvgMs | MaxMs | TO | Strk |
|---:|---|---|---:|:---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|
| 1 | `champion_negamax` | phase5-v1 | 80 | 57-3-20 | 73.1% | 74.0% | 174 | 72.5% | 1674.7 | [62.5%, 81.6%] | 21.7 | 19.54 | 58.68 | 0 | 0 |
| 2 | `challenger_phase6` | phase6-v1 | 80 | 54-4-22 | 70.0% | 71.0% | 166 | 69.2% | 1649.7 | [59.2%, 78.9%] | 21.9 | 31.54 | 61.11 | 0 | 0 |
| 3 | `territorial` | 1.0 | 80 | 54-3-23 | 69.4% | 70.1% | 165 | 68.8% | 1645.6 | [58.6%, 78.4%] | 20.1 | 1.09 | 14.23 | 0 | 0 |
| 4 | `experimental_rl` | phase7-v1 | 80 | 44-7-29 | 59.4% | 60.3% | 139 | 57.9% | 1570.6 | [48.4%, 69.5%] | 22.8 | 0.56 | 28.33 | 0 | 0 |
| 5 | `greedy` | 1.0 | 80 | 44-5-31 | 58.1% | 58.7% | 137 | 57.1% | 1562.1 | [47.2%, 68.3%] | 22.8 | 0.47 | 10.93 | 0 | 0 |
| 6 | `bomb_focused` | 1.0 | 80 | 27-5-48 | 36.9% | 36.0% | 86 | 35.8% | 1404.8 | [27.1%, 47.8%] | 21.7 | 0.18 | 9.75 | 0 | 0 |
| 7 | `aggressive` | 1.0 | 80 | 26-4-50 | 35.0% | 34.2% | 82 | 34.2% | 1391.4 | [25.5%, 45.9%] | 21.1 | 0.16 | 10.27 | 0 | 0 |
| 8 | `defensive` | 1.0 | 80 | 19-5-56 | 26.9% | 25.3% | 62 | 25.8% | 1327.8 | [18.4%, 37.5%] | 20.4 | 0.10 | 2.62 | 0 | 0 |
| 9 | `random` | 1.0 | 80 | 15-4-61 | 21.2% | 19.7% | 49 | 20.4% | 1273.4 | [13.7%, 31.4%] | 19.4 | 0.09 | 0.38 | 0 | 0 |

## 2. Champion vs Challenger Comparison

- **Paired Comparison (`challenger_phase6` vs `champion_negamax`, n=70):** mean diff `-3.57%` (SE `6.70%`), 95% Bootstrap CI `[-15.71%, +8.57%]`, significant=`False`
- **Direct Head-to-Head:** `challenger_phase6` vs `champion_negamax`: `4W-2D-4L`
- **Promotion Gate Approved:** `False`
  - Overall win-rate gain -3.12% is below threshold +2.0% (Challenger 70.0% vs Champion 73.1%)
  - Paired comparison not statistically significant (mean diff -3.57%, 95% CI [-15.71%, +8.57%], n=70)
  - Unacceptable regression vs territorial (40.0% < 45%)
  - Warning: Regression vs random: Challenger 80.0% vs Champion 100.0%
  - Warning: Regression vs territorial: Challenger 40.0% vs Champion 60.0%

## 3. Performance Profiling (6 Difficult Situations, Full 1550 ms Cap)

### Champion (`champion_negamax`) — mean=56.55ms, median=10.60ms, p95=233.66ms, p99=233.66ms, max=233.66ms, timeouts=0

| Scenario | Mode | Action | Total ms | Tracker ms | OppModel ms | Eval ms | Search ms |
|---|---|---|---:|---:|---:|---:|---:|
| `active_bomb` | `NEGAMAX_d4` | `MOVE:NE` | 0.57 | 0.065 | 0.100 | 0.087 | 0.31 |
| `restricted_movement` | `NEGAMAX_d0` | `MOVE:N` | 0.27 | 0.047 | 0.068 | 0.137 | 0.02 |
| `close_opponent` | `NEGAMAX_d4` | `MOVE:E` | 233.66 | 0.048 | 0.077 | 0.082 | 233.45 |
| `hidden_opponent` | `NEGAMAX_d4` | `MOVE:SE` | 83.92 | 0.052 | 0.077 | 0.074 | 83.72 |
| `small_endgame` | `NEGAMAX_d4` | `MOVE:E` | 0.28 | 0.056 | 0.077 | 0.068 | 0.07 |
| `multiple_bomb_traps` | `NEGAMAX_d4` | `MOVE:N` | 20.63 | 0.044 | 0.037 | 0.072 | 20.47 |

### Challenger (`challenger_phase6`) — mean=140.08ms, median=12.44ms, p95=586.99ms, p99=586.99ms, max=586.99ms, timeouts=0

| Scenario | Mode | Action | Total ms | Tracker ms | OppModel ms | Eval ms | Search ms |
|---|---|---|---:|---:|---:|---:|---:|
| `active_bomb` | `TACTICAL_NEGAMAX` | `MOVE:NE` | 0.69 | 0.053 | 0.083 | 0.073 | 0.48 |
| `restricted_movement` | `NO_LEGAL_MOVES` | `MOVE:N` | 0.17 | 0.046 | 0.062 | 0.057 | 0.01 |
| `close_opponent` | `TACTICAL_NEGAMAX` | `MOVE:E` | 228.13 | 0.039 | 0.051 | 0.062 | 227.98 |
| `hidden_opponent` | `HYBRID_NEGAMAX_MCTS` | `MOVE:SE` | 586.99 | 0.046 | 0.073 | 0.072 | 586.79 |
| `small_endgame` | `FORCED_MOVE` | `MOVE:E` | 0.33 | 0.088 | 0.113 | 0.107 | 0.02 |
| `multiple_bomb_traps` | `TACTICAL_NEGAMAX` | `MOVE:N` | 24.18 | 0.078 | 0.095 | 0.116 | 23.89 |
