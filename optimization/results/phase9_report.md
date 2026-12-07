# Phase 9 Parameter Optimization & Validation Report

- **Algorithm:** Multi-Objective Evolutionary Strategy (Elitist Crossover + Gaussian Perturbation + Disjoint Train/Val/Held-Out Gate)
- **Distinct Candidates Tested:** 18
- **Total Matches Simulated:** 1408 in 634.07s
- **Promotion Approved:** `False`

## 1. Split Comparison (Frozen Phase 5 Champion vs Best Phase 9 Challenger)

| Split | Champion WR% | Champion AvgMs | Challenger WR% | Challenger AvgMs | Challenger Obj |
|---|---:|---:|---:|---:|---:|
| Train Full (5 seeds) | 63.33% | 15.80 | 78.33% | 17.47 | 116.33 |
| Validation (6 seeds) | 83.33% | 16.53 | 66.67% | 23.45 | 101.78 |
| Held-Out Test (8 seeds) | 62.50% | 17.80 | 61.72% | 29.24 | 81.73 |

## 2. Held-Out Test Win Rate by Opponent Style

| Opponent | Champion W-D-L | Champion WR% | Challenger W-D-L | Challenger WR% | Delta |
|---|:---:|---:|:---:|---:|---:|
| `greedy` | 9-1-6 | 56.25% | 6-2-8 | 37.50% | -18.75% |
| `territorial` | 5-0-11 | 31.25% | 7-2-7 | 43.75% | +12.50% |
| `aggressive` | 12-0-4 | 75.00% | 10-4-2 | 62.50% | -12.50% |
| `defensive` | 11-2-3 | 68.75% | 11-2-3 | 68.75% | +0.00% |
| `bomb_focused` | 13-0-3 | 81.25% | 12-1-3 | 75.00% | -6.25% |
| `random` | 15-0-1 | 93.75% | 15-1-0 | 93.75% | +0.00% |
| `challenger_phase6` | 6-1-9 | 37.50% | 9-2-5 | 56.25% | +18.75% |

- **Direct Head-to-Head (`challenger_phase9` vs `champion_negamax`):** `9W-1D-6L`
- **Paired Held-Out Diff (`n=112`):** `-0.89%` (95% Bootstrap CI `[-12.50%, +10.74%]`, sig=`False`)

## 3. Promotion Decision Reasons

- Validation WR did not improve over Champion (66.67% vs 83.33%)
- Held-out WR gain -0.78% is below required +2.0% (Challenger 61.72% vs Champion 62.50%)
- Held-out paired comparison not statistically significant (mean diff -0.89%, 95% CI [-12.50%, +10.74%], n=112)
- Significant matchup regression vs greedy (37.5% vs Champion 56.2%)
- Warning: Regression vs greedy: Challenger 37.5% vs Champion 56.2%
- Warning: Regression vs aggressive: Challenger 62.5% vs Champion 75.0%