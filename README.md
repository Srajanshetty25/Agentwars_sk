# AgentWars — Competitive Python AI (`champion_negamax`)

Production competition repository for **IEEE BIT CIS AgentWars: Isolation Arena**, powered by the verified **Frozen Phase 5 Champion (`champion_negamax`, `phase5-v1`)**.

> **Important:** **DO NOT modify `client/`**. Everything inside `client/` is the official match transport, 9×9 board memory, profiler, and local viewer.

---

## 1. Python Version & System Requirements

- **Supported Python:** `Python 3.10+`
- **Verified Runtime:** `Python 3.11.9` (zero compiled C extensions; pure standard-library engine + `websockets>=12.0`)

---

## 2. Dependency Installation

Create an isolated virtual environment and install the sole runtime dependency from `requirements.txt`:

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Verified dependency:
- `websockets>=12.0` (verified with `websockets==17.4`)

Verify syntax before launching:
```bash
# Linux / macOS
python3 -m py_compile play.py client/*.py engine/*.py simulator/*.py
```
```powershell
# Windows PowerShell
python -m py_compile (Get-ChildItem play.py, client/*.py, engine/*.py, simulator/*.py).FullName
```

---

## 3. Environment Variables

Configure runtime behavior via environment variables read by `client.AgentConfig.from_env()`:

| Variable | Default | Description |
| --- | --- | --- |
| `TEAM_TOKEN` | *(required by live runner)* | Secret slot token (`Slot A` or `Slot B`). Do not commit or hardcode tokens. |
| `SERVER_URL` | `ws://localhost:8080/ws/agent` | AgentWars server WebSocket URL |
| `MODE` | `tournament` | Run mode: `tournament` or `practice` |
| `TEAM_NAME` | `MyPythonAgent` | Optional local display name |
| `VIEWER_PORT` | `3000` | Local viewer HTTP port (`3001, 3002...` fallback if busy; `0` disables) |

---

## 4. Competition Launch Command

**Linux / macOS:**
```bash
TEAM_TOKEN=<your-team-token> MODE=tournament SERVER_URL=ws://<host>:8080/ws/agent python3 play.py
```

**Windows (PowerShell):**
```powershell
$env:TEAM_TOKEN="<your-team-token>"
$env:MODE="tournament"
$env:SERVER_URL="ws://<host>:8080/ws/agent"
python play.py
```

---

## 5. Practice-Mode & Profiler Launch Commands

**Run Practice Matches:**
```bash
TEAM_TOKEN=<your-team-token> MODE=practice SERVER_URL=ws://<host>:8080/ws/agent python3 play.py
```

**Profile Agent-Only CPU, Wall Latency & Memory (`client.profile`):**
```bash
python3 -m client.profile --matches 5 --server ws://<host>:8080/ws/agent
```

While running, open the local viewer at `http://127.0.0.1:3000` (unless `VIEWER_PORT=0`) to inspect the 5×5 fog-of-war window, remembered trails, and turn log.

---

## 6. Agent Architecture

The production entry point (`play.py`) delegates the official SDK lifecycle (`setup_match`, `on_turn`, `on_match_end`) to `ChampionSDKSession` (`engine/sdk_adapter.py`):

1. **81-Bit Bitboard Core (`engine/bitboard.py`, `engine/movegen.py`, `engine/bomb_logic.py`):** Precomputed 9×9 movement, vision (`5×5`), and bomb blast (`3×3`) bitmasks, excluding obstacles, trails, opponent squares, and placed bombs (`state.placed.pos`).
2. **Partial-Observability Match Tracker (`simulator/match_state.py`):** Tracks confirmed vs uncertain cells under `5×5` Fog of War, updates opponent localization from observations/events, and clears `3×3` blasts outside vision upon detonation.
3. **Strategic Evaluation & Search (`engine/evaluation.py`, `engine/territory.py`, `engine/negamax.py`):** Evaluates Voronoi territory advantage, reachability, 1-ply/2-ply mobility, dead-end penalties, escape routes, bomb danger/hold/trap values, and center `(4, 4)` control inside a depth-3 iterative-deepening Negamax search with simultaneous joint-action root resolution (`maximin + rank-weighted adversarial risk`).
4. **Runtime Safeguards (`engine/sdk_adapter.py`, `play.py`):**
   - Local wall-clock budgeting via `time.perf_counter()` anchored on `start.turn_timeout_ms` (`reserve = max(400ms, min(1100ms, 35% timeout))`, search cap `<= 1200ms`) so local clock skew on `deadline_ms` cannot cause spurious timeouts.
   - Strict action validation against bitboards and `state.board` (including explicit `state.placed.pos` exclusion).
   - Malformed observation clamping, exception recovery to safe legal fallback, `stderr`-only diagnostic logging, and clean `stdout`.

---

## 7. Champion Configuration

Production uses the verified **Frozen Phase 5 Champion**:

- **Agent:** `champion_negamax` (`version: phase5-v1`)
- **Backup Checkpoint:** `checkpoints/champion_phase5_backup.json` (verified at startup against `AgentConfig.champion_phase5()` and `sha256_config`)
- **Evaluation Weights:** `territory=10.0`, `reachable=3.5`, `mobility=4.0`, `two_ply_mobility=0.9`, `dead_end_penalty=18.0`, `bomb_danger_penalty=180.0`, `escape_route_bonus=6.0`, `centre_pickup_bonus=14.0`, `bomb_hold_bonus=32.0`, `trap_potential=18.0`, `opponent_pressure=2.0`, `survival_margin=12.0`
- **Search Parameters:** `negamax_screen_depth=3`, `negamax_worst_weight_far=0.55`, `enable_opening=False`, `enable_opponent_model=False`

---

## 8. Known Limitations

1. **Live Server Obstacle Destruction Rule (`destroy_obstacles=False`):** The simulator/tracker defaults to removing trails only (not fixed obstacles) per the PDF rulebook (p. 5), whereas starter docstrings mention destroying obstacles. Confirm against `end.final_board` on your first live `MODE=practice` run.
2. **Depth-3 Horizon Under Fast Budget:** Tight budgets (`< 45 ms`) complete depth 2–3; production `turn_timeout_ms=3000` allocates up to `1200 ms` while typical depth-3 turns finish in `~19–28 ms` mean (`< 70 ms` under normal midgame conditions).
3. **Cross-Match Memory:** Per-match tactical search resets each match; `tournament_state` tracks cumulative session statistics and match outcomes only.

---

## 9. Troubleshooting

- **`ValueError: TEAM_TOKEN is required`:** Set `TEAM_TOKEN` in your shell before running `play.py`.
- **`ModuleNotFoundError: No module named 'websockets'`:** Activate your virtual environment and run `pip install -r requirements.txt`.
- **Viewer port conflict (`3000` already in use):** Set `VIEWER_PORT=0` to disable or let the client auto-select `3001+`.
- **PowerShell `py_compile client/*.py` error:** Windows PowerShell does not expand globs for Python; use `(Get-ChildItem ...).FullName` as shown in Section 2.
