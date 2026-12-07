"""Persistent JSON and CSV tournament leaderboard with historical preservation."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tournament.runner import TournamentResult
from tournament.statistics import (
    bootstrap_confidence_interval,
    compute_decisive_win_rate,
    compute_overall_win_rate,
    compute_score_rate,
    wilson_confidence_interval,
)


@dataclass(frozen=True, slots=True)
class LeaderboardEntry:
    """Single row in a sorted tournament leaderboard."""

    rank: int
    agent_name: str
    agent_version: str
    matches: int
    wins: int
    draws: int
    losses: int
    overall_win_rate: float
    decisive_win_rate: float
    points: float
    points_pct: float
    elo: float
    avg_turns: float
    avg_territory_adv: float
    avg_ms: float
    max_ms: float
    invalid_actions: int
    timeouts: int
    wilson_ci_low: float = 0.0
    wilson_ci_high: float = 0.0
    bootstrap_ci_low: float = 0.0
    bootstrap_ci_high: float = 0.0
    score_rate: float = 0.0


def build_leaderboard(result: TournamentResult) -> list[LeaderboardEntry]:
    """Build sorted leaderboard entries ordered by points, overall win rate, and Elo."""
    sorted_stats = sorted(
        result.agent_stats.values(),
        key=lambda s: (s.points, s.overall_win_rate, s.decisive_win_rate, s.elo, -s.invalid_actions),
        reverse=True,
    )
    entries: list[LeaderboardEntry] = []
    for rank, s in enumerate(sorted_stats, start=1):
        entries.append(
            LeaderboardEntry(
                rank=rank,
                agent_name=s.name,
                agent_version=s.version,
                matches=s.matches,
                wins=s.wins,
                draws=s.draws,
                losses=s.losses,
                overall_win_rate=round(s.overall_win_rate, 2),
                decisive_win_rate=round(s.decisive_win_rate, 2),
                points=round(s.points, 1),
                points_pct=round(s.points_pct, 2),
                elo=round(s.elo, 1),
                avg_turns=round(s.avg_turns, 2),
                avg_territory_adv=round(s.avg_territory_adv, 2),
                avg_ms=round(s.avg_ms, 3),
                max_ms=round(s.max_ms, 3),
                invalid_actions=s.invalid_actions,
                timeouts=s.timeouts,
                wilson_ci_low=round(s.wilson_ci_95[0], 2),
                wilson_ci_high=round(s.wilson_ci_95[1], 2),
                bootstrap_ci_low=round(s.bootstrap_ci_95[0], 2),
                bootstrap_ci_high=round(s.bootstrap_ci_95[1], 2),
                score_rate=round(s.score_rate, 2),
            )
        )
    return entries


def _unique_path(base_dir: Path, stem: str, ext: str) -> Path:
    candidate = base_dir / f"{stem}.{ext}"
    idx = 2
    while candidate.exists():
        candidate = base_dir / f"{stem}_{idx}.{ext}"
        idx += 1
    return candidate


def save_leaderboard(
    entries: list[LeaderboardEntry],
    output_dir: str | Path,
    *,
    run_id: str | None = None,
    metadata: dict | None = None,
) -> tuple[Path, Path, Path]:
    """Save leaderboard in JSON and CSV formats without overwriting historical results."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    tag = run_id if run_id else ts

    json_path = _unique_path(out, f"leaderboard_{tag}", "json")
    csv_path = _unique_path(out, f"leaderboard_{tag}", "csv")
    history_path = out / "leaderboard_history.jsonl"

    payload = {
        "run_id": tag,
        "timestamp_utc": ts,
        "stats_formula_version": 2,
        "metadata": metadata or {},
        "entries": [asdict(e) for e in entries],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    fieldnames = list(LeaderboardEntry.__dataclass_fields__.keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for e in entries:
            writer.writerow(asdict(e))

    with history_path.open("a", encoding="utf-8") as hf:
        hf.write(json.dumps(payload, separators=(",", ":")) + "\n")

    return json_path, csv_path, history_path


def recalculate_leaderboard_row(row: dict[str, Any]) -> dict[str, Any]:
    """Recalculate Overall WR, Decisive WR, Score Rate, Wilson CI, and Bootstrap CI from W-D-L."""
    updated = dict(row)
    wins = int(updated.get("wins", 0))
    draws = int(updated.get("draws", 0))
    losses = int(updated.get("losses", 0))
    matches = int(updated.get("matches", wins + draws + losses))
    if matches <= 0:
        matches = wins + draws + losses

    overall_wr = compute_overall_win_rate(wins, matches)
    decisive_wr = compute_decisive_win_rate(wins, losses)
    score_rt = compute_score_rate(wins, draws, matches)
    w_lo, w_hi = wilson_confidence_interval(wins, matches)
    b_lo, b_hi = bootstrap_confidence_interval(
        [100.0] * wins + [0.0] * max(0, matches - wins),
        seed=42,
    )

    updated["matches"] = matches
    updated["overall_win_rate"] = round(overall_wr, 2)
    updated["decisive_win_rate"] = round(decisive_wr, 2)
    updated["score_rate"] = round(score_rt, 2)
    updated["wilson_ci_low"] = round(w_lo, 2)
    updated["wilson_ci_high"] = round(w_hi, 2)
    updated["bootstrap_ci_low"] = round(b_lo, 2)
    updated["bootstrap_ci_high"] = round(b_hi, 2)
    return updated


def recalculate_historical_reports(results_dir: str | Path) -> list[Path]:
    """Recalculate historical leaderboard JSON/CSV/JSONL and Phase 8 JSON stats where W-D-L exists."""
    out = Path(results_dir)
    if not out.exists():
        return []
    modified: list[Path] = []
    fieldnames = list(LeaderboardEntry.__dataclass_fields__.keys())

    # 1. Historical leaderboard_*.json files
    for jp in sorted(out.glob("leaderboard_*.json")):
        payload = json.loads(jp.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("entries"), list):
            payload["stats_formula_version"] = 2
            payload["entries"] = [recalculate_leaderboard_row(r) for r in payload["entries"]]
            jp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            modified.append(jp)

    # 2. Historical leaderboard_*.csv files
    for cp in sorted(out.glob("leaderboard_*.csv")):
        with cp.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if rows:
            fixed_rows = [recalculate_leaderboard_row(r) for r in rows]
            extra_keys = [k for k in fixed_rows[0].keys() if k not in fieldnames]
            cols = fieldnames + extra_keys
            with cp.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=cols)
                writer.writeheader()
                for r in fixed_rows:
                    writer.writerow({k: r.get(k, "") for k in cols})
            modified.append(cp)

    # 3. Historical leaderboard_history.jsonl
    hist_path = out / "leaderboard_history.jsonl"
    if hist_path.exists():
        lines = [ln for ln in hist_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rebuilt: list[str] = []
        for ln in lines:
            obj = json.loads(ln)
            if isinstance(obj, dict) and isinstance(obj.get("entries"), list):
                obj["stats_formula_version"] = 2
                obj["entries"] = [recalculate_leaderboard_row(r) for r in obj["entries"]]
            rebuilt.append(json.dumps(obj, separators=(",", ":")))
        hist_path.write_text("\n".join(rebuilt) + ("\n" if rebuilt else ""), encoding="utf-8")
        modified.append(hist_path)

    # 4. Historical phase8_report.json (entries + agent_stats summary)
    p8_json = out / "phase8_report.json"
    if p8_json.exists():
        data = json.loads(p8_json.read_text(encoding="utf-8"))
        if isinstance(data.get("leaderboard"), list):
            data["leaderboard"] = [recalculate_leaderboard_row(r) for r in data["leaderboard"]]
        if isinstance(data.get("agent_stats"), dict):
            for name, st in data["agent_stats"].items():
                w = int(st.get("wins", 0))
                d = int(st.get("draws", 0))
                l = int(st.get("losses", 0))
                m = int(st.get("matches", w + d + l))
                st["overall_win_rate"] = compute_overall_win_rate(w, m)
                st["decisive_win_rate"] = compute_decisive_win_rate(w, l)
                st["strict_win_rate"] = st["overall_win_rate"]
                st["score_rate"] = compute_score_rate(w, d, m)
                st["wilson_ci_95"] = list(wilson_confidence_interval(w, m))
                st["bootstrap_ci_95"] = list(
                    bootstrap_confidence_interval([100.0] * w + [0.0] * max(0, m - w), seed=42)
                )
        data["stats_formula_version"] = 2
        p8_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
        modified.append(p8_json)

    return modified
