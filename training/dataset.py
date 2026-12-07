"""Structured JSONL decision dataset collection and loading utilities."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True, slots=True)
class DecisionSample:
    """Single observable decision sample traceable to its match, seed, seat, and turn."""

    match_id: str
    seed: int
    seat: str
    turn: int
    pos: tuple[int, int]
    opp_visible: tuple[int, int] | None
    pickup: bool
    has_bomb: bool
    placed: tuple[int, int, int] | None  # (r, c, pt) or None
    legal_actions: tuple[str, ...]
    selected_action: str
    opp_action_probs: dict[str, float] | None
    eval_components: dict[str, float]
    territory_advantage: int
    reward: float
    discounted_return: float
    match_outcome: float  # +1.0 win, 0.0 draw, -1.0 loss
    survival_duration: int


def save_samples_jsonl(
    path: str | Path,
    samples: Iterable[DecisionSample],
    *,
    deduplicate: bool = True,
) -> int:
    """Write ``DecisionSample`` records to a JSONL file, returning count written."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    seen_keys: set[tuple[str, str, int]] = set()
    written = 0
    with target.open("w", encoding="utf-8") as f:
        for s in samples:
            key = (s.match_id, s.seat, s.turn)
            if deduplicate:
                if key in seen_keys:
                    continue
                seen_keys.add(key)
            f.write(json.dumps(asdict(s), separators=(",", ":")) + "\n")
            written += 1
    return written


def load_samples_jsonl(path: str | Path) -> list[DecisionSample]:
    """Load ``DecisionSample`` records from a JSONL file."""
    target = Path(path)
    out: list[DecisionSample] = []
    with target.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            out.append(
                DecisionSample(
                    match_id=str(d["match_id"]),
                    seed=int(d["seed"]),
                    seat=str(d["seat"]),
                    turn=int(d["turn"]),
                    pos=(int(d["pos"][0]), int(d["pos"][1])),
                    opp_visible=(int(d["opp_visible"][0]), int(d["opp_visible"][1]))
                    if d["opp_visible"] is not None
                    else None,
                    pickup=bool(d["pickup"]),
                    has_bomb=bool(d["has_bomb"]),
                    placed=(
                        int(d["placed"][0]),
                        int(d["placed"][1]),
                        int(d["placed"][2]),
                    )
                    if d["placed"] is not None
                    else None,
                    legal_actions=tuple(str(x) for x in d["legal_actions"]),
                    selected_action=str(d["selected_action"]),
                    opp_action_probs=dict(d["opp_action_probs"])
                    if d["opp_action_probs"] is not None
                    else None,
                    eval_components={str(k): float(v) for k, v in d["eval_components"].items()},
                    territory_advantage=int(d["territory_advantage"]),
                    reward=float(d["reward"]),
                    discounted_return=float(d["discounted_return"]),
                    match_outcome=float(d["match_outcome"]),
                    survival_duration=int(d["survival_duration"]),
                )
            )
    return out
