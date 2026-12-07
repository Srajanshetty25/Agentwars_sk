"""Reproducible RL Self-Play League Training Pipeline for AgentWars.

Trains ``LinearRLAgent`` across a diverse league (Random, Greedy, Aggressive,
Defensive, Bomb-Focused, Territorial, Champion Negamax, Challenger Phase 6,
and frozen self-checkpoints), exports JSONL datasets, evaluates on held-out
validation seeds, and saves versioned checkpoints under ``training/checkpoints/``
without ever overwriting a stronger previous checkpoint or the Negamax Champion.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from training.dataset import DecisionSample, save_samples_jsonl
from training.rewards import DEFAULT_REWARD_CONFIG, RewardConfig
from training.rl_agent import LinearRLAgent, RLCheckpoint
from training.self_play import LeaguePolicy, SelfPlayConfig, SelfPlayRunner

DEFAULT_CHECKPOINT_DIR = Path("training/checkpoints")
DEFAULT_DATASET_DIR = Path("training/datasets")
DEFAULT_LOGS_DIR = Path("training/experiment_logs")


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Hyperparameters and league schedule for reproducible RL training."""

    seed: int = 2026
    epochs: int = 4
    matches_per_opponent_per_epoch: int = 6
    val_matches_per_opponent: int = 6
    learning_rate: float = 0.02
    gamma: float = 0.96
    l2_reg: float = 1e-4
    epsilon_start: float = 0.25
    epsilon_end: float = 0.05
    budget_ms: float = 35.0
    destroy_obstacles: bool = False  # Unverified flag kept explicit


@dataclass(frozen=True, slots=True)
class TrainingReport:
    """Summary of a completed training run."""

    total_train_matches: int
    total_samples_collected: int
    mean_td_error_by_epoch: tuple[float, ...]
    val_win_rate_by_epoch: tuple[float, ...]
    best_val_win_rate: float
    best_checkpoint_path: str
    dataset_path: str
    promoted_over_previous: bool
    elapsed_seconds: float


def _evaluate_on_validation_league(
    runner: SelfPlayRunner,
    rl_agent: LinearRLAgent,
    *,
    val_matches_per_opp: int,
    seed_offset: int,
    budget_ms: float,
    destroy_obstacles: bool,
) -> dict[str, Any]:
    val_opps = (
        "random",
        "greedy",
        "aggressive",
        "defensive",
        "bomb_focused",
        "territorial",
        "champion_negamax",
    )
    per_opp: dict[str, dict[str, Any]] = {}
    tot_w = tot_d = tot_l = 0
    for idx, opp in enumerate(val_opps):
        cfg = SelfPlayConfig(
            num_matches=val_matches_per_opp,
            base_seed=seed_offset + idx * 1000,
            alternate_seats=True,
            budget_ms=budget_ms,
            destroy_obstacles=destroy_obstacles,
        )
        summary, _ = runner.run_series(
            "experimental_rl",
            opp,
            cfg,
            rl_agent_a=rl_agent,
            epsilon_a=0.0,
            collect_traces=True,
        )
        tot_w += summary.wins_a
        tot_d += summary.draws
        tot_l += summary.losses_a
        per_opp[opp] = {
            "wins": summary.wins_a,
            "draws": summary.draws,
            "losses": summary.losses_a,
            "win_rate": round(summary.win_rate_a, 2),
            "avg_turns": round(summary.avg_turns, 2),
            "avg_ms": round(summary.avg_ms_a, 3),
        }

    total_m = max(1, tot_w + tot_d + tot_l)
    overall_wr = (tot_w + 0.5 * tot_d) / total_m * 100.0
    return {
        "overall_win_rate": round(overall_wr, 2),
        "wins": tot_w,
        "draws": tot_d,
        "losses": tot_l,
        "matches": total_m,
        "per_opponent": per_opp,
    }


def run_training(
    config: TrainingConfig | None = None,
    reward_config: RewardConfig = DEFAULT_REWARD_CONFIG,
    *,
    checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR,
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    logs_dir: str | Path = DEFAULT_LOGS_DIR,
    save_dataset: bool = True,
) -> TrainingReport:
    """Run the full self-play RL training pipeline with checkpoint gating."""
    t0 = time.perf_counter()
    cfg = config if config is not None else TrainingConfig()
    ckpt_dir = Path(checkpoint_dir)
    ds_dir = Path(dataset_dir)
    log_dir = Path(logs_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ds_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    runner = SelfPlayRunner(reward_config=reward_config)
    agent = LinearRLAgent(
        learning_rate=cfg.learning_rate,
        gamma=cfg.gamma,
        l2_reg=cfg.l2_reg,
        seed=cfg.seed,
    )

    # Check if an existing best checkpoint exists so we never overwrite a stronger one
    best_path = ckpt_dir / "best_rl_checkpoint.json"
    prev_best_wr = -1.0
    prev_version = 0
    if best_path.exists():
        try:
            prev_ckpt = RLCheckpoint.load(best_path)
            prev_best_wr = float(prev_ckpt.eval_results.get("overall_win_rate", -1.0))
            prev_version = prev_ckpt.version
        except Exception:
            prev_best_wr = -1.0

    train_league = (
        "random",
        "greedy",
        "aggressive",
        "defensive",
        "bomb_focused",
        "territorial",
        "champion_negamax",
        "challenger_phase6",
        "experimental_rl",  # frozen snapshot self-play
    )

    all_samples: list[DecisionSample] = []
    td_errors_by_epoch: list[float] = []
    val_wrs_by_epoch: list[float] = []
    total_matches = 0
    best_weights_this_run = list(agent.weights)
    best_wr_this_run = -1.0
    best_eval_this_run: dict[str, Any] = {}
    promoted = False

    for epoch in range(cfg.epochs):
        frac = epoch / max(1, cfg.epochs - 1) if cfg.epochs > 1 else 1.0
        eps = cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start)
        frozen_self = LinearRLAgent(weights=agent.weights, seed=cfg.seed + epoch)
        epoch_td_errs: list[float] = []

        for opp_idx, opp_kind in enumerate(train_league):
            sp_cfg = SelfPlayConfig(
                num_matches=cfg.matches_per_opponent_per_epoch,
                base_seed=cfg.seed + epoch * 10_000 + opp_idx * 500,
                alternate_seats=True,
                budget_ms=cfg.budget_ms,
                destroy_obstacles=cfg.destroy_obstacles,
            )
            _, traces = runner.run_series(
                "experimental_rl",
                opp_kind,
                sp_cfg,
                rl_agent_a=agent,
                rl_agent_b=(frozen_self if opp_kind == "experimental_rl" else None),
                epsilon_a=eps,
                epsilon_b=0.0,
                collect_traces=True,
            )
            total_matches += len(traces)

            for m_i, tr in enumerate(traces):
                a_was_first = True if not sp_cfg.alternate_seats else (m_i % 2 == 0)
                feats = tr.features_a if a_was_first else tr.features_b
                rews = tr.rewards_a if a_was_first else tr.rewards_b
                rets = tr.returns_a if a_was_first else tr.returns_b
                nqs = tr.next_max_q_a if a_was_first else tr.next_max_q_b
                samps = tr.samples_a if a_was_first else tr.samples_b

                if feats and len(feats) == len(rews):
                    td_err = agent.update_from_trajectory(feats, rews, rets, nqs)
                    epoch_td_errs.append(td_err)
                all_samples.extend(samps)

        mean_td = sum(epoch_td_errs) / max(1, len(epoch_td_errs))
        td_errors_by_epoch.append(mean_td)

        # Held-out validation seed range (completely disjoint from training seeds)
        val_res = _evaluate_on_validation_league(
            runner,
            agent,
            val_matches_per_opp=cfg.val_matches_per_opponent,
            seed_offset=cfg.seed + 500_000,
            budget_ms=cfg.budget_ms,
            destroy_obstacles=cfg.destroy_obstacles,
        )
        val_wr = float(val_res["overall_win_rate"])
        val_wrs_by_epoch.append(val_wr)

        # Save versioned epoch checkpoint
        epoch_ckpt = agent.to_checkpoint(
            version=prev_version + epoch + 1,
            train_matches=total_matches,
            training_config=asdict(cfg),
            reward_config=asdict(reward_config),
            eval_results=val_res,
        )
        epoch_ckpt.save(ckpt_dir / f"rl_v{epoch_ckpt.version}.json")

        if val_wr >= best_wr_this_run:
            best_wr_this_run = val_wr
            best_weights_this_run = list(agent.weights)
            best_eval_this_run = val_res

    # Promote best checkpoint of this run ONLY if strictly >= previous best checkpoint
    best_agent = LinearRLAgent(weights=best_weights_this_run, seed=cfg.seed)
    if best_wr_this_run > prev_best_wr or not best_path.exists():
        best_ckpt = best_agent.to_checkpoint(
            version=prev_version + cfg.epochs,
            train_matches=total_matches,
            training_config=asdict(cfg),
            reward_config=asdict(reward_config),
            eval_results=best_eval_this_run,
        )
        best_ckpt.save(best_path)
        promoted = True

    ds_path = ds_dir / f"self_play_seed{cfg.seed}.jsonl"
    written = save_samples_jsonl(ds_path, all_samples) if save_dataset else 0

    elapsed = time.perf_counter() - t0
    log_payload = {
        "seed": cfg.seed,
        "total_train_matches": total_matches,
        "total_samples": written if save_dataset else len(all_samples),
        "td_errors_by_epoch": [round(x, 4) for x in td_errors_by_epoch],
        "val_win_rate_by_epoch": val_wrs_by_epoch,
        "best_val_win_rate": best_wr_this_run,
        "prev_best_win_rate": prev_best_wr,
        "promoted": promoted,
        "elapsed_seconds": round(elapsed, 2),
        "best_weights": best_weights_this_run,
    }
    (log_dir / f"train_seed{cfg.seed}.json").write_text(
        json.dumps(log_payload, indent=2), encoding="utf-8"
    )

    return TrainingReport(
        total_train_matches=total_matches,
        total_samples_collected=written if save_dataset else len(all_samples),
        mean_td_error_by_epoch=tuple(td_errors_by_epoch),
        val_win_rate_by_epoch=tuple(val_wrs_by_epoch),
        best_val_win_rate=best_wr_this_run,
        best_checkpoint_path=str(best_path),
        dataset_path=str(ds_path) if save_dataset else "",
        promoted_over_previous=promoted,
        elapsed_seconds=elapsed,
    )


if __name__ == "__main__":
    rep = run_training()
    print(json.dumps(asdict(rep), indent=2))
