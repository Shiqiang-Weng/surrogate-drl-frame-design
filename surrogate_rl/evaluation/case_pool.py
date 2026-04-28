from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from sb3_contrib import MaskablePPO

from ..environment.masked_discrete_env import GraphPaddingSpec, MaskedDiscreteSizingCasePoolEnv
from ..reward.config import RewardConfig
from ..surrogate.structgnn import StructGNNSurrogate


DEFAULT_SELECTION_FEASIBLE_RATE_THRESHOLD = 0.90
DEFAULT_EVAL_CONSTRAINT_LIMIT_SCALE = 1.0


def build_selection_key(metrics: Mapping[str, Any]) -> tuple[float, float]:
    feasible_rate = float(metrics["feasible_rate"])
    mean_normalized_volume = float(metrics["mean_normalized_volume"])
    # Below the threshold, only feasible_rate decides. At or above the threshold, smaller volume decides.
    if feasible_rate < DEFAULT_SELECTION_FEASIBLE_RATE_THRESHOLD:
        return (0.0, feasible_rate)
    volume_priority = 1.0 / (1.0 + max(mean_normalized_volume, 0.0))
    return (1.0, float(volume_priority))


def selection_key_as_dict(metrics: Mapping[str, Any]) -> dict[str, float]:
    selection_tier, selection_primary_score = build_selection_key(metrics)
    feasible_rate = float(metrics["feasible_rate"])
    mean_normalized_volume = float(metrics["mean_normalized_volume"])
    return {
        "selection_score": float(selection_tier + selection_primary_score),
        "selection_threshold": float(DEFAULT_SELECTION_FEASIBLE_RATE_THRESHOLD),
        "selection_tier": float(selection_tier),
        "selection_primary_score": float(selection_primary_score),
        "negative_mean_normalized_volume": float(-mean_normalized_volume),
        "feasible_rate": float(feasible_rate),
        "mean_normalized_volume": float(mean_normalized_volume),
        "mean_discounted_reward": float(metrics["mean_discounted_reward"]),
    }


def _coerce_reward_config(
    reward_config: RewardConfig | Mapping[str, Any] | None,
    *,
    constraint_limit_scale: float | None = DEFAULT_EVAL_CONSTRAINT_LIMIT_SCALE,
) -> RewardConfig:
    if reward_config is None:
        resolved = RewardConfig()
    elif isinstance(reward_config, RewardConfig):
        resolved = reward_config
    else:
        resolved = RewardConfig(**reward_config)
    if constraint_limit_scale is None:
        return resolved
    return replace(resolved, terminal_constraint_limit_scale=float(constraint_limit_scale))


def _performance_utilization_value(performance: Mapping[str, Any], key: str) -> float:
    if key in performance:
        return float(performance[key])
    utilization = performance.get("utilization")
    if isinstance(utilization, Mapping) and key in utilization:
        return float(utilization[key])
    raise KeyError(key)


def evaluate_shared_policy(
    model: MaskablePPO,
    case_ids: tuple[int, ...],
    padding_spec: GraphPaddingSpec,
    surrogate_device: str,
    gamma: float,
    seed: int,
    reward_config: RewardConfig | Mapping[str, Any] | None = None,
    reference_initial_sizing: Mapping[str, Any] | None = None,
    initial_sizing_mode: str = "random_feasible",
    episodes_per_case: int = 1,
    dataset_root: str | Path | None = None,
    dataset_prefix: str | None = None,
    eval_constraint_limit_scale: float | None = DEFAULT_EVAL_CONSTRAINT_LIMIT_SCALE,
) -> dict[str, Any]:
    resolved_episodes_per_case = max(int(episodes_per_case), 1)
    surrogate_kwargs: dict[str, Any] = {"device": surrogate_device}
    if dataset_root is not None:
        surrogate_kwargs["dataset_root"] = dataset_root
    if dataset_prefix:
        surrogate_kwargs["dataset_prefix"] = dataset_prefix
    resolved_reward_config = _coerce_reward_config(
        reward_config,
        constraint_limit_scale=eval_constraint_limit_scale,
    )
    env = MaskedDiscreteSizingCasePoolEnv(
        case_ids=case_ids,
        surrogate=StructGNNSurrogate(**surrogate_kwargs),
        reward_config=resolved_reward_config,
        reference_initial_sizing=reference_initial_sizing,
        padding_spec=padding_spec,
        sampling_mode="sequential",
        initial_sizing_mode=initial_sizing_mode,
    )
    case_metrics: list[dict[str, Any]] = []
    reward_values: list[float] = []
    discounted_values: list[float] = []
    feasible_values: list[float] = []
    normalized_volume_values: list[float] = []
    violation_severity_values: list[float] = []
    torsion_ratio_values: list[float] = []
    story_drift_permille_values: list[float] = []
    column_axial_ratio_values: list[float] = []
    beam_reinf_ratio_values: list[float] = []
    udrift_values: list[float] = []
    ucol_values: list[float] = []
    ubeam_values: list[float] = []

    for case_offset, case_id in enumerate(case_ids):
        for episode_index in range(resolved_episodes_per_case):
            episode_seed = int(seed) + case_offset * resolved_episodes_per_case + episode_index
            observation, _ = env.reset(seed=episode_seed, options={"case_id": int(case_id)})
            terminated = False
            truncated = False
            episode_reward = 0.0
            discounted_reward = 0.0
            discount = 1.0
            final_info: dict[str, Any] | None = None

            while not (terminated or truncated):
                action, _ = model.predict(
                    observation,
                    deterministic=True,
                    action_masks=env.action_masks(),
                )
                observation, reward, terminated, truncated, info = env.step(int(action))
                reward_value = float(reward)
                episode_reward += reward_value
                discounted_reward += discount * reward_value
                discount *= float(gamma)
                final_info = info

            if final_info is None:
                raise RuntimeError(f"Evaluation for case {case_id} terminated without a final info dictionary.")

            performance = dict(final_info["performance"])
            reward_values.append(float(episode_reward))
            discounted_values.append(float(discounted_reward))
            feasible_values.append(1.0 if bool(performance["feasible"]) else 0.0)
            normalized_volume_values.append(float(performance["normalized_volume"]))
            violation_severity_values.append(float(performance["violation_severity"]))
            torsion_ratio_values.append(float(performance["torsion_ratio"]))
            story_drift_permille_values.append(float(performance["max_story_drift_permille"]))
            column_axial_ratio_values.append(float(performance["max_column_axial_ratio"]))
            beam_reinf_ratio_values.append(float(performance["max_beam_reinf_ratio"]))
            udrift_values.append(_performance_utilization_value(performance, "udrift"))
            ucol_values.append(_performance_utilization_value(performance, "ucol"))
            ubeam_values.append(_performance_utilization_value(performance, "ubeam"))
            case_metrics.append(
                {
                    "case_id": int(case_id),
                    "episode_index": int(episode_index),
                    "episode_reward": float(episode_reward),
                    "discounted_reward": float(discounted_reward),
                    "performance": performance,
                    "selected_actions": list(final_info["selected_actions"]),
                    "sizing": dict(final_info["sizing"]),
                },
            )

    summary = {
        "case_count": int(len(case_ids)),
        "episode_count": int(len(case_metrics)),
        "episodes_per_case": int(resolved_episodes_per_case),
        "eval_constraint_limit_scale": float(resolved_reward_config.terminal_constraint_limit_scale),
        "mean_episode_reward": float(sum(reward_values) / max(len(reward_values), 1)),
        "mean_discounted_reward": float(sum(discounted_values) / max(len(discounted_values), 1)),
        "feasible_rate": float(sum(feasible_values) / max(len(feasible_values), 1)),
        "mean_normalized_volume": float(sum(normalized_volume_values) / max(len(normalized_volume_values), 1)),
        "mean_violation_severity": float(sum(violation_severity_values) / max(len(violation_severity_values), 1)),
        "mean_torsion_ratio": float(sum(torsion_ratio_values) / max(len(torsion_ratio_values), 1)),
        "max_torsion_ratio": float(max(torsion_ratio_values, default=0.0)),
        "mean_period_ratio": float(sum(torsion_ratio_values) / max(len(torsion_ratio_values), 1)),
        "max_period_ratio": float(max(torsion_ratio_values, default=0.0)),
        "mean_max_story_drift_permille": float(
            sum(story_drift_permille_values) / max(len(story_drift_permille_values), 1)
        ),
        "max_story_drift_permille": float(max(story_drift_permille_values, default=0.0)),
        "mean_max_column_axial_ratio": float(
            sum(column_axial_ratio_values) / max(len(column_axial_ratio_values), 1)
        ),
        "max_column_axial_ratio": float(max(column_axial_ratio_values, default=0.0)),
        "mean_max_beam_reinf_ratio": float(
            sum(beam_reinf_ratio_values) / max(len(beam_reinf_ratio_values), 1)
        ),
        "max_beam_reinf_ratio": float(max(beam_reinf_ratio_values, default=0.0)),
        "mean_udrift": float(sum(udrift_values) / max(len(udrift_values), 1)),
        "max_udrift": float(max(udrift_values, default=0.0)),
        "mean_ucol": float(sum(ucol_values) / max(len(ucol_values), 1)),
        "max_ucol": float(max(ucol_values, default=0.0)),
        "mean_ubeam": float(sum(ubeam_values) / max(len(ubeam_values), 1)),
        "max_ubeam": float(max(ubeam_values, default=0.0)),
        "case_metrics": case_metrics,
    }
    summary["selection_key"] = selection_key_as_dict(summary)
    return summary


def load_eval_history_state(history_path: Path) -> dict[str, Any]:
    best_selection_key: tuple[float, float] | None = None
    eval_counter = 0
    last_eval_timestep: int | None = None

    if not history_path.exists():
        return {
            "best_selection_key": None,
            "eval_counter": 0,
            "last_eval_timestep": None,
        }

    with history_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            current_key = build_selection_key(record)
            if best_selection_key is None or current_key > best_selection_key:
                best_selection_key = current_key
            eval_counter = max(eval_counter, int(record.get("eval_index", -1)) + 1)
            if "num_timesteps" in record:
                last_eval_timestep = int(record["num_timesteps"])

    return {
        "best_selection_key": best_selection_key,
        "eval_counter": int(eval_counter),
        "last_eval_timestep": last_eval_timestep,
    }
