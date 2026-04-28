#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
import torch as th

PROJECT_ROOT = Path(__file__).resolve().parents[3]

from surrogate_rl.action.design_space import ACTION_DIM, action_candidates, action_spec
from surrogate_rl.cases import ResolvedCasePoolManifest, resolve_case_pool_manifest
from surrogate_rl.environment.masked_discrete_env import (
    GraphPaddingSpec,
    MaskedDiscreteSizingCasePoolEnv,
    build_graph_padding_spec,
)
from surrogate_rl.evaluation.case_pool import (
    build_selection_key,
    evaluate_shared_policy,
    load_eval_history_state,
)
from surrogate_rl.reward.cli import add_reward_config_arguments, build_reward_config_from_args
from surrogate_rl.reward.config import RewardConfig
from surrogate_rl.state_encoder.struct_graph_encoder import (
    GroupConditionedMaskableMultiInputActorCriticPolicy,
    build_masked_ppo_policy_kwargs,
    compute_struct_graph_features_dim,
)
from surrogate_rl.structgnn import DEFAULT_DATASET_PREFIX, DEFAULT_DATASET_ROOT, PACKAGED_CASE_POOL_MANIFEST
from surrogate_rl.surrogate.structgnn import StructGNNSurrogate
from surrogate_rl.training import (
    build_distributed_rollout_worker_configs,
    build_rollout_proxy_vec_env,
    distributed_maskable_ppo_learn,
)

COMMAND_NAME = "train-case-pool"
COMMAND_HELP = "Train the shared masked PPO policy across the StructGNN case pool."
DEFAULT_CASE_MANIFEST_PATH = PACKAGED_CASE_POOL_MANIFEST
DEFAULT_CASE_MANIFEST_FALLBACK_PATH = PROJECT_ROOT / "outputs" / "case_pools" / "structgnn_max_sizing_deduped_manifest.json"


DEFAULT_HEAD_DEPTH = 6
DEFAULT_HEAD_INIT_DIM = 1024
DEFAULT_HEAD_FINAL_DIM = 128
DEFAULT_HEAD_DIM_ROUND = 64
DEFAULT_EPISODES_PER_CASE = 120
DEFAULT_MAX_EPISODES_PER_CASE = 360
DEFAULT_CASE_CONVERGENCE_PATIENCE = 4
DEFAULT_CASE_CONVERGENCE_MIN_DELTA = 1e-3
DEFAULT_CASE_CONVERGENCE_EVAL_EPISODES = 4
DEFAULT_TOTAL_TIMESTEPS = 15_000_000
DEFAULT_SINGLE_PROCESS_NUM_ENVS = 8
DEFAULT_SINGLE_PROCESS_N_STEPS = 256
DEFAULT_SINGLE_PROCESS_BATCH_SIZE = 64
DEFAULT_AUTO_ROLLOUT_WORKER_LIMIT = 4
DEFAULT_DISTRIBUTED_ENVS_PER_WORKER = 12
DEFAULT_DISTRIBUTED_BATCH_SIZE = 32
DEFAULT_DISTRIBUTED_TARGET_ROLLOUT_BATCH = 3_840
DEFAULT_DISTRIBUTED_AUTO_EVAL_ROLLOUTS = 4
DEFAULT_DISTRIBUTED_AUTO_SNAPSHOT_ROLLOUTS = 4
DEFAULT_SAMPLING_MODE = "random"
DEFAULT_ANALYSIS_CASE_COUNT = 3


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=COMMAND_HELP)
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help=(
            "Additional PPO environment timesteps for this mixed case-pool learn() call. "
            f"If omitted, defaults to {DEFAULT_TOTAL_TIMESTEPS}."
        ),
    )
    parser.add_argument(
        "--episodes-per-case",
        type=int,
        default=DEFAULT_EPISODES_PER_CASE,
        help="Target average sampled episodes per training case across the shared mixed case pool.",
    )
    parser.add_argument(
        "--max-episodes-per-case",
        type=int,
        default=DEFAULT_MAX_EPISODES_PER_CASE,
        help="Deprecated compatibility flag. Ignored by the mixed case-pool trainer.",
    )
    parser.add_argument(
        "--eval-every-episodes-per-case",
        type=int,
        default=10,
        help="Run validation after this many average sampled episodes per training case in the mixed pool.",
    )
    parser.add_argument(
        "--eval-freq-timesteps",
        type=int,
        default=None,
        help=(
            "Run validation every N environment timesteps. Overrides --eval-every-episodes-per-case when set. "
            "When omitted, distributed mode defaults to every 4 rollout iterations."
        ),
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=None,
        help=(
            "PPO rollout horizon per environment. Defaults to 256 in single-process mode, "
            "or auto-resolves in distributed mode to keep the aggregate rollout near 3840 timesteps."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="PPO minibatch size. Defaults to 64 in single-process mode or 32 in distributed mode.",
    )
    parser.add_argument("--n-epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--final-learning-rate", type=float, default=5e-5)
    parser.add_argument("--disable-lr-decay", action="store_true")
    parser.add_argument("--ent-coef", type=float, default=0.02)
    parser.add_argument("--clip-range", type=float, default=0.15)
    parser.add_argument(
        "--target-kl",
        type=float,
        default=0.02,
        help="Early-stop PPO epochs when approximate KL grows too quickly. Set <= 0 to disable.",
    )
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20260414)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--surrogate-device",
        type=str,
        default=None,
        help="Device for StructGNN surrogate inference. Defaults to --device.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help=(
            "Optional case-graph dataset root for RL environments. "
            "Defaults to the repo-local asset root when available, otherwise falls back to the case manifest/default search."
        ),
    )
    parser.add_argument(
        "--dataset-prefix",
        type=str,
        default=None,
        help="Optional case-graph dataset prefix relative to --dataset-root. Overrides the manifest/default prefix when set.",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help=(
            "Number of parallel environments. Defaults to 8 in single-process mode, "
            "or 12 environments per rollout worker in distributed mode."
        ),
    )
    parser.add_argument(
        "--rollout-worker-devices",
        type=str,
        nargs="+",
        default=None,
        help=(
            "Optional distributed rollout worker devices, e.g. --rollout-worker-devices cuda:0 cuda:1. "
            "When omitted, the trainer auto-uses up to 4 visible CUDA devices unless --single-process is set. "
            "A single specified device is accepted and runs through the single-process PPO path. "
            "Each resolved device hosts an independent rollout worker and the main process performs the PPO update on --device."
        ),
    )
    parser.add_argument(
        "--single-process",
        action="store_true",
        help="Disable auto multi-GPU rollout worker detection and force the legacy single-process PPO path.",
    )
    parser.add_argument(
        "--sampling-mode",
        type=str,
        default=DEFAULT_SAMPLING_MODE,
        choices=("random", "sequential"),
        help="Case sampling for episode resets inside the shared pool. 'random' is the recommended mixed-training default.",
    )
    parser.add_argument(
        "--case-ids",
        type=int,
        nargs="+",
        default=None,
        help="Restrict training to the provided case ids. Defaults to all available cases.",
    )
    parser.add_argument(
        "--case-manifest",
        type=Path,
        default=None,
        help=(
            "Optional JSON manifest with deduplicated case ids and a reference_initial_sizing override. "
            f"If omitted and the default manifest exists at {DEFAULT_CASE_MANIFEST_PATH}, it will be used automatically."
        ),
    )
    parser.add_argument(
        "--initial-sizing-mode",
        type=str,
        default="random_feasible",
        choices=("reference", "random_feasible"),
        help="Reset mode for the wrapped single-case environment. 'random_feasible' samples a new legal initial sizing on every reset.",
    )
    parser.add_argument(
        "--case-convergence-patience",
        type=int,
        default=DEFAULT_CASE_CONVERGENCE_PATIENCE,
        help="Deprecated compatibility flag. Ignored by the mixed case-pool trainer.",
    )
    parser.add_argument(
        "--case-convergence-min-delta",
        type=float,
        default=DEFAULT_CASE_CONVERGENCE_MIN_DELTA,
        help="Deprecated compatibility flag. Ignored by the mixed case-pool trainer.",
    )
    parser.add_argument(
        "--case-convergence-eval-episodes",
        type=int,
        default=DEFAULT_CASE_CONVERGENCE_EVAL_EPISODES,
        help="Deprecated compatibility flag. Ignored by the mixed case-pool trainer.",
    )
    parser.add_argument(
        "--disable-eval",
        action="store_true",
        help="Skip validation callbacks and post-training checkpoint evaluation. Useful when only the final training policy matters.",
    )
    parser.add_argument(
        "--val-case-count",
        type=int,
        default=None,
        help="Limit validation to a deterministic evenly spaced subset of the resolved validation cases. Training cases stay unchanged.",
    )
    parser.add_argument(
        "--snapshot-every-timesteps",
        type=int,
        default=None,
        help=(
            "When > 0, save a checkpoint and deterministic policy summary every N environment timesteps. "
            "When omitted, distributed mode defaults to every 4 rollout iterations and single-process mode keeps snapshots disabled."
        ),
    )
    parser.add_argument(
        "--snapshot-keep-last",
        type=int,
        default=3,
        help="Maximum number of snapshot checkpoints to keep when periodic snapshots are enabled.",
    )
    add_reward_config_arguments(parser)
    parser.add_argument("--encoder-hidden-dim", type=int, default=512)
    parser.add_argument("--encoder-steps", type=int, default=0)
    parser.add_argument("--group-embedding-dim", type=int, default=24)
    parser.add_argument("--group-identity-dim", type=int, default=8)
    parser.add_argument("--decision-embedding-dim", type=int, default=16)
    parser.add_argument("--dropout-p", type=float, default=0.0)
    parser.add_argument("--head-depth", type=int, default=DEFAULT_HEAD_DEPTH)
    parser.add_argument("--head-init-dim", type=int, default=DEFAULT_HEAD_INIT_DIM)
    parser.add_argument("--head-final-dim", type=int, default=DEFAULT_HEAD_FINAL_DIM)
    parser.add_argument("--head-dim-round", type=int, default=DEFAULT_HEAD_DIM_ROUND)
    parser.add_argument(
        "--policy-head-dims",
        type=int,
        nargs="+",
        default=None,
        help="Explicit policy head dims. Overrides the shared --head-* schedule. List length controls depth.",
    )
    parser.add_argument(
        "--value-head-dims",
        type=int,
        nargs="+",
        default=None,
        help="Explicit value head dims. Overrides the shared --head-* schedule. List length controls depth.",
    )
    parser.add_argument("--tune-hyperparams", action="store_true")
    parser.add_argument("--tune-trials", type=int, default=20)
    parser.add_argument("--tune-timesteps", type=int, default=8192)
    parser.add_argument("--tune-study-name", type=str, default="masked_ppo_case_pool_tuning")
    parser.add_argument("--tune-storage", type=str, default=None)
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Optional checkpoint path created by this script. When set, learn() continues from that checkpoint with the current case-pool env.",
    )
    parser.add_argument("--save-dir", type=Path, default=PROJECT_ROOT / "outputs" / "masked_ppo_case_pool")
    parser.add_argument("--save-name", type=str, default="masked_ppo_case_pool")
    return parser.parse_args(argv)


def _normalize_requested_case_ids(case_ids: Sequence[int] | None) -> tuple[int, ...] | None:
    if case_ids is None:
        return None
    normalized: list[int] = []
    seen: set[int] = set()
    for case_id in case_ids:
        value = int(case_id)
        if value in seen:
            continue
        normalized.append(value)
        seen.add(value)
    if not normalized:
        raise ValueError("--case-ids must contain at least one case.")
    return tuple(normalized)


def _resolve_case_pool(
    surrogate: StructGNNSurrogate,
    requested_case_ids: Sequence[int] | None = None,
    case_manifest_path: Path | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], dict[str, Any], dict[str, Any] | None]:
    if case_manifest_path is not None:
        if requested_case_ids is not None:
            raise ValueError("--case-manifest cannot be combined with --case-ids.")
        resolved_manifest = resolve_case_pool_manifest(case_manifest_path)
        manifest_payload = resolved_manifest.manifest
        all_case_ids = resolved_manifest.all_case_ids
        train_case_ids = resolved_manifest.train_case_ids
        val_case_ids = resolved_manifest.val_case_ids
        split_manifest = {
            "case_source": "case_manifest",
            "case_manifest_path": str(resolved_manifest.path),
            "case_manifest_version": int(manifest_payload.get("manifest_version", 0)),
            "split_mode": str(manifest_payload.get("split_mode", "full_overlap")),
            "split_seed": manifest_payload.get("split_seed"),
            "allow_train_val_overlap": bool(manifest_payload.get("allow_train_val_overlap", True)),
            "all_case_ids": [int(case_id) for case_id in all_case_ids],
            "train_case_ids": [int(case_id) for case_id in train_case_ids],
            "val_case_ids": [int(case_id) for case_id in val_case_ids],
            "requested_case_ids": manifest_payload.get("requested_case_ids"),
            "total_case_count": int(manifest_payload.get("unique_case_count", len(all_case_ids))),
            "train_case_count": int(len(train_case_ids)),
            "val_case_count": int(len(val_case_ids)),
            "source_case_count": int(manifest_payload.get("source_case_count", len(all_case_ids))),
            "unique_case_count": int(manifest_payload.get("unique_case_count", len(all_case_ids))),
            "duplicate_case_count": int(manifest_payload.get("duplicate_case_count", 0)),
            "reference_sizing_mode": manifest_payload.get("reference_sizing_mode"),
            "reference_initial_sizing": resolved_manifest.reference_initial_sizing,
        }
        return (
            all_case_ids,
            train_case_ids,
            val_case_ids,
            split_manifest,
            resolved_manifest.reference_initial_sizing,
        )

    available_case_ids = tuple(int(case_id) for case_id in surrogate.available_case_ids())
    normalized_case_ids = _normalize_requested_case_ids(requested_case_ids)
    if normalized_case_ids is None:
        all_case_ids = available_case_ids
        case_source = "all_available_cases"
    else:
        missing_case_ids = sorted(set(normalized_case_ids) - set(available_case_ids))
        if missing_case_ids:
            raise ValueError(f"Requested case ids are unavailable: {missing_case_ids}.")
        all_case_ids = normalized_case_ids
        case_source = "cli_case_ids"
    manifest = {
        "case_source": case_source,
        "split_mode": "full_overlap",
        "split_seed": None,
        "allow_train_val_overlap": True,
        "all_case_ids": [int(case_id) for case_id in all_case_ids],
        "train_case_ids": [int(case_id) for case_id in all_case_ids],
        "val_case_ids": [int(case_id) for case_id in all_case_ids],
        "requested_case_ids": (
            [int(case_id) for case_id in normalized_case_ids]
            if normalized_case_ids is not None
            else None
        ),
        "total_case_count": int(len(all_case_ids)),
        "train_case_count": int(len(all_case_ids)),
        "val_case_count": int(len(all_case_ids)),
        "case_manifest_path": None,
        "reference_sizing_mode": None,
        "reference_initial_sizing": None,
    }
    return all_case_ids, all_case_ids, all_case_ids, manifest, None


def _resolve_default_case_manifest_path() -> Path | None:
    for candidate in (DEFAULT_CASE_MANIFEST_PATH, DEFAULT_CASE_MANIFEST_FALLBACK_PATH):
        if candidate.exists():
            return candidate.resolve()
    return None


def _resolve_dataset_root(
    args: argparse.Namespace,
    case_manifest: ResolvedCasePoolManifest | None,
) -> Path:
    if args.dataset_root is not None:
        return args.dataset_root.resolve(strict=False)
    if case_manifest is not None and case_manifest.dataset_root is not None:
        return case_manifest.dataset_root.resolve(strict=False)
    return Path(DEFAULT_DATASET_ROOT).resolve(strict=False)


def _resolve_dataset_prefix(
    args: argparse.Namespace,
    case_manifest: ResolvedCasePoolManifest | None,
) -> str | None:
    if args.dataset_prefix is not None:
        value = str(args.dataset_prefix).strip()
        return value or None
    if case_manifest is not None and case_manifest.dataset_prefix:
        value = str(case_manifest.dataset_prefix).strip()
        return value or None
    value = str(DEFAULT_DATASET_PREFIX).strip()
    return value or None


def _resolve_training_budget(
    total_timesteps: int | None,
    episodes_per_case: int,
    train_case_count: int,
) -> tuple[int, int, float]:
    if total_timesteps is not None:
        resolved_total_timesteps = int(total_timesteps)
        if resolved_total_timesteps <= 0:
            raise ValueError("--total-timesteps must be > 0.")
        resolved_total_episodes = max(1, math.ceil(resolved_total_timesteps / ACTION_DIM))
        return resolved_total_timesteps, resolved_total_episodes, float(resolved_total_episodes / train_case_count)

    resolved_episodes_per_case = int(episodes_per_case)
    if resolved_episodes_per_case <= 0:
        raise ValueError("--episodes-per-case must be > 0 when --total-timesteps is not set.")
    resolved_total_episodes = int(resolved_episodes_per_case * train_case_count)
    return int(resolved_total_episodes * ACTION_DIM), resolved_total_episodes, float(resolved_episodes_per_case)


def _resolve_eval_freq_timesteps(eval_every_episodes_per_case: int, train_case_count: int) -> int:
    value = int(eval_every_episodes_per_case)
    if value <= 0:
        return 0
    return int(value * train_case_count * ACTION_DIM)


def _resolve_requested_eval_freq_timesteps(
    eval_freq_timesteps: int | None,
    eval_every_episodes_per_case: int,
    train_case_count: int,
) -> int:
    if eval_freq_timesteps is not None:
        value = int(eval_freq_timesteps)
        if value <= 0:
            raise ValueError("--eval-freq-timesteps must be > 0 when set.")
        return value
    return _resolve_eval_freq_timesteps(
        eval_every_episodes_per_case=eval_every_episodes_per_case,
        train_case_count=train_case_count,
    )


def _select_analysis_case_ids(case_ids: tuple[int, ...], max_cases: int = DEFAULT_ANALYSIS_CASE_COUNT) -> tuple[int, ...]:
    if not case_ids:
        raise ValueError("case_ids must contain at least one case for analysis.")
    resolved_max_cases = max(1, int(max_cases))
    if resolved_max_cases >= len(case_ids):
        return case_ids
    if resolved_max_cases == 1:
        return (int(case_ids[0]),)

    last_index = int(len(case_ids) - 1)
    selected: list[int] = []
    seen: set[int] = set()
    for analysis_index in range(resolved_max_cases):
        case_index = int(round((last_index * analysis_index) / float(resolved_max_cases - 1)))
        case_id = int(case_ids[case_index])
        if case_id in seen:
            continue
        selected.append(case_id)
        seen.add(case_id)
    for case_id in case_ids:
        if len(selected) >= resolved_max_cases:
            break
        value = int(case_id)
        if value in seen:
            continue
        selected.append(value)
        seen.add(value)
    return tuple(selected)


def _limit_validation_case_ids(case_ids: tuple[int, ...], requested_count: int | None) -> tuple[int, ...]:
    if requested_count is None:
        return case_ids
    value = int(requested_count)
    if value <= 0:
        raise ValueError("--val-case-count must be > 0 when set.")
    if value >= len(case_ids):
        return case_ids
    total = int(len(case_ids))
    return tuple(int(case_ids[(index * total) // value]) for index in range(value))


def _deprecated_curriculum_settings(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "ignored": True,
        "max_episodes_per_case": int(args.max_episodes_per_case),
        "case_convergence_patience": int(args.case_convergence_patience),
        "case_convergence_min_delta": float(args.case_convergence_min_delta),
        "case_convergence_eval_episodes": int(args.case_convergence_eval_episodes),
    }


def _make_surrogate(
    device: str,
    *,
    dataset_root: str | Path | None = None,
    dataset_prefix: str | None = None,
) -> StructGNNSurrogate:
    surrogate_kwargs: dict[str, Any] = {"device": device}
    if dataset_root is not None:
        surrogate_kwargs["dataset_root"] = dataset_root
    if dataset_prefix:
        surrogate_kwargs["dataset_prefix"] = dataset_prefix
    return StructGNNSurrogate(**surrogate_kwargs)


def _linear_schedule(initial_value: float, final_value: float):
    initial = float(initial_value)
    final = float(final_value)

    def _schedule(progress_remaining: float) -> float:
        return final + (initial - final) * float(progress_remaining)

    return _schedule


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _build_reward_config(args: argparse.Namespace) -> RewardConfig:
    return build_reward_config_from_args(args)


def _normalize_rollout_worker_devices(values: Sequence[str] | None) -> tuple[str, ...]:
    if values is None:
        return ()
    normalized: list[str] = []
    for raw_value in values:
        for fragment in str(raw_value).split(","):
            device = fragment.strip()
            if device:
                normalized.append(device)
    return tuple(normalized)


def _auto_rollout_worker_devices() -> tuple[str, ...]:
    if not th.cuda.is_available():
        return ()
    visible_devices = min(int(th.cuda.device_count()), int(DEFAULT_AUTO_ROLLOUT_WORKER_LIMIT))
    if visible_devices < 2:
        return ()
    return tuple(f"cuda:{device_index}" for device_index in range(visible_devices))


def _resolve_distributed_default_n_steps(num_envs: int) -> int:
    resolved_num_envs = int(num_envs)
    if resolved_num_envs <= 0:
        raise ValueError("--num-envs must be > 0.")
    target = float(DEFAULT_DISTRIBUTED_TARGET_ROLLOUT_BATCH) / float(resolved_num_envs)
    return max(32, int(math.ceil(target)))


def _resolve_runtime_training_defaults(args: argparse.Namespace) -> tuple[tuple[str, ...], bool]:
    requested_rollout_worker_devices = _normalize_rollout_worker_devices(args.rollout_worker_devices)
    if args.single_process and requested_rollout_worker_devices:
        raise ValueError("--single-process cannot be combined with --rollout-worker-devices.")
    if requested_rollout_worker_devices:
        rollout_worker_devices = requested_rollout_worker_devices
    elif args.single_process:
        rollout_worker_devices = ()
    else:
        rollout_worker_devices = _auto_rollout_worker_devices()

    distributed_rollout_enabled = len(rollout_worker_devices) >= 2

    if args.total_timesteps is None:
        args.total_timesteps = DEFAULT_TOTAL_TIMESTEPS
    if args.num_envs is None:
        args.num_envs = (
            DEFAULT_DISTRIBUTED_ENVS_PER_WORKER * len(rollout_worker_devices)
            if distributed_rollout_enabled
            else DEFAULT_SINGLE_PROCESS_NUM_ENVS
        )
    if args.n_steps is None:
        args.n_steps = (
            _resolve_distributed_default_n_steps(args.num_envs)
            if distributed_rollout_enabled
            else DEFAULT_SINGLE_PROCESS_N_STEPS
        )
    if args.batch_size is None:
        args.batch_size = (
            DEFAULT_DISTRIBUTED_BATCH_SIZE
            if distributed_rollout_enabled
            else DEFAULT_SINGLE_PROCESS_BATCH_SIZE
        )
    if args.eval_freq_timesteps is None and distributed_rollout_enabled:
        args.eval_freq_timesteps = (
            int(args.num_envs)
            * int(args.n_steps)
            * int(DEFAULT_DISTRIBUTED_AUTO_EVAL_ROLLOUTS)
        )
    if args.snapshot_every_timesteps is None:
        args.snapshot_every_timesteps = (
            int(args.num_envs)
            * int(args.n_steps)
            * int(DEFAULT_DISTRIBUTED_AUTO_SNAPSHOT_ROLLOUTS)
            if distributed_rollout_enabled
            else 0
        )
    return rollout_worker_devices, distributed_rollout_enabled


def _resolve_target_kl(value: float | None) -> float | None:
    if value is None:
        return None
    resolved = float(value)
    return resolved if resolved > 0.0 else None


def _round_head_dim(value: float, round_to: int) -> int:
    multiple = max(int(round_to), 1)
    rounded = int(round(float(value) / float(multiple))) * multiple
    return max(int(multiple), int(rounded))


def _scheduled_head_dims(
    *,
    depth: int,
    initial_dim: int,
    final_dim: int,
    round_to: int,
) -> tuple[int, ...]:
    resolved_depth = int(depth)
    if resolved_depth <= 0:
        raise ValueError("--head-depth must be > 0.")
    start_dim = int(initial_dim)
    end_dim = int(final_dim)
    if start_dim <= 0 or end_dim <= 0:
        raise ValueError("--head-init-dim and --head-final-dim must be > 0.")
    if start_dim < end_dim:
        start_dim, end_dim = end_dim, start_dim
    if resolved_depth == 1:
        return (int(start_dim),)
    dims: list[int] = []
    for layer_index in range(resolved_depth):
        alpha = float(layer_index) / float(resolved_depth - 1)
        interpolated = float(start_dim) + (float(end_dim) - float(start_dim)) * alpha
        dims.append(_round_head_dim(interpolated, round_to))
    dims[0] = _round_head_dim(start_dim, round_to)
    dims[-1] = _round_head_dim(end_dim, round_to)
    for layer_index in range(1, len(dims)):
        dims[layer_index] = min(dims[layer_index], dims[layer_index - 1])
    return tuple(int(value) for value in dims)


def _normalize_head_dims(values: Sequence[int], *, argument_name: str) -> tuple[int, ...]:
    dims = tuple(int(value) for value in values)
    if len(dims) == 0:
        raise ValueError(f"{argument_name} must contain at least one layer width.")
    if any(int(value) <= 0 for value in dims):
        raise ValueError(f"{argument_name} must contain only positive integers.")
    return dims


def _resolve_head_dims(args: argparse.Namespace) -> tuple[tuple[int, ...], tuple[int, ...]]:
    scheduled_dims = _scheduled_head_dims(
        depth=int(args.head_depth),
        initial_dim=int(args.head_init_dim),
        final_dim=int(args.head_final_dim),
        round_to=int(args.head_dim_round),
    )
    policy_dims = (
        _normalize_head_dims(args.policy_head_dims, argument_name="--policy-head-dims")
        if args.policy_head_dims is not None
        else None
    )
    value_dims = (
        _normalize_head_dims(args.value_head_dims, argument_name="--value-head-dims")
        if args.value_head_dims is not None
        else None
    )
    if policy_dims is None and value_dims is None:
        return scheduled_dims, scheduled_dims
    if policy_dims is None:
        return value_dims, value_dims
    if value_dims is None:
        return policy_dims, policy_dims
    return policy_dims, value_dims


def _build_policy_kwargs(args: argparse.Namespace, *, encoder_steps: int) -> tuple[dict[str, Any], tuple[int, ...], tuple[int, ...]]:
    policy_head_dims, value_head_dims = _resolve_head_dims(args)
    return (
        build_masked_ppo_policy_kwargs(
            num_edge_groups=ACTION_DIM,
            encoder_hidden_dim=args.encoder_hidden_dim,
            encoder_steps=encoder_steps,
            group_embedding_dim=args.group_embedding_dim,
            group_identity_dim=args.group_identity_dim,
            decision_embedding_dim=args.decision_embedding_dim,
            dropout_p=args.dropout_p,
            policy_head_dims=policy_head_dims,
            value_head_dims=value_head_dims,
        ),
        policy_head_dims,
        value_head_dims,
    )


def _sample_tuned_hyperparams(trial, args: argparse.Namespace) -> dict[str, Any]:
    learning_rate = float(trial.suggest_float("learning_rate", 5e-5, 2e-4, log=True))
    final_learning_rate = float(
        trial.suggest_float("final_learning_rate", 2e-5, max(learning_rate, 2.1e-5), log=True),
    )
    if final_learning_rate > learning_rate:
        final_learning_rate = learning_rate
    return {
        "learning_rate": learning_rate,
        "final_learning_rate": float(final_learning_rate),
        "ent_coef": float(trial.suggest_float("ent_coef", 5e-3, 5e-2, log=True)),
        "clip_range": float(trial.suggest_float("clip_range", 0.1, 0.25)),
        "target_kl": float(trial.suggest_float("target_kl", 0.01, 0.04)),
        "gae_lambda": float(trial.suggest_float("gae_lambda", 0.92, 0.98)),
        "n_epochs": int(trial.suggest_int("n_epochs", 3, 6)),
        "use_lr_decay": bool(trial.suggest_categorical("use_lr_decay", [True, False])),
        "head_depth": int(trial.suggest_int("head_depth", 5, 8)),
        "head_init_dim": int(trial.suggest_categorical("head_init_dim", [768, 1024, 1280])),
        "head_final_dim": int(trial.suggest_categorical("head_final_dim", [128, 192, 256])),
    }


def _apply_tuned_hyperparams(args: argparse.Namespace, params: Mapping[str, Any]) -> None:
    if "learning_rate" in params:
        args.learning_rate = float(params["learning_rate"])
    if "final_learning_rate" in params:
        args.final_learning_rate = float(params["final_learning_rate"])
    if "ent_coef" in params:
        args.ent_coef = float(params["ent_coef"])
    if "clip_range" in params:
        args.clip_range = float(params["clip_range"])
    if "target_kl" in params:
        args.target_kl = float(params["target_kl"])
    if "gae_lambda" in params:
        args.gae_lambda = float(params["gae_lambda"])
    if "n_epochs" in params:
        args.n_epochs = int(params["n_epochs"])
    if "use_lr_decay" in params:
        args.disable_lr_decay = not bool(params["use_lr_decay"])
    if "head_depth" in params:
        args.head_depth = int(params["head_depth"])
    if "head_init_dim" in params:
        args.head_init_dim = int(params["head_init_dim"])
    if "head_final_dim" in params:
        args.head_final_dim = int(params["head_final_dim"])
    if any(key in params for key in ("head_depth", "head_init_dim", "head_final_dim")):
        args.policy_head_dims = None
        args.value_head_dims = None


def run_optuna_tuning(
    *,
    args: argparse.Namespace,
    train_case_ids: tuple[int, ...],
    val_case_ids: tuple[int, ...],
    padding_spec: GraphPaddingSpec,
    surrogate_device: str,
    dataset_root: str | Path | None,
    dataset_prefix: str | None,
    reward_config: RewardConfig,
    reference_initial_sizing: Mapping[str, Any] | None,
    initial_sizing_mode: str,
    encoder_steps: int,
) -> dict[str, Any]:
    try:
        import optuna
    except ImportError as err:
        raise ModuleNotFoundError("Optuna is required when --tune-hyperparams is set. Install it with: pip install optuna") from err

    tune_timesteps = max(int(args.tune_timesteps), ACTION_DIM)

    def _objective(trial) -> float:
        params = _sample_tuned_hyperparams(trial, args)
        trial_args = argparse.Namespace(**vars(args).copy())
        _apply_tuned_hyperparams(trial_args, params)
        trial_policy_kwargs, _, _ = _build_policy_kwargs(trial_args, encoder_steps=encoder_steps)
        trial_vec_env = DummyVecEnv(
            [
                make_case_pool_env(
                    case_ids=train_case_ids,
                    padding_spec=padding_spec,
                    seed=int(args.seed) + trial.number * 1000,
                    rank=rank,
                    surrogate_device=surrogate_device,
                    dataset_root=dataset_root,
                    dataset_prefix=dataset_prefix,
                    sampling_mode=args.sampling_mode,
                    reward_config=reward_config,
                    reference_initial_sizing=reference_initial_sizing,
                    initial_sizing_mode=args.initial_sizing_mode,
                )
                for rank in range(args.num_envs)
            ]
        )
        trial_vec_env = VecMonitor(trial_vec_env)
        try:
            trial_model = MaskablePPO(
                policy=GroupConditionedMaskableMultiInputActorCriticPolicy,
                env=trial_vec_env,
                learning_rate=(
                    _linear_schedule(float(params["learning_rate"]), float(params["final_learning_rate"]))
                    if bool(params["use_lr_decay"])
                    else float(params["learning_rate"])
                ),
                n_steps=trial_args.n_steps,
                batch_size=trial_args.batch_size,
                n_epochs=int(params["n_epochs"]),
                gamma=trial_args.gamma,
                ent_coef=float(params["ent_coef"]),
                clip_range=float(params["clip_range"]),
                target_kl=_resolve_target_kl(params["target_kl"]),
                gae_lambda=float(params["gae_lambda"]),
                vf_coef=trial_args.vf_coef,
                max_grad_norm=trial_args.max_grad_norm,
                seed=int(args.seed) + trial.number,
                device=trial_args.device,
                verbose=0,
                policy_kwargs=trial_policy_kwargs,
            )
            trial_model.learn(total_timesteps=tune_timesteps)
            metrics = evaluate_shared_policy(
                model=trial_model,
                case_ids=val_case_ids,
                padding_spec=padding_spec,
                surrogate_device=surrogate_device,
                gamma=args.gamma,
                seed=int(args.seed) + trial.number * 2000,
                reward_config=reward_config,
                reference_initial_sizing=reference_initial_sizing,
                initial_sizing_mode=initial_sizing_mode,
                dataset_root=dataset_root,
                dataset_prefix=dataset_prefix,
            )
            selection_score = float(metrics["selection_key"]["selection_score"])
            selection_tier = float(metrics["selection_key"]["selection_tier"])
            selection_primary_score = float(metrics["selection_key"]["selection_primary_score"])
            selection_threshold = float(metrics["selection_key"]["selection_threshold"])
            trial.set_user_attr("selection_score", selection_score)
            trial.set_user_attr("selection_tier", selection_tier)
            trial.set_user_attr("selection_primary_score", selection_primary_score)
            trial.set_user_attr("selection_threshold", selection_threshold)
            trial.set_user_attr("feasible_rate", float(metrics["feasible_rate"]))
            trial.set_user_attr("mean_normalized_volume", float(metrics["mean_normalized_volume"]))
            return selection_score
        finally:
            trial_vec_env.close()

    storage = str(args.tune_storage).strip() if args.tune_storage else None
    study = optuna.create_study(
        direction="maximize",
        study_name=str(args.tune_study_name),
        storage=storage,
        load_if_exists=storage is not None,
    )
    study.optimize(_objective, n_trials=max(int(args.tune_trials), 1))
    return {
        "best_params": dict(study.best_trial.params),
        "best_value": float(study.best_value),
        "trial_count": int(len(study.trials)),
        "study_name": str(args.tune_study_name),
        "tune_timesteps": int(tune_timesteps),
        "best_user_attrs": dict(study.best_trial.user_attrs),
    }


def _is_new_best(
    current_selection_key: tuple[float, float],
    best_selection_key: tuple[float, float] | None,
    best_model_path: Path,
) -> bool:
    return (
        best_selection_key is None
        or current_selection_key > best_selection_key
        or not best_model_path.exists()
    )


def _append_eval_record(
    history_path: Path,
    *,
    num_timesteps: int,
    eval_index: int,
    metrics: dict[str, Any],
    is_new_best: bool,
    source: str,
    model_path: Path | None = None,
) -> None:
    record = {
        "num_timesteps": int(num_timesteps),
        "eval_index": int(eval_index),
        "is_new_best": bool(is_new_best),
        "source": str(source),
        **metrics,
    }
    if model_path is not None:
        record["model_path"] = str(model_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _serialize_candidate(candidate: int | tuple[int, int]) -> int | list[int]:
    if isinstance(candidate, tuple):
        return [int(value) for value in candidate]
    return int(candidate)


def _build_action_record(action_index: int, candidate_index: int) -> dict[str, Any]:
    spec = action_spec(action_index)
    candidate = action_candidates(action_index)[candidate_index]
    record = {
        "action_index": int(action_index),
        "action_name": str(spec.name),
        "kind": str(spec.kind),
        "group_id": int(spec.group_id),
        "position": str(spec.position),
        "candidate_index": int(candidate_index),
        "selected_candidate": _serialize_candidate(candidate),
    }
    if spec.kind == "column":
        record["selected_column_mm"] = int(candidate)
    else:
        record["selected_beam_section_mm"] = [int(value) for value in candidate]
    return record


def _build_action_diversity(action_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    column_values = sorted(
        {
            int(record["selected_column_mm"])
            for record in action_records
            if str(record["kind"]) == "column"
        },
    )
    beam_values = sorted(
        {
            tuple(int(value) for value in record["selected_beam_section_mm"])
            for record in action_records
            if str(record["kind"]) == "beam"
        },
    )
    return {
        "column_unique_count": int(len(column_values)),
        "column_unique_mm_values": [int(value) for value in column_values],
        "beam_unique_count": int(len(beam_values)),
        "beam_unique_sections_mm": [[int(width), int(depth)] for width, depth in beam_values],
    }


def summarize_policy_rollout(
    *,
    model: MaskablePPO,
    case_id: int,
    padding_spec: GraphPaddingSpec,
    surrogate_device: str,
    dataset_root: str | Path | None,
    dataset_prefix: str | None,
    reward_config: RewardConfig,
    reference_initial_sizing: Mapping[str, Any] | None,
    initial_sizing_mode: str,
    seed: int,
) -> dict[str, Any]:
    env = MaskedDiscreteSizingCasePoolEnv(
        case_ids=(int(case_id),),
        surrogate=_make_surrogate(
            device=surrogate_device,
            dataset_root=dataset_root,
            dataset_prefix=dataset_prefix,
        ),
        reward_config=reward_config,
        reference_initial_sizing=reference_initial_sizing,
        padding_spec=padding_spec,
        sampling_mode="sequential",
        initial_sizing_mode=initial_sizing_mode,
    )
    observation, reset_info = env.reset(seed=seed, options={"case_id": int(case_id)})
    terminated = False
    truncated = False
    step_records: list[dict[str, Any]] = []
    final_info: dict[str, Any] | None = None

    while not (terminated or truncated):
        current_action_index = int(len(step_records))
        action, _ = model.predict(
            observation,
            deterministic=True,
            action_masks=env.action_masks(),
        )
        action_value = int(action)
        observation, reward, terminated, truncated, info = env.step(action_value)
        action_record = _build_action_record(current_action_index, action_value)
        action_record["reward"] = float(reward)
        step_records.append(action_record)
        final_info = info

    if final_info is None:
        raise RuntimeError(f"Policy rollout for case {case_id} did not produce a final info dictionary.")

    return {
        "case_id": int(case_id),
        "initial_sizing_mode": str(initial_sizing_mode),
        "initial_sizing": dict(reset_info["sizing"]),
        "initial_performance": dict(reset_info["performance"]),
        "final_sizing": dict(final_info["sizing"]),
        "final_performance": dict(final_info["performance"]),
        "selected_actions": [int(value) for value in final_info["selected_actions"]],
        "action_records": step_records,
        "action_diversity": _build_action_diversity(step_records),
    }


def summarize_policy_rollouts(
    *,
    model: MaskablePPO,
    case_ids: Sequence[int],
    padding_spec: GraphPaddingSpec,
    surrogate_device: str,
    dataset_root: str | Path | None,
    dataset_prefix: str | None,
    reward_config: RewardConfig,
    reference_initial_sizing: Mapping[str, Any] | None,
    initial_sizing_mode: str,
    seed: int,
) -> list[dict[str, Any]]:
    rollouts: list[dict[str, Any]] = []
    for offset, case_id in enumerate(case_ids):
        rollouts.append(
            summarize_policy_rollout(
                model=model,
                case_id=int(case_id),
                padding_spec=padding_spec,
                surrogate_device=surrogate_device,
                dataset_root=dataset_root,
                dataset_prefix=dataset_prefix,
                reward_config=reward_config,
                reference_initial_sizing=reference_initial_sizing,
                initial_sizing_mode=initial_sizing_mode,
                seed=int(seed) + offset,
            ),
        )
    return rollouts


def build_policy_analysis_payload(
    *,
    model: MaskablePPO,
    case_ids: Sequence[int],
    padding_spec: GraphPaddingSpec,
    surrogate_device: str,
    dataset_root: str | Path | None,
    dataset_prefix: str | None,
    reward_config: RewardConfig,
    reference_initial_sizing: Mapping[str, Any] | None,
    initial_sizing_mode: str,
    seed: int,
    analysis_note: str,
) -> dict[str, Any]:
    resolved_case_ids = tuple(int(case_id) for case_id in case_ids)
    return {
        "analysis_case_ids": [int(case_id) for case_id in resolved_case_ids],
        "analysis_note": str(analysis_note),
        "case_summaries": summarize_policy_rollouts(
            model=model,
            case_ids=resolved_case_ids,
            padding_spec=padding_spec,
            surrogate_device=surrogate_device,
            dataset_root=dataset_root,
            dataset_prefix=dataset_prefix,
            reward_config=reward_config,
            reference_initial_sizing=reference_initial_sizing,
            initial_sizing_mode=initial_sizing_mode,
            seed=seed,
        ),
    }


def make_case_pool_env(
    case_ids: tuple[int, ...],
    padding_spec: GraphPaddingSpec,
    seed: int,
    rank: int,
    surrogate_device: str,
    dataset_root: str | Path | None,
    dataset_prefix: str | None,
    sampling_mode: str,
    reward_config: RewardConfig,
    reference_initial_sizing: Mapping[str, Any] | None,
    initial_sizing_mode: str,
):
    def _factory():
        env = MaskedDiscreteSizingCasePoolEnv(
            case_ids=case_ids,
            surrogate=_make_surrogate(
                device=surrogate_device,
                dataset_root=dataset_root,
                dataset_prefix=dataset_prefix,
            ),
            reward_config=reward_config,
            reference_initial_sizing=reference_initial_sizing,
            padding_spec=padding_spec,
            sampling_mode=sampling_mode,
            initial_sizing_mode=initial_sizing_mode,
        )
        env.reset(seed=seed + rank)
        return env

    return _factory


def _evaluate_checkpoint(
    model_path: Path,
    *,
    train_case_ids: tuple[int, ...],
    val_case_ids: tuple[int, ...],
    padding_spec: GraphPaddingSpec,
    surrogate_device: str,
    dataset_root: str | Path | None,
    dataset_prefix: str | None,
    gamma: float,
    seed: int,
    device: str,
    reward_config: RewardConfig,
    reference_initial_sizing: Mapping[str, Any] | None,
    initial_sizing_mode: str,
) -> dict[str, Any]:
    model = MaskablePPO.load(str(model_path), device=device)
    return {
        "model_path": str(model_path),
        "train_summary": evaluate_shared_policy(
            model=model,
            case_ids=train_case_ids,
            padding_spec=padding_spec,
            surrogate_device=surrogate_device,
            gamma=gamma,
            seed=seed + 20_000,
            reward_config=reward_config,
            reference_initial_sizing=reference_initial_sizing,
            initial_sizing_mode=initial_sizing_mode,
            dataset_root=dataset_root,
            dataset_prefix=dataset_prefix,
        ),
        "val_summary": evaluate_shared_policy(
            model=model,
            case_ids=val_case_ids,
            padding_spec=padding_spec,
            surrogate_device=surrogate_device,
            gamma=gamma,
            seed=seed + 40_000,
            reward_config=reward_config,
            reference_initial_sizing=reference_initial_sizing,
            initial_sizing_mode=initial_sizing_mode,
            dataset_root=dataset_root,
            dataset_prefix=dataset_prefix,
        ),
    }


class CasePoolEvalCallback(BaseCallback):
    def __init__(
        self,
        *,
        case_ids: tuple[int, ...],
        padding_spec: GraphPaddingSpec,
        surrogate_device: str,
        dataset_root: str | Path | None,
        dataset_prefix: str | None,
        gamma: float,
        seed: int,
        eval_freq_timesteps: int,
        history_path: Path,
        best_model_path: Path,
        reward_config: RewardConfig,
        reference_initial_sizing: Mapping[str, Any] | None,
        initial_sizing_mode: str,
        best_selection_key: tuple[float, float] | None = None,
        eval_counter: int = 0,
        last_eval_timestep: int | None = None,
        run_initial_eval: bool = True,
        run_final_eval_on_training_end: bool = True,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.case_ids = case_ids
        self.padding_spec = padding_spec
        self.surrogate_device = surrogate_device
        self.dataset_root = dataset_root
        self.dataset_prefix = dataset_prefix
        self.gamma = float(gamma)
        self.seed = int(seed)
        self.eval_freq_timesteps = int(eval_freq_timesteps)
        self.history_path = history_path
        self.best_model_path = best_model_path
        self.reward_config = reward_config
        self.reference_initial_sizing = reference_initial_sizing
        self.initial_sizing_mode = str(initial_sizing_mode)
        self.best_selection_key = best_selection_key
        self.eval_counter = int(eval_counter)
        self.last_eval_timestep = last_eval_timestep
        self.run_initial_eval = bool(run_initial_eval)
        self.run_final_eval_on_training_end = bool(run_final_eval_on_training_end)

    def _run_eval(self) -> None:
        metrics = evaluate_shared_policy(
            model=self.model,
            case_ids=self.case_ids,
            padding_spec=self.padding_spec,
            surrogate_device=self.surrogate_device,
            gamma=self.gamma,
            seed=self.seed + self.eval_counter * 1000,
            reward_config=self.reward_config,
            reference_initial_sizing=self.reference_initial_sizing,
            initial_sizing_mode=self.initial_sizing_mode,
            dataset_root=self.dataset_root,
            dataset_prefix=self.dataset_prefix,
        )
        current_selection_key = build_selection_key(metrics)
        is_new_best = _is_new_best(current_selection_key, self.best_selection_key, self.best_model_path)
        _append_eval_record(
            self.history_path,
            num_timesteps=int(self.num_timesteps),
            eval_index=int(self.eval_counter),
            metrics=metrics,
            is_new_best=is_new_best,
            source="callback",
        )

        if is_new_best:
            self.best_selection_key = current_selection_key
            self.best_model_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(self.best_model_path)

        selection_metrics = metrics["selection_key"]
        self.logger.record("eval/mean_episode_reward", float(metrics["mean_episode_reward"]))
        self.logger.record("eval/mean_discounted_reward", float(metrics["mean_discounted_reward"]))
        self.logger.record("eval/feasible_rate", float(metrics["feasible_rate"]))
        self.logger.record("eval/mean_normalized_volume", float(metrics["mean_normalized_volume"]))
        self.logger.record("eval/mean_violation_severity", float(metrics["mean_violation_severity"]))
        self.logger.record("eval/mean_torsion_ratio", float(metrics["mean_torsion_ratio"]))
        self.logger.record("eval/max_torsion_ratio", float(metrics["max_torsion_ratio"]))
        self.logger.record("eval/mean_period_ratio", float(metrics["mean_period_ratio"]))
        self.logger.record("eval/max_period_ratio", float(metrics["max_period_ratio"]))
        self.logger.record("eval/mean_max_story_drift_permille", float(metrics["mean_max_story_drift_permille"]))
        self.logger.record("eval/max_story_drift_permille", float(metrics["max_story_drift_permille"]))
        self.logger.record("eval/mean_max_column_axial_ratio", float(metrics["mean_max_column_axial_ratio"]))
        self.logger.record("eval/max_column_axial_ratio", float(metrics["max_column_axial_ratio"]))
        self.logger.record("eval/mean_max_beam_reinf_ratio", float(metrics["mean_max_beam_reinf_ratio"]))
        self.logger.record("eval/max_beam_reinf_ratio", float(metrics["max_beam_reinf_ratio"]))
        self.logger.record("eval/mean_udrift", float(metrics["mean_udrift"]))
        self.logger.record("eval/max_udrift", float(metrics["max_udrift"]))
        self.logger.record("eval/mean_ucol", float(metrics["mean_ucol"]))
        self.logger.record("eval/max_ucol", float(metrics["max_ucol"]))
        self.logger.record("eval/mean_ubeam", float(metrics["mean_ubeam"]))
        self.logger.record("eval/max_ubeam", float(metrics["max_ubeam"]))
        self.logger.record("eval/selection_score", float(selection_metrics["selection_score"]))
        self.logger.record("eval/selection_tier", float(selection_metrics["selection_tier"]))
        self.logger.record(
            "eval/selection_primary_score",
            float(selection_metrics["selection_primary_score"]),
        )
        self.logger.record("eval/selection_threshold", float(selection_metrics["selection_threshold"]))
        self.logger.record("eval/selection_feasible_rate", float(selection_metrics["feasible_rate"]))
        self.logger.record(
            "eval/selection_negative_mean_normalized_volume",
            float(selection_metrics["negative_mean_normalized_volume"]),
        )
        self.logger.record("eval/selection_mean_discounted_reward", float(selection_metrics["mean_discounted_reward"]))
        self.last_eval_timestep = int(self.num_timesteps)
        self.eval_counter += 1

    def _on_training_start(self) -> None:
        if self.run_initial_eval:
            self._run_eval()
            self.run_initial_eval = False

    def _on_step(self) -> bool:
        if self.eval_freq_timesteps <= 0:
            return True
        if int(self.num_timesteps) < self.eval_freq_timesteps:
            return True
        if self.last_eval_timestep is not None and int(self.num_timesteps) - int(self.last_eval_timestep) < self.eval_freq_timesteps:
            return True
        self._run_eval()
        return True

    def _on_training_end(self) -> None:
        if self.run_final_eval_on_training_end and self.last_eval_timestep != int(self.num_timesteps):
            self._run_eval()


class PeriodicSnapshotCallback(BaseCallback):
    def __init__(
        self,
        *,
        snapshot_every_timesteps: int,
        snapshot_keep_last: int,
        snapshot_dir: Path,
        analysis_case_ids: Sequence[int],
        padding_spec: GraphPaddingSpec,
        surrogate_device: str,
        dataset_root: str | Path | None,
        dataset_prefix: str | None,
        reward_config: RewardConfig,
        reference_initial_sizing: Mapping[str, Any] | None,
        initial_sizing_mode: str,
        seed: int,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.snapshot_every_timesteps = int(snapshot_every_timesteps)
        self.snapshot_keep_last = int(snapshot_keep_last)
        self.snapshot_dir = snapshot_dir
        self.analysis_case_ids = tuple(int(case_id) for case_id in analysis_case_ids)
        self.padding_spec = padding_spec
        self.surrogate_device = surrogate_device
        self.dataset_root = dataset_root
        self.dataset_prefix = dataset_prefix
        self.reward_config = reward_config
        self.reference_initial_sizing = reference_initial_sizing
        self.initial_sizing_mode = str(initial_sizing_mode)
        self.seed = int(seed)
        self.next_snapshot_timestep = int(snapshot_every_timesteps)

    def _on_training_start(self) -> None:
        if self.snapshot_every_timesteps <= 0:
            return
        completed_intervals = int(getattr(self.model, "num_timesteps", 0)) // int(self.snapshot_every_timesteps)
        self.next_snapshot_timestep = int(completed_intervals + 1) * int(self.snapshot_every_timesteps)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self._prune_old_snapshots()

    def _snapshot_stem(self, snapshot_timestep: int) -> Path:
        return self.snapshot_dir / f"step_{int(snapshot_timestep):09d}"

    def _capture_snapshot(self, snapshot_timestep: int) -> None:
        stem = self._snapshot_stem(snapshot_timestep)
        checkpoint_path = stem.with_suffix(".zip")
        policy_summary_path = stem.parent / f"{stem.name}_policy_summary.json"

        self.model.save(checkpoint_path)
        policy_summary = build_policy_analysis_payload(
            model=self.model,
            case_ids=self.analysis_case_ids,
            padding_spec=self.padding_spec,
            surrogate_device=self.surrogate_device,
            dataset_root=self.dataset_root,
            dataset_prefix=self.dataset_prefix,
            reward_config=self.reward_config,
            reference_initial_sizing=self.reference_initial_sizing,
            initial_sizing_mode=self.initial_sizing_mode,
            seed=self.seed,
            analysis_note=(
                "Deterministic rollouts on representative cases from the mixed case pool using one reset "
                f"sampled from initial_sizing_mode='{self.initial_sizing_mode}'."
            ),
        )
        policy_summary["snapshot_timestep"] = int(snapshot_timestep)
        policy_summary["model_num_timesteps"] = int(getattr(self.model, "num_timesteps", 0))
        policy_summary["checkpoint_path"] = str(checkpoint_path)
        _write_json(policy_summary_path, policy_summary)
        self._prune_old_snapshots()

    def _prune_old_snapshots(self) -> None:
        if self.snapshot_keep_last < 0:
            raise ValueError("snapshot_keep_last must be >= 0.")
        if self.snapshot_keep_last == 0:
            keep_stems: set[str] = set()
        else:
            snapshot_stems = sorted(
                path.stem.removesuffix("_policy_summary")
                for path in self.snapshot_dir.glob("step_*_policy_summary.json")
            )
            keep_stems = set(snapshot_stems[-self.snapshot_keep_last :])

        for checkpoint_path in sorted(self.snapshot_dir.glob("step_*.zip")):
            if checkpoint_path.stem in keep_stems:
                continue
            checkpoint_path.unlink(missing_ok=True)

        for summary_path in sorted(self.snapshot_dir.glob("step_*_policy_summary.json")):
            stem = summary_path.stem.removesuffix("_policy_summary")
            if stem in keep_stems:
                continue
            summary_path.unlink(missing_ok=True)

    def _capture_due_snapshots(self) -> None:
        if self.snapshot_every_timesteps <= 0:
            return
        while int(self.num_timesteps) >= int(self.next_snapshot_timestep):
            self._capture_snapshot(int(self.next_snapshot_timestep))
            self.next_snapshot_timestep += int(self.snapshot_every_timesteps)

    def _on_step(self) -> bool:
        self._capture_due_snapshots()
        return True

    def _on_rollout_end(self) -> None:
        self._capture_due_snapshots()

    def _on_training_end(self) -> None:
        self._capture_due_snapshots()
def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    requested_eval_freq_timesteps = args.eval_freq_timesteps
    rollout_worker_devices, distributed_rollout_enabled = _resolve_runtime_training_defaults(args)
    save_dir = args.save_dir.resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    surrogate_device = args.surrogate_device or args.device
    reward_config = _build_reward_config(args)
    evaluation_enabled = not bool(args.disable_eval)

    if args.resume_from is not None and not args.resume_from.exists():
        raise FileNotFoundError(f"--resume-from checkpoint does not exist: {args.resume_from}")
    if args.tune_hyperparams and args.resume_from is not None:
        raise ValueError("--tune-hyperparams cannot be used together with --resume-from.")
    if int(args.n_epochs) <= 0:
        raise ValueError("--n-epochs must be > 0.")
    if args.target_kl is not None and float(args.target_kl) <= 0.0:
        args.target_kl = None
    if args.tune_hyperparams and distributed_rollout_enabled:
        raise ValueError("--tune-hyperparams is currently only supported for the single-process PPO path.")

    resolved_case_manifest_path = args.case_manifest.resolve() if args.case_manifest is not None else None
    if resolved_case_manifest_path is None and args.case_ids is None:
        resolved_case_manifest_path = _resolve_default_case_manifest_path()
    case_manifest = resolve_case_pool_manifest(resolved_case_manifest_path) if resolved_case_manifest_path is not None else None
    dataset_root = _resolve_dataset_root(args, case_manifest)
    dataset_prefix = _resolve_dataset_prefix(args, case_manifest)
    sample_surrogate = _make_surrogate(
        device=surrogate_device,
        dataset_root=dataset_root,
        dataset_prefix=dataset_prefix,
    )
    all_case_ids, train_case_ids, val_case_ids, split_manifest, reference_initial_sizing = _resolve_case_pool(
        sample_surrogate,
        requested_case_ids=args.case_ids,
        case_manifest_path=resolved_case_manifest_path,
    )
    original_val_case_count = int(len(val_case_ids))
    val_case_ids = _limit_validation_case_ids(val_case_ids, args.val_case_count)
    split_manifest = {
        **split_manifest,
        "dataset_root": str(dataset_root),
        "dataset_prefix": dataset_prefix,
        "requested_val_case_count": int(args.val_case_count) if args.val_case_count is not None else None,
        "resolved_val_case_count_before_limit": int(original_val_case_count),
        "val_case_sampling": (
            "evenly_spaced_subset"
            if int(len(val_case_ids)) != int(original_val_case_count)
            else "all_resolved_cases"
        ),
        "val_case_ids": [int(case_id) for case_id in val_case_ids],
        "val_case_count": int(len(val_case_ids)),
    }
    analysis_case_ids = _select_analysis_case_ids(val_case_ids if val_case_ids else train_case_ids)
    total_timesteps, resolved_total_episodes, resolved_episodes_per_case = _resolve_training_budget(
        total_timesteps=args.total_timesteps,
        episodes_per_case=args.episodes_per_case,
        train_case_count=len(train_case_ids),
    )
    eval_freq_timesteps = (
        _resolve_requested_eval_freq_timesteps(
            eval_freq_timesteps=args.eval_freq_timesteps,
            eval_every_episodes_per_case=args.eval_every_episodes_per_case,
            train_case_count=len(train_case_ids),
        )
        if evaluation_enabled
        else 0
    )
    if int(args.num_envs) <= 0:
        raise ValueError("--num-envs must be > 0.")
    deprecated_curriculum = _deprecated_curriculum_settings(args)

    padding_spec = build_graph_padding_spec(all_case_ids, surrogate=sample_surrogate)
    encoder_steps = int(args.encoder_steps) if int(args.encoder_steps) > 0 else int(padding_spec.max_layer_num)

    monitor_path = save_dir / f"{args.save_name}_monitor.csv"
    rollout_monitor_dir = save_dir / f"{args.save_name}_rollout_monitors"
    policy_summary_path = save_dir / f"{args.save_name}_policy_summary.json"
    snapshot_dir = save_dir / f"{args.save_name}_snapshots"
    history_path = save_dir / f"{args.save_name}_val_history.jsonl"
    best_model_path = save_dir / f"{args.save_name}_best.zip"
    final_model_path = save_dir / f"{args.save_name}.zip"
    config_path = save_dir / f"{args.save_name}_config.json"
    split_path = save_dir / f"{args.save_name}_split.json"
    final_eval_path = save_dir / f"{args.save_name}_final_eval.json"
    best_eval_path = save_dir / f"{args.save_name}_best_eval.json"
    summary_path = save_dir / f"{args.save_name}_summary.json"
    protected_paths = [
        final_model_path,
        config_path,
        split_path,
        summary_path,
        policy_summary_path,
    ]
    if distributed_rollout_enabled:
        protected_paths.append(rollout_monitor_dir)
    else:
        protected_paths.append(monitor_path)
    if int(args.snapshot_every_timesteps) > 0:
        protected_paths.append(snapshot_dir)
    if evaluation_enabled:
        protected_paths.extend(
            [
                history_path,
                best_model_path,
                final_eval_path,
                best_eval_path,
            ],
        )
    if args.resume_from is None:
        existing_paths = [path for path in protected_paths if path.exists()]
        if existing_paths:
            existing_names = ", ".join(path.name for path in existing_paths)
            raise FileExistsError(
                f"Output artifacts already exist for save-name '{args.save_name}': {existing_names}. "
                "Use a new --save-name or continue with --resume-from.",
            )

    tuning_result: dict[str, Any] | None = None
    if args.tune_hyperparams:
        tuning_result = run_optuna_tuning(
            args=args,
            train_case_ids=train_case_ids,
            val_case_ids=val_case_ids,
            padding_spec=padding_spec,
            surrogate_device=surrogate_device,
            dataset_root=dataset_root,
            dataset_prefix=dataset_prefix,
            reward_config=reward_config,
            reference_initial_sizing=reference_initial_sizing,
            initial_sizing_mode=args.initial_sizing_mode,
            encoder_steps=encoder_steps,
        )
        _apply_tuned_hyperparams(args, tuning_result["best_params"])

    policy_kwargs, resolved_policy_head_dims, resolved_value_head_dims = _build_policy_kwargs(
        args,
        encoder_steps=encoder_steps,
    )

    rollout_worker_configs = build_distributed_rollout_worker_configs(
        rollout_devices=rollout_worker_devices,
        num_envs=args.num_envs,
        case_ids=train_case_ids,
        dataset_root=dataset_root,
        dataset_prefix=dataset_prefix,
        padding_spec=padding_spec,
        seed=args.seed,
        sampling_mode=args.sampling_mode,
        reward_config=reward_config,
        reference_initial_sizing=reference_initial_sizing,
        initial_sizing_mode=args.initial_sizing_mode,
        policy_kwargs=policy_kwargs,
        learning_rate=float(args.learning_rate),
        n_steps=int(args.n_steps),
        batch_size=int(args.batch_size),
        n_epochs=int(args.n_epochs),
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        ent_coef=float(args.ent_coef),
        clip_range=float(args.clip_range),
        vf_coef=float(args.vf_coef),
        max_grad_norm=float(args.max_grad_norm),
        target_kl=_resolve_target_kl(args.target_kl),
        monitor_dir=rollout_monitor_dir if distributed_rollout_enabled else None,
    )
    worker_monitor_paths = [str(config.monitor_path) for config in rollout_worker_configs if config.monitor_path is not None]

    if distributed_rollout_enabled:
        vec_env = build_rollout_proxy_vec_env(
            padding_spec=padding_spec,
            num_envs=int(sum(config.num_envs for config in rollout_worker_configs)),
        )
    else:
        vec_env = DummyVecEnv(
            [
                make_case_pool_env(
                    case_ids=train_case_ids,
                    padding_spec=padding_spec,
                    seed=args.seed,
                    rank=rank,
                    surrogate_device=surrogate_device,
                    dataset_root=dataset_root,
                    dataset_prefix=dataset_prefix,
                    sampling_mode=args.sampling_mode,
                    reward_config=reward_config,
                    reference_initial_sizing=reference_initial_sizing,
                    initial_sizing_mode=args.initial_sizing_mode,
                )
                for rank in range(args.num_envs)
            ]
        )
        vec_env = VecMonitor(vec_env, filename=str(monitor_path))

    prior_eval_state = (
        load_eval_history_state(history_path)
        if evaluation_enabled and args.resume_from is not None
        else {
            "best_selection_key": None,
            "eval_counter": 0,
            "last_eval_timestep": None,
        }
    )

    if args.resume_from is None:
        model = MaskablePPO(
            policy=GroupConditionedMaskableMultiInputActorCriticPolicy,
            env=vec_env,
            learning_rate=(
                _linear_schedule(args.learning_rate, args.final_learning_rate)
                if not args.disable_lr_decay
                else float(args.learning_rate)
            ),
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            ent_coef=args.ent_coef,
            clip_range=args.clip_range,
            target_kl=_resolve_target_kl(args.target_kl),
            gae_lambda=args.gae_lambda,
            vf_coef=args.vf_coef,
            max_grad_norm=args.max_grad_norm,
            seed=args.seed,
            device=args.device,
            verbose=1,
            policy_kwargs=policy_kwargs,
        )
    else:
        model = MaskablePPO.load(
            str(args.resume_from),
            env=vec_env,
            device=args.device,
        )
        if not isinstance(model.policy, GroupConditionedMaskableMultiInputActorCriticPolicy):
            raise ValueError(
                "resume_from points to a checkpoint that still uses the legacy shared actor head. "
                "Start a new run to train with the shared-backbone action-specific 15-head policy.",
            )

    starting_num_timesteps = int(getattr(model, "num_timesteps", 0))
    split_manifest["padding_spec"] = {
        "max_nodes": int(padding_spec.max_nodes),
        "max_edges": int(padding_spec.max_edges),
        "node_feature_dim": int(padding_spec.node_feature_dim),
        "edge_feature_dim": int(padding_spec.edge_feature_dim),
        "decision_feature_dim": int(padding_spec.decision_feature_dim),
        "max_layer_num": int(padding_spec.max_layer_num),
    }
    split_manifest["monitor_path"] = None if distributed_rollout_enabled else str(monitor_path)
    split_manifest["rollout_monitor_paths"] = worker_monitor_paths
    split_manifest["analysis_case_ids"] = [int(case_id) for case_id in analysis_case_ids]
    _write_json(split_path, split_manifest)

    run_config = {
        "training_mode": "mixed_case_pool",
        "case_source": str(split_manifest["case_source"]),
        "case_manifest_path": split_manifest.get("case_manifest_path"),
        "all_cases": args.case_ids is None and resolved_case_manifest_path is None,
        "allow_train_val_overlap": bool(split_manifest["allow_train_val_overlap"]),
        "total_case_count": int(len(all_case_ids)),
        "train_case_count": int(len(train_case_ids)),
        "val_case_count": int(len(val_case_ids)),
        "requested_val_case_count": split_manifest.get("requested_val_case_count"),
        "resolved_val_case_count_before_limit": split_manifest.get("resolved_val_case_count_before_limit"),
        "val_case_sampling": split_manifest.get("val_case_sampling"),
        "requested_case_ids": split_manifest["requested_case_ids"],
        "train_case_ids": [int(case_id) for case_id in train_case_ids],
        "val_case_ids": [int(case_id) for case_id in val_case_ids],
        "split_mode": split_manifest["split_mode"],
        "split_seed": split_manifest["split_seed"],
        "split_path": str(split_path),
        "reference_sizing_mode": split_manifest.get("reference_sizing_mode"),
        "reference_initial_sizing": reference_initial_sizing,
        "action_dim": int(ACTION_DIM),
        "episodes_per_case": float(resolved_episodes_per_case),
        "total_episodes": int(resolved_total_episodes),
        "total_timesteps": int(total_timesteps),
        "eval_every_episodes_per_case": int(args.eval_every_episodes_per_case),
        "eval_freq_timesteps_override": (
            int(requested_eval_freq_timesteps)
            if requested_eval_freq_timesteps is not None
            else None
        ),
        "eval_freq_timesteps": int(eval_freq_timesteps),
        "n_steps": int(args.n_steps),
        "batch_size": int(args.batch_size),
        "n_epochs": int(args.n_epochs),
        "learning_rate": float(args.learning_rate),
        "final_learning_rate": float(args.final_learning_rate),
        "use_lr_decay": bool(not args.disable_lr_decay),
        "ent_coef": float(args.ent_coef),
        "clip_range": float(args.clip_range),
        "target_kl": float(args.target_kl) if args.target_kl is not None else None,
        "gae_lambda": float(args.gae_lambda),
        "vf_coef": float(args.vf_coef),
        "max_grad_norm": float(args.max_grad_norm),
        "gamma": float(args.gamma),
        "seed": int(args.seed),
        "device": str(args.device),
        "surrogate_device": str(surrogate_device),
        "dataset_root": str(dataset_root),
        "dataset_prefix": dataset_prefix,
        "reward_config": reward_config.as_dict(),
        "num_envs": int(args.num_envs),
        "rollout_batch_timesteps": int(args.num_envs) * int(args.n_steps),
        "distributed_rollout_enabled": bool(distributed_rollout_enabled),
        "rollout_worker_devices": [str(device) for device in rollout_worker_devices],
        "rollout_worker_count": int(len(rollout_worker_configs)),
        "rollout_worker_num_envs": [int(config.num_envs) for config in rollout_worker_configs],
        "rollout_monitor_paths": worker_monitor_paths,
        "sampling_mode": str(args.sampling_mode),
        "initial_sizing_mode": str(args.initial_sizing_mode),
        "evaluation_enabled": bool(evaluation_enabled),
        "analysis_case_ids": [int(case_id) for case_id in analysis_case_ids],
        "deprecated_case_curriculum": deprecated_curriculum,
        "encoder_hidden_dim": int(args.encoder_hidden_dim),
        "encoder_steps": int(encoder_steps),
        "group_embedding_dim": int(args.group_embedding_dim),
        "group_identity_dim": int(args.group_identity_dim),
        "decision_embedding_dim": int(args.decision_embedding_dim),
        "features_dim": int(
            compute_struct_graph_features_dim(
                num_edge_groups=ACTION_DIM,
                group_embedding_dim=args.group_embedding_dim,
                decision_embedding_dim=args.decision_embedding_dim,
            )
        ),
        "dropout_p": float(args.dropout_p),
        "head_depth": int(args.head_depth),
        "head_init_dim": int(args.head_init_dim),
        "head_final_dim": int(args.head_final_dim),
        "head_dim_round": int(args.head_dim_round),
        "policy_head_dims": [int(v) for v in resolved_policy_head_dims],
        "value_head_dims": [int(v) for v in resolved_value_head_dims],
        "tuning": tuning_result,
        "padding_spec": split_manifest["padding_spec"],
        "resume_from": str(args.resume_from.resolve()) if args.resume_from is not None else None,
        "starting_num_timesteps": int(starting_num_timesteps),
        "monitor_path": None if distributed_rollout_enabled else str(monitor_path),
        "policy_summary_path": str(policy_summary_path),
        "snapshot_every_timesteps": int(args.snapshot_every_timesteps),
        "snapshot_keep_last": int(args.snapshot_keep_last),
        "snapshot_dir": str(snapshot_dir) if int(args.snapshot_every_timesteps) > 0 else None,
    }
    _write_json(config_path, run_config)

    eval_state = {
        "best_selection_key": prior_eval_state["best_selection_key"],
        "eval_counter": int(prior_eval_state["eval_counter"]),
        "last_eval_timestep": prior_eval_state["last_eval_timestep"],
    }
    callbacks: list[BaseCallback] = []
    case_eval_callback: CasePoolEvalCallback | None = None
    if evaluation_enabled:
        case_eval_callback = CasePoolEvalCallback(
            case_ids=val_case_ids,
            padding_spec=padding_spec,
            surrogate_device=surrogate_device,
            dataset_root=dataset_root,
            dataset_prefix=dataset_prefix,
            gamma=args.gamma,
            seed=args.seed,
            eval_freq_timesteps=eval_freq_timesteps,
            history_path=history_path,
            best_model_path=best_model_path,
            reward_config=reward_config,
            reference_initial_sizing=reference_initial_sizing,
            initial_sizing_mode=args.initial_sizing_mode,
            best_selection_key=eval_state["best_selection_key"],
            eval_counter=eval_state["eval_counter"],
            last_eval_timestep=eval_state["last_eval_timestep"],
            run_initial_eval=bool(args.resume_from is None),
            run_final_eval_on_training_end=False,
            verbose=1,
        )
        callbacks.append(case_eval_callback)
    if int(args.snapshot_every_timesteps) > 0:
        callbacks.append(
            PeriodicSnapshotCallback(
                snapshot_every_timesteps=int(args.snapshot_every_timesteps),
                snapshot_keep_last=int(args.snapshot_keep_last),
                snapshot_dir=snapshot_dir,
                analysis_case_ids=analysis_case_ids,
                padding_spec=padding_spec,
                surrogate_device=surrogate_device,
                dataset_root=dataset_root,
                dataset_prefix=dataset_prefix,
                reward_config=reward_config,
                reference_initial_sizing=reference_initial_sizing,
                initial_sizing_mode=args.initial_sizing_mode,
                seed=args.seed,
                verbose=1,
            ),
        )
    training_callback: BaseCallback | None = None
    if len(callbacks) == 1:
        training_callback = callbacks[0]
    elif len(callbacks) > 1:
        training_callback = CallbackList(callbacks)

    model._last_obs = None
    if distributed_rollout_enabled:
        distributed_maskable_ppo_learn(
            model=model,
            worker_configs=rollout_worker_configs,
            total_timesteps=total_timesteps,
            callback=training_callback,
            reset_num_timesteps=args.resume_from is None,
        )
    else:
        model.learn(
            total_timesteps=total_timesteps,
            callback=training_callback,
            reset_num_timesteps=args.resume_from is None,
        )
    if case_eval_callback is not None:
        eval_state = {
            "best_selection_key": case_eval_callback.best_selection_key,
            "eval_counter": int(case_eval_callback.eval_counter),
            "last_eval_timestep": case_eval_callback.last_eval_timestep,
        }

    model.save(final_model_path)
    ending_num_timesteps = int(getattr(model, "num_timesteps", 0))
    actual_timesteps_this_run = int(ending_num_timesteps - starting_num_timesteps)
    actual_episodes_this_run = float(actual_timesteps_this_run / ACTION_DIM)

    policy_summary = build_policy_analysis_payload(
        model=model,
        case_ids=analysis_case_ids,
        padding_spec=padding_spec,
        surrogate_device=surrogate_device,
        dataset_root=dataset_root,
        dataset_prefix=dataset_prefix,
        reward_config=reward_config,
        reference_initial_sizing=reference_initial_sizing,
        initial_sizing_mode=args.initial_sizing_mode,
        seed=args.seed,
        analysis_note=(
            "Deterministic rollouts on representative cases from the mixed training pool using one reset "
            f"sampled from initial_sizing_mode='{args.initial_sizing_mode}'."
        ),
    )
    _write_json(policy_summary_path, policy_summary)

    final_eval = None
    best_eval = None
    resolved_best_model_path = None
    validation_history_path = None
    resolved_final_eval_path = None
    resolved_best_eval_path = None
    if evaluation_enabled:
        final_eval = _evaluate_checkpoint(
            final_model_path,
            train_case_ids=train_case_ids,
            val_case_ids=val_case_ids,
            padding_spec=padding_spec,
            surrogate_device=surrogate_device,
            dataset_root=dataset_root,
            dataset_prefix=dataset_prefix,
            gamma=args.gamma,
            seed=args.seed,
            device=args.device,
            reward_config=reward_config,
            reference_initial_sizing=reference_initial_sizing,
            initial_sizing_mode=args.initial_sizing_mode,
        )
        _write_json(final_eval_path, final_eval)

        final_val_metrics = final_eval["val_summary"]
        final_selection_key = build_selection_key(final_val_metrics)
        final_is_new_best = _is_new_best(final_selection_key, eval_state["best_selection_key"], best_model_path)
        _append_eval_record(
            history_path,
            num_timesteps=ending_num_timesteps,
            eval_index=int(eval_state["eval_counter"]),
            metrics=final_val_metrics,
            is_new_best=final_is_new_best,
            source="post_learn_final_model",
            model_path=final_model_path,
        )
        if final_is_new_best:
            eval_state["best_selection_key"] = final_selection_key
            best_model_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(final_model_path, best_model_path)

        if final_is_new_best:
            best_eval = {
                **final_eval,
                "model_path": str(best_model_path),
            }
        else:
            best_eval = _evaluate_checkpoint(
                best_model_path if best_model_path.exists() else final_model_path,
                train_case_ids=train_case_ids,
                val_case_ids=val_case_ids,
                padding_spec=padding_spec,
                surrogate_device=surrogate_device,
                dataset_root=dataset_root,
                dataset_prefix=dataset_prefix,
                gamma=args.gamma,
                seed=args.seed,
                device=args.device,
                reward_config=reward_config,
                reference_initial_sizing=reference_initial_sizing,
                initial_sizing_mode=args.initial_sizing_mode,
            )
        _write_json(best_eval_path, best_eval)
        resolved_best_model_path = str(best_model_path if best_model_path.exists() else final_model_path)
        validation_history_path = str(history_path)
        resolved_final_eval_path = str(final_eval_path)
        resolved_best_eval_path = str(best_eval_path)

    summary = {
        "training_mode": "mixed_case_pool",
        "final_model_path": str(final_model_path),
        "best_model_path": resolved_best_model_path,
        "config_path": str(config_path),
        "split_path": str(split_path),
        "dataset_root": str(dataset_root),
        "dataset_prefix": dataset_prefix,
        "policy_summary_path": str(policy_summary_path),
        "snapshot_every_timesteps": int(args.snapshot_every_timesteps),
        "snapshot_keep_last": int(args.snapshot_keep_last),
        "snapshot_dir": str(snapshot_dir) if int(args.snapshot_every_timesteps) > 0 else None,
        "validation_history_path": validation_history_path,
        "case_curriculum_history_path": None,
        "monitor_path": str(monitor_path),
        "evaluation_enabled": bool(evaluation_enabled),
        "final_eval_path": resolved_final_eval_path,
        "best_eval_path": resolved_best_eval_path,
        "analysis_case_ids": [int(case_id) for case_id in analysis_case_ids],
        "deprecated_case_curriculum": deprecated_curriculum,
        "requested_total_timesteps_this_run": int(total_timesteps),
        "requested_total_episodes_this_run": int(resolved_total_episodes),
        "episodes_per_case_target_this_run": float(resolved_episodes_per_case),
        "min_episodes_per_case_this_run": None,
        "max_episodes_per_case_this_run": None,
        "total_timesteps_this_run": int(actual_timesteps_this_run),
        "total_episodes_this_run": float(actual_episodes_this_run),
        "starting_num_timesteps": int(starting_num_timesteps),
        "ending_num_timesteps": ending_num_timesteps,
        "case_curriculum": [],
        "policy_summary": policy_summary,
        "final_eval": final_eval,
        "best_eval": best_eval,
    }
    _write_json(summary_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0
