#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from sb3_contrib import MaskablePPO

from surrogate_rl.cases import ResolvedCasePoolManifest, resolve_case_pool_manifest
from surrogate_rl.environment.masked_discrete_env import GraphPaddingSpec
from surrogate_rl.evaluation.case_pool import evaluate_shared_policy
from surrogate_rl.reward.config import RewardConfig

COMMAND_NAME = "evaluate-case-pool"
COMMAND_HELP = "Evaluate a shared masked PPO case-pool checkpoint."


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=COMMAND_HELP)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument(
        "--config-path",
        type=Path,
        default=None,
        help="Training config emitted by train_masked_ppo_case_pool.py. If omitted, the script tries to infer *_config.json next to the checkpoint.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=("train", "val", "all"),
        help="Case split to evaluate when --case-ids is omitted.",
    )
    parser.add_argument(
        "--case-ids",
        type=int,
        nargs="+",
        default=None,
        help="Explicit case ids to evaluate. Overrides --split.",
    )
    parser.add_argument(
        "--case-manifest",
        type=Path,
        default=None,
        help="Optional case-pool manifest. When provided, --split resolves from this manifest before falling back to config.",
    )
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--seed", type=int, default=20260414)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--surrogate-device", type=str, default=None)
    parser.add_argument(
        "--eval-constraint-limit-scale",
        "--eval-terminal-constraint-limit-scale",
        dest="eval_constraint_limit_scale",
        type=float,
        default=1.0,
        help=(
            "Constraint limit scale used only while evaluating. "
            "Defaults to 1.0 even when the training reward config used a more conservative value."
        ),
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Optional case-graph dataset root. Overrides dataset_root from the manifest/config when set.",
    )
    parser.add_argument(
        "--dataset-prefix",
        type=str,
        default=None,
        help="Optional case-graph dataset prefix. Overrides dataset_prefix from the manifest/config when set.",
    )
    parser.add_argument("--save-json", type=Path, default=None)
    return parser.parse_args(argv)


def _normalize_case_ids(case_ids: Sequence[int]) -> tuple[int, ...]:
    normalized: list[int] = []
    seen: set[int] = set()
    for case_id in case_ids:
        value = int(case_id)
        if value in seen:
            continue
        normalized.append(value)
        seen.add(value)
    if not normalized:
        raise ValueError("At least one case id is required for evaluation.")
    return tuple(normalized)


def _infer_config_path(model_path: Path) -> Path | None:
    stem = model_path.stem
    parent = model_path.parent
    candidates = []
    if stem.endswith("_best"):
        candidates.append(parent / f"{stem[:-5]}_config.json")
    candidates.append(parent / f"{stem}_config.json")
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _build_padding_spec(config: dict[str, Any]) -> GraphPaddingSpec:
    padding_spec = config.get("padding_spec")
    if padding_spec is None:
        raise ValueError("Config file is missing padding_spec.")
    return GraphPaddingSpec(
        max_nodes=int(padding_spec["max_nodes"]),
        max_edges=int(padding_spec["max_edges"]),
        node_feature_dim=int(padding_spec["node_feature_dim"]),
        edge_feature_dim=int(padding_spec["edge_feature_dim"]),
        decision_feature_dim=int(padding_spec["decision_feature_dim"]),
        max_layer_num=int(padding_spec["max_layer_num"]),
    )


def _resolve_case_ids(
    args: argparse.Namespace,
    config: dict[str, Any],
    case_manifest: ResolvedCasePoolManifest | None,
) -> tuple[int, ...]:
    if args.case_ids is not None:
        return _normalize_case_ids(args.case_ids)

    if case_manifest is not None:
        if args.split == "train":
            return _normalize_case_ids(case_manifest.train_case_ids)
        if args.split == "val":
            return _normalize_case_ids(case_manifest.val_case_ids)
        if args.split == "all":
            return _normalize_case_ids(case_manifest.all_case_ids)

    if args.split == "train":
        return _normalize_case_ids(config.get("train_case_ids", ()))
    if args.split == "val":
        return _normalize_case_ids(config.get("val_case_ids", ()))
    if args.split == "all":
        combined = list(config.get("train_case_ids", ()))
        combined.extend(case_id for case_id in config.get("val_case_ids", ()) if case_id not in combined)
        return _normalize_case_ids(combined)
    raise ValueError(f"Unsupported split: {args.split}")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _resolve_reward_config(config: dict[str, Any]) -> RewardConfig | None:
    payload = config.get("reward_config")
    if payload is None:
        return None
    return RewardConfig(**payload)


def _resolve_reference_initial_sizing(
    config: dict[str, Any],
    case_manifest: ResolvedCasePoolManifest | None,
) -> dict[str, Any] | None:
    if case_manifest is not None:
        return case_manifest.reference_initial_sizing
    payload = config.get("reference_initial_sizing")
    return payload if isinstance(payload, dict) else None


def _resolve_dataset_root(
    args: argparse.Namespace,
    config: dict[str, Any],
    case_manifest: ResolvedCasePoolManifest | None,
) -> Path | None:
    if args.dataset_root is not None:
        return args.dataset_root.resolve(strict=False)
    if case_manifest is not None and case_manifest.dataset_root is not None:
        return case_manifest.dataset_root
    payload = config.get("dataset_root")
    if payload in {None, ""}:
        return None
    return Path(str(payload))


def _resolve_dataset_prefix(
    args: argparse.Namespace,
    config: dict[str, Any],
    case_manifest: ResolvedCasePoolManifest | None,
) -> str | None:
    if args.dataset_prefix is not None:
        value = str(args.dataset_prefix).strip()
        return value or None
    if case_manifest is not None and case_manifest.dataset_prefix:
        return str(case_manifest.dataset_prefix).strip() or None
    payload = config.get("dataset_prefix")
    if payload is None:
        return None
    value = str(payload).strip()
    return value or None


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    model_path = args.model_path.resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {model_path}")

    config_path = args.config_path.resolve() if args.config_path is not None else _infer_config_path(model_path)
    if config_path is None or not config_path.exists():
        raise FileNotFoundError(
            "Unable to locate a config file. Pass --config-path pointing to *_config.json from train_masked_ppo_case_pool.py.",
        )

    config = json.loads(config_path.read_text(encoding="utf-8"))
    case_manifest_path = None
    if args.case_manifest is not None:
        case_manifest_path = args.case_manifest.resolve()
    elif config.get("case_manifest_path"):
        case_manifest_path = Path(str(config["case_manifest_path"])).resolve()
    case_manifest = resolve_case_pool_manifest(case_manifest_path) if case_manifest_path is not None else None
    padding_spec = _build_padding_spec(config)
    surrogate_device = args.surrogate_device or config.get("surrogate_device") or config.get("device")
    if surrogate_device is None:
        raise ValueError("surrogate_device could not be resolved from CLI args or config.")
    gamma = float(args.gamma) if args.gamma is not None else float(config["gamma"])
    case_ids = _resolve_case_ids(args, config, case_manifest)
    reward_config = _resolve_reward_config(config)
    reference_initial_sizing = _resolve_reference_initial_sizing(config, case_manifest)
    dataset_root = _resolve_dataset_root(args, config, case_manifest)
    dataset_prefix = _resolve_dataset_prefix(args, config, case_manifest)

    model = MaskablePPO.load(str(model_path), device=args.device)
    summary = evaluate_shared_policy(
        model=model,
        case_ids=case_ids,
        padding_spec=padding_spec,
        surrogate_device=str(surrogate_device),
        gamma=gamma,
        seed=int(args.seed),
        reward_config=reward_config,
        reference_initial_sizing=reference_initial_sizing,
        dataset_root=dataset_root,
        dataset_prefix=dataset_prefix,
        eval_constraint_limit_scale=float(args.eval_constraint_limit_scale),
    )
    result = {
        "model_path": str(model_path),
        "config_path": str(config_path),
        "case_manifest_path": str(case_manifest.path) if case_manifest is not None else None,
        "evaluated_case_ids": [int(case_id) for case_id in case_ids],
        "gamma": float(gamma),
        "surrogate_device": str(surrogate_device),
        "dataset_root": str(dataset_root) if dataset_root is not None else None,
        "dataset_prefix": dataset_prefix,
        "summary": summary,
    }
    if args.save_json is not None:
        _write_json(args.save_json.resolve(), result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0
