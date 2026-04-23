from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np

from ..action import coerce_sizing_dict, clone_sizing_dict, maximum_sizing_dict
from ..structgnn.assets import PROJECT_ROOT
from ..structgnn.assets import DEFAULT_DATASET_PREFIX, DEFAULT_DATASET_ROOT, PACKAGED_STRUCTGNN_ROOT

if TYPE_CHECKING:
    from torch_geometric.data import Data

    from ..structgnn import StructGNNCaseGraphRepository, StructGNNSurrogate


CASE_POOL_MANIFEST_VERSION = 1
GRAPH_FINGERPRINT_ROUND_DECIMALS = 8


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _serialize_manifest_dataset_root(dataset_root: Path) -> str:
    resolved_root = dataset_root.resolve(strict=False)
    if _is_relative_to(resolved_root, PROJECT_ROOT):
        return resolved_root.relative_to(PROJECT_ROOT).as_posix()
    return str(resolved_root)


def _is_packaged_dataset_root(path: Path | None) -> bool:
    if path is None:
        return False
    return _is_relative_to(path.resolve(strict=False), PACKAGED_STRUCTGNN_ROOT.resolve(strict=False))


@dataclass(frozen=True)
class ResolvedCasePoolManifest:
    path: Path
    manifest: dict[str, Any]
    all_case_ids: tuple[int, ...]
    train_case_ids: tuple[int, ...]
    val_case_ids: tuple[int, ...]
    dataset_root: Path | None
    dataset_prefix: str | None
    reference_initial_sizing: dict[str, dict[str, int]] | None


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
        raise ValueError("case_ids must contain at least one case.")
    return tuple(normalized)


def apply_reference_sizing_to_case_graph(
    graph: Data,
    reference_initial_sizing: Mapping[str, Mapping[str, int]],
) -> Data:
    from ..environment.size_optimization_env import _apply_sizing_to_graph, _build_member_groups, _parse_graph_topology

    sizing = coerce_sizing_dict(reference_initial_sizing, require_positive=True)
    metadata = _parse_graph_topology(graph)
    member_groups = _build_member_groups(metadata["members"])
    return _apply_sizing_to_graph(
        template_graph=graph,
        template_x=graph.x,
        template_edge_attr=graph.edge_attr,
        physical_mask=metadata["physical_mask"],
        floor_node_indices=metadata["floor_node_indices"],
        pseudo_indices=metadata["pseudo_indices"],
        member_groups=member_groups,
        sizing=sizing,
    )


def graph_fingerprint(graph: Data, *, round_decimals: int = GRAPH_FINGERPRINT_ROUND_DECIMALS) -> str:
    digest = hashlib.sha256()
    for tensor in (graph.x, graph.edge_index, graph.edge_attr):
        array = tensor.detach().cpu().contiguous().numpy()
        if np.issubdtype(array.dtype, np.floating):
            array = np.round(array.astype(np.float64), int(round_decimals))
        digest.update(str(array.shape).encode("utf-8"))
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def build_case_pool_manifest(
    surrogate: StructGNNSurrogate | StructGNNCaseGraphRepository,
    *,
    case_ids: Sequence[int] | None = None,
    reference_initial_sizing: Mapping[str, Mapping[str, int]] | None = None,
    progress_every: int = 0,
    progress_callback: Callable[[int, int, int], None] | None = None,
) -> dict[str, Any]:
    from ..structgnn import StructGNNCaseGraphRepository, StructGNNSurrogate
    from .signature import case_graph_signature

    available_case_ids = tuple(int(case_id) for case_id in surrogate.available_case_ids())
    requested_case_ids = _normalize_case_ids(case_ids) if case_ids is not None else available_case_ids
    missing_case_ids = sorted(set(requested_case_ids) - set(available_case_ids))
    if missing_case_ids:
        raise ValueError(f"Requested case ids are unavailable: {missing_case_ids}.")

    resolved_sizing = coerce_sizing_dict(
        reference_initial_sizing if reference_initial_sizing is not None else maximum_sizing_dict(),
        require_positive=True,
    )

    duplicate_groups_by_fingerprint: dict[str, dict[str, Any]] = {}
    total_case_count = int(len(requested_case_ids))
    for offset, case_id in enumerate(requested_case_ids, start=1):
        graph = surrogate.load_case_graph(int(case_id))
        sized_graph = apply_reference_sizing_to_case_graph(graph, resolved_sizing)
        signature = case_graph_signature(sized_graph)
        fingerprint = graph_fingerprint(sized_graph)
        group = duplicate_groups_by_fingerprint.get(fingerprint)
        if group is None:
            group = {
                "fingerprint": str(fingerprint),
                "representative_case_id": int(case_id),
                "case_ids": [],
                "graph_signature": signature.as_dict(),
            }
            duplicate_groups_by_fingerprint[fingerprint] = group
        group["case_ids"].append(int(case_id))

        if (
            progress_callback is not None
            and int(progress_every) > 0
            and (offset % int(progress_every) == 0 or offset == total_case_count)
        ):
            progress_callback(int(offset), total_case_count, int(len(duplicate_groups_by_fingerprint)))

    duplicate_groups: list[dict[str, Any]] = []
    representative_case_ids: list[int] = []
    group_sizes: list[int] = []
    for group in duplicate_groups_by_fingerprint.values():
        case_group_ids = [int(case_id) for case_id in group["case_ids"]]
        group_size = int(len(case_group_ids))
        group_record = {
            "fingerprint": str(group["fingerprint"]),
            "representative_case_id": int(group["representative_case_id"]),
            "case_ids": case_group_ids,
            "group_size": group_size,
            "duplicate_case_count": int(max(group_size - 1, 0)),
            "graph_signature": dict(group["graph_signature"]),
        }
        duplicate_groups.append(group_record)
        representative_case_ids.append(int(group_record["representative_case_id"]))
        group_sizes.append(group_size)

    duplicate_case_count = int(total_case_count - len(representative_case_ids))
    resolved_dataset_root = Path(surrogate.dataset_root).resolve(strict=False)
    use_packaged_defaults = _is_packaged_dataset_root(resolved_dataset_root)
    return {
        "manifest_version": int(CASE_POOL_MANIFEST_VERSION),
        "manifest_type": "structgnn_case_pool",
        "case_source": "explicit_case_ids" if case_ids is not None else "all_available_cases",
        "dataset_root": None if use_packaged_defaults else _serialize_manifest_dataset_root(resolved_dataset_root),
        "dataset_prefix": None if use_packaged_defaults else str(surrogate.dataset_prefix),
        "dedupe_strategy": "graph_tensor_sha256_after_reference_sizing",
        "graph_fingerprint_round_decimals": int(GRAPH_FINGERPRINT_ROUND_DECIMALS),
        "reference_sizing_mode": "maximum_envelope" if reference_initial_sizing is None else "custom_reference_sizing",
        "reference_initial_sizing": clone_sizing_dict(resolved_sizing),
        "section_upper_bounds_mm": {
            "column_square": int(max(value for group in resolved_sizing.values() for key, value in group.items() if key.startswith("C_"))),
            "beam_width": int(max(value for group in resolved_sizing.values() for key, value in group.items() if key.endswith("_b") and key.startswith("B_"))),
            "beam_height": int(max(value for group in resolved_sizing.values() for key, value in group.items() if key.endswith("_h"))),
        },
        "requested_case_ids": [int(case_id) for case_id in requested_case_ids] if case_ids is not None else None,
        "source_case_count": total_case_count,
        "unique_case_count": int(len(representative_case_ids)),
        "duplicate_case_count": duplicate_case_count,
        "duplicate_group_count": int(len(duplicate_groups)),
        "max_duplicate_group_size": int(max(group_sizes) if group_sizes else 0),
        "largest_duplicate_group_sizes": [int(value) for value in sorted(group_sizes, reverse=True)[:20]],
        "all_case_ids": [int(case_id) for case_id in representative_case_ids],
        "train_case_ids": [int(case_id) for case_id in representative_case_ids],
        "val_case_ids": [int(case_id) for case_id in representative_case_ids],
        "split_mode": "full_overlap",
        "split_seed": None,
        "allow_train_val_overlap": True,
        "duplicate_groups": duplicate_groups,
    }


def load_case_pool_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path).resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Case pool manifest must decode to a JSON object: {manifest_path}")
    return payload


def resolve_case_pool_manifest(path: str | Path) -> ResolvedCasePoolManifest:
    manifest_path = Path(path).resolve()
    manifest = load_case_pool_manifest(manifest_path)
    all_case_ids = _normalize_case_ids(manifest.get("all_case_ids", ()))
    train_case_ids = _normalize_case_ids(manifest.get("train_case_ids", all_case_ids))
    val_case_ids = _normalize_case_ids(manifest.get("val_case_ids", all_case_ids))
    packaged_manifest = _is_relative_to(manifest_path, PACKAGED_STRUCTGNN_ROOT)
    dataset_root_payload = manifest.get("dataset_root")
    use_packaged_defaults = False
    if dataset_root_payload in {None, ""}:
        if packaged_manifest:
            dataset_root = Path(DEFAULT_DATASET_ROOT)
            use_packaged_defaults = True
        else:
            dataset_root = None
    else:
        raw_dataset_root = Path(str(dataset_root_payload))
        if raw_dataset_root.is_absolute():
            if packaged_manifest and not raw_dataset_root.exists():
                dataset_root = Path(DEFAULT_DATASET_ROOT)
                use_packaged_defaults = True
            else:
                dataset_root = raw_dataset_root.resolve(strict=False)
        else:
            dataset_root = (PROJECT_ROOT / raw_dataset_root).resolve(strict=False)
        if packaged_manifest and _is_packaged_dataset_root(dataset_root):
            dataset_root = Path(DEFAULT_DATASET_ROOT).resolve(strict=False)
            use_packaged_defaults = True
    dataset_prefix_payload = manifest.get("dataset_prefix")
    if use_packaged_defaults and packaged_manifest:
        dataset_prefix = str(DEFAULT_DATASET_PREFIX).strip()
    else:
        dataset_prefix = str(dataset_prefix_payload).strip() if dataset_prefix_payload is not None else ""
        if packaged_manifest and not dataset_prefix:
            dataset_prefix = str(DEFAULT_DATASET_PREFIX).strip()
    reference_initial_sizing_payload = manifest.get("reference_initial_sizing")
    reference_initial_sizing = (
        coerce_sizing_dict(reference_initial_sizing_payload, require_positive=True)
        if reference_initial_sizing_payload is not None
        else None
    )
    return ResolvedCasePoolManifest(
        path=manifest_path,
        manifest=manifest,
        all_case_ids=all_case_ids,
        train_case_ids=train_case_ids,
        val_case_ids=val_case_ids,
        dataset_root=dataset_root,
        dataset_prefix=dataset_prefix or None,
        reference_initial_sizing=reference_initial_sizing,
    )


def write_case_pool_manifest(path: str | Path, manifest: Mapping[str, Any]) -> Path:
    manifest_path = Path(path).resolve()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(dict(manifest), indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path
