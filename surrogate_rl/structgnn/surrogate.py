from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
from torch_geometric.data import Data

from ..structgnn_norms import parse_norm_dict
from .assets import (
    DEFAULT_CHECKPOINT_MEMBER,
    DEFAULT_CONFIG_MEMBER,
    DEFAULT_DATASET_ROOT,
    DEFAULT_DEVICE,
    DEFAULT_LOG_MEMBER,
    DEFAULT_NORM_MEMBER,
    DEFAULT_STRUCTGNN_ROOT,
    LEGACY_PACKAGED_NORM_JSON,
    PACKAGED_NORM_JSON,
    resolve_dataset_prefix,
)
from .modeling import EDGE_TARGET_FIELD_NAMES, NODE_TARGET_FIELD_NAMES, SurrogatePrediction, _infer_layer_num, build_structgnn_model
from .storage import StructGNNAssetReader, StructGNNCaseGraphRepository, _cache_path, _read_torch_object


def _strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    keys = list(state_dict.keys())
    if keys and all(key.startswith("module.") for key in keys):
        return {key[len("module.") :]: value for key, value in state_dict.items()}
    return state_dict


def _load_model_state_compat(model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
    candidates = [state_dict, _strip_module_prefix(state_dict)]
    last_error: Exception | None = None
    for candidate in candidates:
        try:
            model.load_state_dict(candidate, strict=True)
            return
        except RuntimeError as exc:
            last_error = exc
    raise RuntimeError(f"Unable to load StructGNN checkpoint strictly: {last_error}") from last_error


def _load_json_if_exists(path: Path) -> Dict[str, object] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _field_names_for_mode(output_mode: str) -> Dict[str, list[str]]:
    return {
        "x": [
            "n_x",
            "n_y",
            "l_x",
            "l_y",
            "h",
            "N_f",
            "L_x",
            "L_y",
            "H_tot",
            "i",
            "j",
            "k",
            "x",
            "y",
            "z",
            "is_upper",
            "is_base",
            "m_SW_col",
            "m_SW_beam",
            "m_SW_slab",
            "m_DL_slab",
            "m_DL_beam",
            "m_LL_slab",
            "m_total",
            "comb_dead_factor",
            "comb_live_factor",
            "comb_eq_factor",
        ],
        "edge_attr": [
            "chi_beam",
            "chi_col",
            "b",
            "h",
            "A",
            "L",
            "E",
            "Ix",
            "Iy",
            "f_c",
            "ftd",
            "I3_factor",
        ],
        "y": list(EDGE_TARGET_FIELD_NAMES if output_mode == "edge" else NODE_TARGET_FIELD_NAMES),
    }


def _x_group_specs() -> Dict[str, Dict[str, object]]:
    return {
        "x_grid_count": {"indices": [0, 1, 5]},
        "x_local_span": {"indices": [2, 3, 4]},
        "x_global_span": {"indices": [6, 7, 8]},
        "x_grid_index": {"indices": [9, 10, 11]},
        "x_coord": {"indices": [12, 13, 14]},
        "x_node_flags": {"indices": [15, 16], "fixed_scale": 1.0},
        "x_load_components": {"indices": [17, 18, 19, 20, 21, 22]},
        "x_load_total": {"indices": [23]},
        "x_comb_factors": {"indices": [24, 25, 26]},
    }


def _edge_group_specs() -> Dict[str, Dict[str, object]]:
    return {
        "edge_binary": {"indices": [0, 1], "fixed_scale": 1.0},
        "edge_section_dims": {"indices": [2, 3]},
        "edge_area": {"indices": [4]},
        "edge_length": {"indices": [5]},
        "edge_modulus": {"indices": [6]},
        "edge_inertia": {"indices": [7, 8]},
        "edge_strength": {"indices": [9, 10]},
        "edge_i3_factor": {"indices": [11]},
    }


def _node_y_group_specs() -> Dict[str, Dict[str, object]]:
    return {
        "y_group_period": {"indices": [0, 1, 2]},
        "y_group_drift": {"indices": [3, 4]},
        "y_comb_P": {"indices": [5, 6]},
        "y_comb_M3": {"indices": [7, 8, 9, 10]},
    }


def _edge_y_group_specs() -> Dict[str, Dict[str, object]]:
    return {
        "y_group_drift": {"indices": [0, 1, 2, 3]},
        "y_group_period_ratio": {"indices": [4]},
        "y_group_end_force": {"indices": [5, 6]},
    }


def _init_group_dict(specs: Dict[str, Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    result: Dict[str, Dict[str, object]] = {}
    for name, spec in specs.items():
        fixed_scale = float(spec["fixed_scale"]) if "fixed_scale" in spec else 0.0
        result[name] = {
            "indices": [int(index) for index in spec["indices"]],
            "max_abs": fixed_scale,
            "fixed_scale": "fixed_scale" in spec,
        }
    return result


def _finalize_group_scales(group_dict: Dict[str, Dict[str, object]]) -> None:
    for group in group_dict.values():
        if group.get("fixed_scale", False):
            continue
        if float(group["max_abs"]) <= 0.0:
            group["max_abs"] = 1.0


def _update_group_max(group_dict: Dict[str, Dict[str, object]], tensor: torch.Tensor) -> None:
    if tensor is None or tensor.numel() == 0:
        return
    for group in group_dict.values():
        indices = list(group["indices"])
        if len(indices) == 0:
            continue
        group["max_abs"] = max(
            float(group["max_abs"]),
            float(torch.max(torch.abs(tensor[:, indices])).item()),
        )


def _iter_dataset_graphs(repository: StructGNNCaseGraphRepository):
    dataset_members = tuple(repository.reader.list_names(repository.dataset_prefix))
    for member_name in dataset_members:
        normalized_name = str(member_name).replace("\\", "/")
        if normalized_name.lower().endswith(".pt"):
            yield _read_torch_object(repository.reader.read_bytes(normalized_name))
            continue
        if not normalized_name.lower().endswith(".zip"):
            continue
        archive_bytes = repository.reader.read_bytes(normalized_name)
        import io
        import zipfile

        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as inner_zip:
            for inner_name in inner_zip.namelist():
                if str(inner_name).lower().endswith(".pt"):
                    yield _read_torch_object(inner_zip.read(inner_name))


def _norm_uses_edge_schema(norm_dict: Dict[str, object]) -> bool:
    field_names = norm_dict.get("field_names", {})
    y_fields = field_names.get("y", []) if isinstance(field_names, dict) else []
    return len(list(y_fields)) == len(EDGE_TARGET_FIELD_NAMES) and "y_group_end_force" in norm_dict.get("y_groups", {})


def _build_norm_dict_from_dataset(
    dataset_repository: StructGNNCaseGraphRepository,
    output_mode: str,
    base_norm_dict: Dict[str, object] | None = None,
) -> Dict[str, object]:
    norm_dict = copy.deepcopy(base_norm_dict) if base_norm_dict is not None else {}
    norm_dict["schema"] = "StructGNN_v2_max_abs"
    norm_dict["field_names"] = _field_names_for_mode(output_mode)
    norm_dict["x_groups"] = copy.deepcopy(norm_dict.get("x_groups") or _init_group_dict(_x_group_specs()))
    norm_dict["edge_groups"] = copy.deepcopy(norm_dict.get("edge_groups") or _init_group_dict(_edge_group_specs()))
    norm_dict["y_groups"] = _init_group_dict(_edge_y_group_specs() if output_mode == "edge" else _node_y_group_specs())

    found_any_graph = False
    for graph in _iter_dataset_graphs(dataset_repository):
        found_any_graph = True
        _update_group_max(norm_dict["x_groups"], graph.x)
        _update_group_max(norm_dict["edge_groups"], graph.edge_attr)
        _update_group_max(norm_dict["y_groups"], graph.y)

    if not found_any_graph and base_norm_dict is not None and output_mode == "edge":
        legacy_y_groups = base_norm_dict.get("y_groups", {})
        drift_scale = float(legacy_y_groups.get("y_group_drift", {}).get("max_abs", 1.0))
        period_scale = float(legacy_y_groups.get("y_group_period", {}).get("max_abs", 1.0))
        end_scale = max(
            float(legacy_y_groups.get("y_comb_P", {}).get("max_abs", 1.0)),
            float(legacy_y_groups.get("y_comb_M3", {}).get("max_abs", 1.0)),
        )
        norm_dict["y_groups"]["y_group_drift"]["max_abs"] = max(drift_scale, 1.0)
        norm_dict["y_groups"]["y_group_period_ratio"]["max_abs"] = max(period_scale, 1.0)
        norm_dict["y_groups"]["y_group_end_force"]["max_abs"] = max(end_scale, 1.0)

    _finalize_group_scales(norm_dict["x_groups"])
    _finalize_group_scales(norm_dict["edge_groups"])
    _finalize_group_scales(norm_dict["y_groups"])
    return norm_dict


def _load_norm_dict(
    reader: StructGNNAssetReader,
    norm_member: str | None,
    log_member: str | None,
    *,
    dataset_root: Path,
    dataset_prefix: str | None,
    output_mode: str,
) -> Dict[str, object]:
    loaded_norm_dict: Dict[str, object] | None = None
    if norm_member:
        try:
            loaded_norm_dict = json.loads(reader.read_text(norm_member))
        except FileNotFoundError:
            pass
    if loaded_norm_dict is None and log_member:
        try:
            loaded_norm_dict = parse_norm_dict(reader.read_text(log_member))
        except (FileNotFoundError, ValueError):
            loaded_norm_dict = None
    if loaded_norm_dict is None:
        for candidate in (PACKAGED_NORM_JSON, LEGACY_PACKAGED_NORM_JSON):
            if candidate.exists():
                loaded_norm_dict = _load_json_if_exists(candidate)
                if loaded_norm_dict is not None:
                    break
    if output_mode == "edge" and loaded_norm_dict is not None and _norm_uses_edge_schema(loaded_norm_dict):
        return loaded_norm_dict
    if loaded_norm_dict is not None and output_mode != "edge":
        return loaded_norm_dict
    dataset_repository = StructGNNCaseGraphRepository(dataset_root=dataset_root, dataset_prefix=dataset_prefix)
    return _build_norm_dict_from_dataset(
        dataset_repository=dataset_repository,
        output_mode=output_mode,
        base_norm_dict=loaded_norm_dict,
    )


def _build_scale_vector(group_dict: Dict[str, Dict[str, object]]) -> torch.Tensor:
    max_index = max(max(int(index) for index in group["indices"]) for group in group_dict.values())
    scales = torch.ones(max_index + 1, dtype=torch.float32)
    for group in group_dict.values():
        scale = float(group["max_abs"])
        if scale == 0.0:
            scale = 1.0
        for index in group["indices"]:
            scales[int(index)] = scale
    return scales


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    requested = str(device).strip().lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


@dataclass(frozen=True)
class _SharedStructGNNBundle:
    config: Dict[str, object]
    norm_dict: Dict[str, object]
    model: nn.Module
    x_scale: torch.Tensor
    edge_scale: torch.Tensor
    y_scale: torch.Tensor
    output_mode: str


class StructGNNSurrogate:
    _bundle_cache: Dict[tuple[str, str, str, str, str, str, str, str], _SharedStructGNNBundle] = {}

    def __init__(
        self,
        root: str | Path = DEFAULT_STRUCTGNN_ROOT,
        checkpoint_member: str = DEFAULT_CHECKPOINT_MEMBER,
        config_member: str = DEFAULT_CONFIG_MEMBER,
        log_member: str = DEFAULT_LOG_MEMBER,
        device: str | torch.device = DEFAULT_DEVICE,
        norm_member: str = DEFAULT_NORM_MEMBER,
        dataset_root: str | Path = DEFAULT_DATASET_ROOT,
        dataset_prefix: str | None = None,
    ) -> None:
        self.root = Path(root)
        self.dataset_root = Path(dataset_root)
        self.reader = StructGNNAssetReader(self.root)
        self.checkpoint_member = checkpoint_member
        self.config_member = config_member
        self.log_member = log_member
        self.norm_member = norm_member
        configured_dataset_prefix = dataset_prefix or os.getenv("STRUCTGNN_DATASET_PREFIX", "").strip()
        self._configured_dataset_prefix = str(configured_dataset_prefix).strip() or None
        self._case_repository: StructGNNCaseGraphRepository | None = None
        self.device = _resolve_device(device)
        self._edge_index_cache: Dict[int, torch.Tensor] = {}

        bundle = self._get_or_create_bundle(
            root=self.root,
            checkpoint_member=self.checkpoint_member,
            config_member=self.config_member,
            norm_member=self.norm_member,
            log_member=self.log_member,
            dataset_root=self.dataset_root,
            dataset_prefix=self._configured_dataset_prefix,
            device=self.device,
        )
        self.config = bundle.config
        self.norm_dict = bundle.norm_dict
        self.x_scale = bundle.x_scale
        self.edge_scale = bundle.edge_scale
        self.y_scale = bundle.y_scale
        self.model = bundle.model
        self.output_mode = bundle.output_mode

    @property
    def dataset_prefix(self) -> str:
        if self._case_repository is not None:
            return self._case_repository.dataset_prefix
        return self._configured_dataset_prefix or resolve_dataset_prefix(self.dataset_root)

    def _get_case_repository(self) -> StructGNNCaseGraphRepository:
        if self._case_repository is None:
            self._case_repository = StructGNNCaseGraphRepository(
                dataset_root=self.dataset_root,
                dataset_prefix=self._configured_dataset_prefix,
            )
        return self._case_repository

    @classmethod
    def _get_or_create_bundle(
        cls,
        root: Path,
        checkpoint_member: str,
        config_member: str,
        norm_member: str | None,
        log_member: str | None,
        dataset_root: Path,
        dataset_prefix: str | None,
        device: torch.device,
    ) -> _SharedStructGNNBundle:
        cache_key = (
            _cache_path(root),
            checkpoint_member,
            config_member,
            norm_member or "",
            log_member or "",
            _cache_path(dataset_root),
            dataset_prefix or "",
            str(device),
        )
        cached = cls._bundle_cache.get(cache_key)
        if cached is not None:
            return cached

        reader = StructGNNAssetReader(root)
        config = json.loads(reader.read_text(config_member))
        model, output_mode = build_structgnn_model(config)
        norm_dict = _load_norm_dict(
            reader,
            norm_member,
            log_member,
            dataset_root=dataset_root,
            dataset_prefix=dataset_prefix,
            output_mode=output_mode,
        )
        x_scale = _build_scale_vector(norm_dict["x_groups"]).to(device)
        edge_scale = _build_scale_vector(norm_dict["edge_groups"]).to(device)
        y_scale = _build_scale_vector(norm_dict["y_groups"]).to(device)

        checkpoint = _read_torch_object(reader.read_bytes(checkpoint_member))
        _load_model_state_compat(model, checkpoint["model_state_dict"])
        model.to(device)
        model.eval()

        bundle = _SharedStructGNNBundle(
            config=config,
            norm_dict=norm_dict,
            model=model,
            x_scale=x_scale,
            edge_scale=edge_scale,
            y_scale=y_scale,
            output_mode=output_mode,
        )
        cls._bundle_cache[cache_key] = bundle
        return bundle

    def _edge_index_on_device(self, edge_index: torch.Tensor) -> torch.Tensor:
        if self.device.type == "cpu":
            return edge_index
        cache_key = int(edge_index.data_ptr())
        cached = self._edge_index_cache.get(cache_key)
        if cached is None:
            cached = edge_index.to(self.device, non_blocking=True)
            self._edge_index_cache[cache_key] = cached
        return cached

    def predict(self, graph: Data) -> SurrogatePrediction:
        layer_num = _infer_layer_num(graph)
        x = graph.x if self.device.type == "cpu" else graph.x.to(self.device, non_blocking=True)
        edge_attr = graph.edge_attr if self.device.type == "cpu" else graph.edge_attr.to(self.device, non_blocking=True)
        edge_index = self._edge_index_on_device(graph.edge_index)
        x_norm = x / self.x_scale
        edge_norm = edge_attr / self.edge_scale
        with torch.inference_mode():
            y_norm = self.model(x_norm, edge_index, edge_norm, layer_num)
        y = y_norm * self.y_scale
        if self.device.type != "cpu":
            y_norm = y_norm.cpu()
            y = y.cpu()
        return SurrogatePrediction(y=y, y_normalized=y_norm, layer_num=layer_num, output_mode=self.output_mode)

    def available_case_ids(self) -> tuple[int, ...]:
        return self._get_case_repository().available_case_ids()

    def load_case_graph(self, case_id: int) -> Data:
        return self._get_case_repository().load_case_graph(case_id)


__all__ = [
    "StructGNNSurrogate",
    "_build_scale_vector",
    "_infer_layer_num",
]
