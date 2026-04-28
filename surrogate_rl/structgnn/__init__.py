from __future__ import annotations

from importlib import import_module
from typing import Any

from .assets import (
    DEFAULT_CHECKPOINT_MEMBER,
    DEFAULT_CONFIG_MEMBER,
    DEFAULT_DATASET_PREFIX,
    DEFAULT_DATASET_ROOT,
    DEFAULT_DEVICE,
    DEFAULT_LOG_MEMBER,
    DEFAULT_NORM_MEMBER,
    DEFAULT_STRUCTGNN_ROOT,
    PACKAGED_CASE_POOL_MANIFEST,
    PACKAGED_STRUCTGNN_ROOT,
)
from .norms import parse_norm_dict

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "GraphNetworkLayer": ("gnn", "GraphNetworkLayer"),
    "GraphNetwork_layer": ("gnn", "GraphNetwork_layer"),
    "L1Loss": ("gnn", "L1Loss"),
    "L1_Loss": ("gnn", "L1_Loss"),
    "L2Loss": ("gnn", "L2Loss"),
    "L2_Loss": ("gnn", "L2_Loss"),
    "MLP": ("gnn", "MLP"),
    "MODEL_REGISTRY": ("gnn", "MODEL_REGISTRY"),
    "StructureGraphNetworkEdgePseudo": ("gnn", "StructureGraphNetworkEdgePseudo"),
    "Structure_GraphNetwork_pseudo": ("gnn", "Structure_GraphNetwork_pseudo"),
    "get_model_class": ("gnn", "get_model_class"),
    "EDGE_TARGET_FIELD_NAMES": ("modeling", "EDGE_TARGET_FIELD_NAMES"),
    "NODE_TARGET_FIELD_NAMES": ("modeling", "NODE_TARGET_FIELD_NAMES"),
    "SurrogatePrediction": ("modeling", "SurrogatePrediction"),
    "_infer_layer_num": ("modeling", "_infer_layer_num"),
    "_resolve_output_mode_from_config": ("modeling", "_resolve_output_mode_from_config"),
    "build_structgnn_model": ("modeling", "build_structgnn_model"),
    "StructGNNAssetReader": ("storage", "StructGNNAssetReader"),
    "StructGNNCaseGraphRepository": ("storage", "StructGNNCaseGraphRepository"),
    "_cache_path": ("storage", "_cache_path"),
    "_case_member_candidates": ("storage", "_case_member_candidates"),
    "_index_available_case_ids": ("storage", "_index_available_case_ids"),
    "_index_case_archives": ("storage", "_index_case_archives"),
    "_infer_dataset_prefix": ("storage", "_infer_dataset_prefix"),
    "_read_torch_object": ("storage", "_read_torch_object"),
    "StructGNNSurrogate": ("surrogate", "StructGNNSurrogate"),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(f".{module_name}", __name__), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_EXPORTS})


__all__ = [
    "DEFAULT_CHECKPOINT_MEMBER",
    "DEFAULT_CONFIG_MEMBER",
    "DEFAULT_DATASET_PREFIX",
    "DEFAULT_DATASET_ROOT",
    "DEFAULT_DEVICE",
    "DEFAULT_LOG_MEMBER",
    "DEFAULT_NORM_MEMBER",
    "DEFAULT_STRUCTGNN_ROOT",
    "PACKAGED_CASE_POOL_MANIFEST",
    "EDGE_TARGET_FIELD_NAMES",
    "GraphNetworkLayer",
    "GraphNetwork_layer",
    "L1Loss",
    "L1_Loss",
    "L2Loss",
    "L2_Loss",
    "MLP",
    "MODEL_REGISTRY",
    "NODE_TARGET_FIELD_NAMES",
    "PACKAGED_STRUCTGNN_ROOT",
    "StructureGraphNetworkEdgePseudo",
    "Structure_GraphNetwork_pseudo",
    "StructGNNAssetReader",
    "StructGNNCaseGraphRepository",
    "StructGNNSurrogate",
    "SurrogatePrediction",
    "_cache_path",
    "_case_member_candidates",
    "_index_available_case_ids",
    "_index_case_archives",
    "_infer_dataset_prefix",
    "_infer_layer_num",
    "_read_torch_object",
    "_resolve_output_mode_from_config",
    "build_structgnn_model",
    "get_model_class",
    "parse_norm_dict",
]
