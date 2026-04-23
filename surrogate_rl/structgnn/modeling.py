from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data

from .gnn import GraphNetworkLayer, MLP, StructureGraphNetworkEdgePseudo, get_model_class


NODE_TARGET_FIELD_NAMES = (
    "T_trans_X",
    "T_trans_Y",
    "T_torsion",
    "story_drift_X_permille",
    "story_drift_Y_permille",
    "F0_COMB_P",
    "F1_COMB_P",
    "F2_COMB_M3",
    "F3_COMB_M3",
    "F4_COMB_M3",
    "F5_COMB_M3",
)
EDGE_TARGET_FIELD_NAMES = (
    "i_story_drift_X_permille",
    "i_story_drift_Y_permille",
    "j_story_drift_X_permille",
    "j_story_drift_Y_permille",
    "period_ratio_torsion_to_max_trans",
    "i_end_P_or_M3",
    "j_end_P_or_M3",
)
DEFAULT_NODE_INPUT_DIM = 27
DEFAULT_EDGE_ATTR_DIM = 12


class StructureGraphNetworkNodePseudo(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        aggr: str,
        edge_attr_dim: int,
        gnn_act: bool = True,
        gnn_dropout: bool = True,
        dropout_p: float = 0.0,
        node_out_t_dim: int = 3,
        node_out_drift_dim: int = 2,
        node_out_comb_p_dim: int = 2,
        node_out_comb_m3_dim: int = 4,
    ) -> None:
        super().__init__()
        self.gnn_act = gnn_act
        self.gnn_dropout = gnn_dropout
        self.dropout_p = dropout_p
        self.encoder = MLP(input_dim, [], hidden_dim, act=False, dropout=False)
        self.conv_layer = GraphNetworkLayer(hidden_dim, hidden_dim, edge_attr_dim=edge_attr_dim, aggr=aggr)
        self.node_t_decoder = MLP(hidden_dim, [64], node_out_t_dim, act=True, dropout=False)
        self.node_drift_decoder = MLP(hidden_dim, [64], node_out_drift_dim, act=True, dropout=False)
        self.node_comb_p_decoder = MLP(hidden_dim, [128], node_out_comb_p_dim, act=True, dropout=False)
        self.node_comb_m3_decoder = MLP(hidden_dim, [128], node_out_comb_m3_dim, act=True, dropout=False)

    def _run_layers(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, layer_num: int) -> torch.Tensor:
        for _ in range(int(layer_num)):
            x = self.conv_layer(x, edge_index, edge_attr)
            if self.gnn_act:
                x = F.relu(x)
            if self.gnn_dropout:
                x = F.dropout(x, p=self.dropout_p, training=self.training)
        return x

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, layer_num: int) -> torch.Tensor:
        x = self.encoder(x)
        x = self._run_layers(x, edge_index, edge_attr, layer_num)
        node_out_t = self.node_t_decoder(x)
        node_out_drift = self.node_drift_decoder(x)
        node_out_comb_p = self.node_comb_p_decoder(x)
        node_out_comb_m3 = self.node_comb_m3_decoder(x)
        return torch.cat([node_out_t, node_out_drift, node_out_comb_p, node_out_comb_m3], dim=1)


@dataclass
class SurrogatePrediction:
    y: torch.Tensor
    y_normalized: torch.Tensor
    layer_num: int
    output_mode: str = "node"


def _resolve_output_mode_from_config(config: Dict[str, object]) -> str:
    configured_output_mode = os.getenv("STRUCTGNN_OUTPUT_MODE", "").strip().lower()
    if configured_output_mode in {"edge", "node"}:
        return configured_output_mode

    explicit_candidates: list[object] = [config.get("output_mode")]
    runtime_cfg = config.get("runtime", {})
    if isinstance(runtime_cfg, dict):
        explicit_candidates.append(runtime_cfg.get("output_mode"))
    model_cfg = config.get("model", {})
    if isinstance(model_cfg, dict):
        explicit_candidates.append(model_cfg.get("output_mode"))
    for candidate in explicit_candidates:
        value = str(candidate).strip().lower() if candidate is not None else ""
        if value in {"edge", "node"}:
            return value

    dataset_cfg = config.get("dataset", {})
    if isinstance(dataset_cfg, dict):
        dataset_name = str(dataset_cfg.get("dataset_name", "")).strip().lower()
        if "edge" in dataset_name:
            return "edge"
    return "node"


def _infer_layer_num(graph: Data) -> int:
    n_f = float(torch.max(graph.x[:, 5]).item())
    if abs(n_f - round(n_f)) <= 1e-3 and 0 < round(n_f) <= 50:
        return int(round(n_f))
    k_value = float(torch.max(graph.x[:, 11]).item())
    return max(1, int(round(k_value)))


def build_structgnn_model(config: Dict[str, object]) -> tuple[nn.Module, str]:
    model_cfg = config["model"]
    if not isinstance(model_cfg, dict):
        raise TypeError("StructGNN config must contain a 'model' object.")
    output_mode = _resolve_output_mode_from_config(config)
    common_kwargs = {
        "input_dim": DEFAULT_NODE_INPUT_DIM,
        "hidden_dim": int(model_cfg["hidden_dim"]),
        "aggr": str(model_cfg["aggr"]),
        "edge_attr_dim": DEFAULT_EDGE_ATTR_DIM,
        "gnn_act": bool(model_cfg["gnn_act"]),
        "gnn_dropout": bool(model_cfg["gnn_dropout"]),
        "dropout_p": float(model_cfg["dropout_p"]),
    }
    if output_mode == "edge":
        model_name = str(model_cfg.get("model", "Structure_GraphNetwork_pseudo")).strip() or "Structure_GraphNetwork_pseudo"
        if model_name in {"Structure_GraphNetwork_pseudo", "StructureGraphNetworkEdgePseudo"}:
            model_class = StructureGraphNetworkEdgePseudo
        else:
            model_class = get_model_class(model_name)
        return model_class(**common_kwargs), output_mode
    return StructureGraphNetworkNodePseudo(**common_kwargs), output_mode


__all__ = [
    "DEFAULT_EDGE_ATTR_DIM",
    "DEFAULT_NODE_INPUT_DIM",
    "EDGE_TARGET_FIELD_NAMES",
    "GraphNetworkLayer",
    "MLP",
    "NODE_TARGET_FIELD_NAMES",
    "StructureGraphNetworkNodePseudo",
    "SurrogatePrediction",
    "_infer_layer_num",
    "_resolve_output_mode_from_config",
    "build_structgnn_model",
]
