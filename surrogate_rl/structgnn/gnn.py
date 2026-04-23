from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing


def MLP(
    input_dim: int,
    hidden_dim,
    output_dim: int,
    act: bool = False,
    dropout: bool = False,
    p: float = 0.5,
    **kwargs,
) -> nn.Sequential:
    del kwargs
    if hidden_dim is None:
        hidden_dims = []
    elif isinstance(hidden_dim, int):
        hidden_dims = [hidden_dim]
    else:
        hidden_dims = list(hidden_dim)

    layer_dims = [input_dim, *hidden_dims, output_dim]
    layers: list[nn.Module] = []
    linear_count = len(layer_dims) - 1

    for index in range(linear_count):
        layers.append(nn.Linear(layer_dims[index], layer_dims[index + 1]))
        if act and index != linear_count - 1:
            layers.append(nn.ReLU())
        if dropout:
            layers.append(nn.Dropout(p=p))

    return nn.Sequential(*layers)


class GraphNetworkLayer(MessagePassing):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        edge_attr_dim: int = 3,
        message_dim: int | None = None,
        aggr: str = "mean",
    ) -> None:
        super().__init__(aggr=aggr)
        resolved_message_dim = input_dim if message_dim is None else message_dim
        self.messageMLP = MLP(input_dim * 2 + edge_attr_dim, [], resolved_message_dim, act=False, dropout=False)
        self.outputMLP = MLP(input_dim + resolved_message_dim, [], output_dim, act=False, dropout=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i: torch.Tensor, x_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return self.messageMLP(torch.cat((x_i, x_j, edge_attr), dim=-1))

    def update(self, aggr_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.outputMLP(torch.cat((x, aggr_out), dim=-1))


class StructureGraphNetworkEdgePseudo(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        aggr: str,
        edge_attr_dim: int,
        gnn_act: bool = True,
        gnn_dropout: bool = True,
        dropout_p: float = 0.0,
        edge_out_drift_dim: int = 4,
        edge_out_period_ratio_dim: int = 1,
        edge_out_end_dim: int = 2,
        **kwargs,
    ) -> None:
        super().__init__()
        del kwargs
        self.gnn_act = gnn_act
        self.gnn_dropout = gnn_dropout
        self.dropout_p = dropout_p
        self.edge_out_drift_dim = edge_out_drift_dim
        self.edge_out_period_ratio_dim = edge_out_period_ratio_dim
        self.edge_out_end_dim = edge_out_end_dim
        self.edge_out_dim = (
            self.edge_out_drift_dim
            + self.edge_out_period_ratio_dim
            + self.edge_out_end_dim
        )

        self.encoder = MLP(input_dim, [], hidden_dim, act=False, dropout=False)
        self.conv_layer = GraphNetworkLayer(hidden_dim, hidden_dim, aggr=aggr, edge_attr_dim=edge_attr_dim)

        edge_input_dim = hidden_dim * 2 + edge_attr_dim
        self.edge_encoder = MLP(edge_input_dim, [hidden_dim], hidden_dim, act=True, dropout=False)
        self.edge_drift_decoder = MLP(hidden_dim, [64], edge_out_drift_dim, act=True, dropout=False)
        self.edge_period_ratio_decoder = MLP(hidden_dim, [64], edge_out_period_ratio_dim, act=True, dropout=False)
        self.edge_end_decoder = MLP(hidden_dim, [128], edge_out_end_dim, act=True, dropout=False)

    def _run_gnn_layers(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        layer_num: int,
    ) -> torch.Tensor:
        resolved_layer_num = int(layer_num)
        if resolved_layer_num <= 0:
            raise ValueError(f"layer_num must be positive, got {resolved_layer_num}")

        for _ in range(resolved_layer_num):
            x = self.conv_layer(x, edge_index, edge_attr)
            if self.gnn_act:
                x = F.relu(x)
            if self.gnn_dropout:
                x = F.dropout(x, p=self.dropout_p, training=self.training)
        return x

    def _build_edge_state(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        edge_i = edge_index[0]
        edge_j = edge_index[1]
        edge_state = torch.cat((x[edge_i], x[edge_j], edge_attr), dim=-1)
        return self.edge_encoder(edge_state)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        layer_num: int,
    ) -> torch.Tensor:
        x = self.encoder(x)
        x = self._run_gnn_layers(x, edge_index, edge_attr, layer_num)

        edge_state = self._build_edge_state(x, edge_index, edge_attr)
        edge_out_drift = self.edge_drift_decoder(edge_state)
        edge_out_period_ratio = self.edge_period_ratio_decoder(edge_state)
        edge_out_end = self.edge_end_decoder(edge_state)

        return torch.cat(
            [edge_out_drift, edge_out_period_ratio, edge_out_end],
            dim=1,
        )


class L1Loss(nn.Module):
    def __init__(self, reduction: str = "sum") -> None:
        super().__init__()
        if reduction not in {"sum", "mean"}:
            raise ValueError(f"Unsupported reduction: {reduction}")
        self.reduction = reduction

    def _reduce(self, values: torch.Tensor) -> torch.Tensor:
        if values.numel() == 0:
            return values.sum() * 0.0
        if self.reduction == "sum":
            return values.sum()
        return values.mean()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        accuracy_threshold: float,
    ) -> torch.Tensor:
        condition = torch.abs(target) > accuracy_threshold
        values = torch.abs(target[condition] - pred[condition])
        return self._reduce(values)


class L2Loss(nn.Module):
    def __init__(self, reduction: str = "sum") -> None:
        super().__init__()
        if reduction not in {"sum", "mean"}:
            raise ValueError(f"Unsupported reduction: {reduction}")
        self.reduction = reduction

    def _reduce(self, values: torch.Tensor) -> torch.Tensor:
        if values.numel() == 0:
            return values.sum() * 0.0
        if self.reduction == "sum":
            return values.sum()
        return values.mean()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        accuracy_threshold: float,
    ) -> torch.Tensor:
        condition = torch.abs(target) > accuracy_threshold
        values = torch.abs(target[condition] - pred[condition]) ** 2
        return self._reduce(values)


GraphNetwork_layer = GraphNetworkLayer
Structure_GraphNetwork_pseudo = StructureGraphNetworkEdgePseudo
L1_Loss = L1Loss
L2_Loss = L2Loss

MODEL_REGISTRY = {
    "StructureGraphNetworkEdgePseudo": StructureGraphNetworkEdgePseudo,
    "Structure_GraphNetwork_pseudo": StructureGraphNetworkEdgePseudo,
}


def get_model_class(model_name: str):
    try:
        return MODEL_REGISTRY[model_name]
    except KeyError as exc:
        available = ", ".join(sorted(MODEL_REGISTRY.keys()))
        raise ValueError(f'Unknown model "{model_name}". Available models: {available}') from exc


__all__ = [
    "GraphNetworkLayer",
    "GraphNetwork_layer",
    "L1Loss",
    "L1_Loss",
    "L2Loss",
    "L2_Loss",
    "MLP",
    "MODEL_REGISTRY",
    "StructureGraphNetworkEdgePseudo",
    "Structure_GraphNetwork_pseudo",
    "get_model_class",
]
