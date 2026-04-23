from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

from torch_geometric.data import Data

from ..structgnn import StructGNNSurrogate, _infer_layer_num


@dataclass(frozen=True)
class CaseGraphSignature:
    node_count: int
    edge_count: int
    node_feature_dim: int
    edge_feature_dim: int
    layer_num: int

    def key(self) -> Tuple[int, int, int, int, int]:
        return (
            int(self.node_count),
            int(self.edge_count),
            int(self.node_feature_dim),
            int(self.edge_feature_dim),
            int(self.layer_num),
        )

    def as_dict(self) -> Dict[str, int]:
        return {
            "node_count": int(self.node_count),
            "edge_count": int(self.edge_count),
            "node_feature_dim": int(self.node_feature_dim),
            "edge_feature_dim": int(self.edge_feature_dim),
            "layer_num": int(self.layer_num),
        }


def case_graph_signature(graph: Data) -> CaseGraphSignature:
    return CaseGraphSignature(
        node_count=int(graph.x.shape[0]),
        edge_count=int(graph.edge_attr.shape[0]),
        node_feature_dim=int(graph.x.shape[1]),
        edge_feature_dim=int(graph.edge_attr.shape[1]),
        layer_num=int(_infer_layer_num(graph)),
    )


def load_case_signature(surrogate: StructGNNSurrogate, case_id: int) -> CaseGraphSignature:
    graph = surrogate.load_case_graph(case_id)
    return case_graph_signature(graph)


def bucket_case_ids_by_signature(
    surrogate: StructGNNSurrogate,
    case_ids: Iterable[int],
) -> Dict[Tuple[int, int, int, int, int], List[int]]:
    buckets: Dict[Tuple[int, int, int, int, int], List[int]] = {}
    for case_id in case_ids:
        signature = load_case_signature(surrogate=surrogate, case_id=int(case_id))
        buckets.setdefault(signature.key(), []).append(int(case_id))
    return buckets
