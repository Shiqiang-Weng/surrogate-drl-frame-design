try:
    from .masked_discrete_env import (
        GraphPaddingSpec,
        MaskedDiscreteSizingCasePoolEnv,
        NUM_MEMBER_EDGE_GROUPS,
        build_graph_padding_spec,
    )
except Exception:
    GraphPaddingSpec = None
    MaskedDiscreteSizingCasePoolEnv = None
    NUM_MEMBER_EDGE_GROUPS = None
    build_graph_padding_spec = None

try:
    from .size_optimization_env import DesignPerformance, StructGNNSizeOptimizationEnv
except Exception:
    DesignPerformance = None
    StructGNNSizeOptimizationEnv = None

__all__ = [
    "DesignPerformance",
    "GraphPaddingSpec",
    "MaskedDiscreteSizingCasePoolEnv",
    "NUM_MEMBER_EDGE_GROUPS",
    "StructGNNSizeOptimizationEnv",
    "build_graph_padding_spec",
]
