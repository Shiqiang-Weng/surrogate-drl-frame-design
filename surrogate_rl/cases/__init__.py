from __future__ import annotations

from .manifest import (
    CASE_POOL_MANIFEST_VERSION,
    GRAPH_FINGERPRINT_ROUND_DECIMALS,
    ResolvedCasePoolManifest,
    apply_reference_sizing_to_case_graph,
    build_case_pool_manifest,
    graph_fingerprint,
    load_case_pool_manifest,
    resolve_case_pool_manifest,
    write_case_pool_manifest,
)

__all__ = [
    "CASE_POOL_MANIFEST_VERSION",
    "CaseGraphSignature",
    "GRAPH_FINGERPRINT_ROUND_DECIMALS",
    "ResolvedCasePoolManifest",
    "StructGNNCaseGraphRepository",
    "apply_reference_sizing_to_case_graph",
    "build_case_pool_manifest",
    "bucket_case_ids_by_signature",
    "case_graph_signature",
    "graph_fingerprint",
    "load_case_pool_manifest",
    "load_case_signature",
    "resolve_case_pool_manifest",
    "write_case_pool_manifest",
]


def __getattr__(name: str):
    if name == "StructGNNCaseGraphRepository":
        from ..structgnn import StructGNNCaseGraphRepository

        value = StructGNNCaseGraphRepository
    elif name in {
        "CaseGraphSignature",
        "bucket_case_ids_by_signature",
        "case_graph_signature",
        "load_case_signature",
    }:
        from . import signature as signature_module

        value = getattr(signature_module, name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value
