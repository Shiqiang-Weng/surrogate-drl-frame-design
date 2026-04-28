from __future__ import annotations

from importlib import import_module
from typing import Any

_OPTIONAL_EXPORTS: dict[str, tuple[str, str]] = {
    "ACTION_DIM": ("action.design_space", "ACTION_DIM"),
    "ACTION_SEQUENCE": ("action.design_space", "ACTION_SEQUENCE"),
    "ACTION_SPECS": ("action.design_space", "ACTION_SPECS"),
    "MAX_DISCRETE_ACTIONS": ("action.design_space", "MAX_DISCRETE_ACTIONS"),
    "DiscreteActionSpec": ("action.design_space", "DiscreteActionSpec"),
    "beam_pair_candidates_mm": ("action.design_space", "beam_pair_candidates_mm"),
    "column_candidates_mm": ("action.design_space", "column_candidates_mm"),
    "sizing_from_discrete_actions": ("action.design_space", "sizing_from_discrete_actions"),
    "CaseGraphSignature": ("cases.signature", "CaseGraphSignature"),
    "bucket_case_ids_by_signature": ("cases.signature", "bucket_case_ids_by_signature"),
    "case_graph_signature": ("cases.signature", "case_graph_signature"),
    "load_case_signature": ("cases.signature", "load_case_signature"),
    "DesignPerformance": ("environment.size_optimization_env", "DesignPerformance"),
    "RewardConfig": ("environment.size_optimization_env", "RewardConfig"),
    "StructGNNSizeOptimizationEnv": ("environment.size_optimization_env", "StructGNNSizeOptimizationEnv"),
    "StructGNNSurrogate": ("surrogate.structgnn", "StructGNNSurrogate"),
    "build_selection_key": ("evaluation.case_pool", "build_selection_key"),
    "evaluate_shared_policy": ("evaluation.case_pool", "evaluate_shared_policy"),
    "load_eval_history_state": ("evaluation.case_pool", "load_eval_history_state"),
    "selection_key_as_dict": ("evaluation.case_pool", "selection_key_as_dict"),
    "GraphPaddingSpec": ("environment.masked_discrete_env", "GraphPaddingSpec"),
    "MaskedDiscreteSizingCasePoolEnv": ("environment.masked_discrete_env", "MaskedDiscreteSizingCasePoolEnv"),
    "build_graph_padding_spec": ("environment.masked_discrete_env", "build_graph_padding_spec"),
    "GroupConditionedMaskableMultiInputActorCriticPolicy": (
        "state_encoder.struct_graph_encoder",
        "GroupConditionedMaskableMultiInputActorCriticPolicy",
    ),
    "StructGraphFeaturesExtractor": ("state_encoder.struct_graph_encoder", "StructGraphFeaturesExtractor"),
    "StructGraphStateEncoder": ("state_encoder.struct_graph_encoder", "StructGraphStateEncoder"),
    "build_masked_ppo_policy_kwargs": ("state_encoder.struct_graph_encoder", "build_masked_ppo_policy_kwargs"),
    "add_reward_config_arguments": ("reward.cli", "add_reward_config_arguments"),
    "build_reward_config_from_args": ("reward.cli", "build_reward_config_from_args"),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute_name = _OPTIONAL_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    try:
        value = getattr(import_module(f".{module_name}", __name__), attribute_name)
    except Exception:
        value = None
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_OPTIONAL_EXPORTS})


__all__ = [
    "ACTION_DIM",
    "ACTION_SEQUENCE",
    "ACTION_SPECS",
    "CaseGraphSignature",
    "DesignPerformance",
    "DiscreteActionSpec",
    "build_selection_key",
    "GraphPaddingSpec",
    "MAX_DISCRETE_ACTIONS",
    "MaskedDiscreteSizingCasePoolEnv",
    "RewardConfig",
    "GroupConditionedMaskableMultiInputActorCriticPolicy",
    "StructGraphFeaturesExtractor",
    "StructGraphStateEncoder",
    "StructGNNSizeOptimizationEnv",
    "StructGNNSurrogate",
    "beam_pair_candidates_mm",
    "bucket_case_ids_by_signature",
    "build_graph_padding_spec",
    "build_masked_ppo_policy_kwargs",
    "case_graph_signature",
    "column_candidates_mm",
    "evaluate_shared_policy",
    "load_case_signature",
    "load_eval_history_state",
    "selection_key_as_dict",
    "sizing_from_discrete_actions",
    "add_reward_config_arguments",
    "build_reward_config_from_args",
]
