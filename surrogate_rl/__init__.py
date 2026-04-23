try:
    from .action.design_space import (
        ACTION_DIM,
        ACTION_SEQUENCE,
        ACTION_SPECS,
        MAX_DISCRETE_ACTIONS,
        DiscreteActionSpec,
        beam_pair_candidates_mm,
        column_candidates_mm,
        sizing_from_discrete_actions,
    )
except Exception:
    ACTION_DIM = None
    ACTION_SEQUENCE = None
    ACTION_SPECS = None
    MAX_DISCRETE_ACTIONS = None
    DiscreteActionSpec = None
    beam_pair_candidates_mm = None
    column_candidates_mm = None
    sizing_from_discrete_actions = None

try:
    from .cases.signature import (
        CaseGraphSignature,
        bucket_case_ids_by_signature,
        case_graph_signature,
        load_case_signature,
    )
except Exception:
    CaseGraphSignature = None
    bucket_case_ids_by_signature = None
    case_graph_signature = None
    load_case_signature = None

try:
    from .environment.size_optimization_env import (
        DesignPerformance,
        RewardConfig,
        StructGNNSizeOptimizationEnv,
    )
except Exception:
    DesignPerformance = None
    RewardConfig = None
    StructGNNSizeOptimizationEnv = None

try:
    from .surrogate.structgnn import StructGNNSurrogate
except Exception:
    StructGNNSurrogate = None

try:
    from .evaluation.case_pool import (
        build_selection_key,
        evaluate_shared_policy,
        load_eval_history_state,
        selection_key_as_dict,
    )
except Exception:
    build_selection_key = None
    evaluate_shared_policy = None
    load_eval_history_state = None
    selection_key_as_dict = None

try:
    from .environment.masked_discrete_env import (
        GraphPaddingSpec,
        MaskedDiscreteSizingCasePoolEnv,
        build_graph_padding_spec,
    )
except Exception:
    GraphPaddingSpec = None
    MaskedDiscreteSizingCasePoolEnv = None
    build_graph_padding_spec = None

try:
    from .state_encoder.struct_graph_encoder import (
        GroupConditionedMaskableMultiInputActorCriticPolicy,
        StructGraphFeaturesExtractor,
        StructGraphStateEncoder,
        build_masked_ppo_policy_kwargs,
    )
except Exception:
    GroupConditionedMaskableMultiInputActorCriticPolicy = None
    StructGraphFeaturesExtractor = None
    StructGraphStateEncoder = None
    build_masked_ppo_policy_kwargs = None

try:
    from .reward.cli import add_reward_config_arguments, build_reward_config_from_args
except Exception:
    add_reward_config_arguments = None
    build_reward_config_from_args = None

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
