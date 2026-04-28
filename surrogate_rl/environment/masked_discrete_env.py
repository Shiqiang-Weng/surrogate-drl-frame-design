from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, Sequence

import gymnasium as gym
import numpy as np

from ..action.design_space import (
    ACTION_DIM,
    MAX_DISCRETE_ACTIONS,
    action_candidate_mask,
    action_candidates,
    action_spec,
    apply_discrete_action_to_sizing,
    empty_sizing_dict,
)
from .size_optimization_env import (
    X_INDEX_I,
    X_INDEX_J,
    X_INDEX_K,
    StructGNNSizeOptimizationEnv,
    _apply_sizing_to_graph,
    summarize_prediction,
)
from ..surrogate.structgnn import StructGNNSurrogate, _infer_layer_num


SURROGATE_EDGE_OUTPUT_FIELDS = (
    "i_story_drift_X_permille",
    "i_story_drift_Y_permille",
    "j_story_drift_X_permille",
    "j_story_drift_Y_permille",
    "period_ratio_torsion_to_max_trans",
    "i_end_P_or_M3",
    "j_end_P_or_M3",
)
SURROGATE_EDGE_OUTPUT_DIM = len(SURROGATE_EDGE_OUTPUT_FIELDS)
NUM_MEMBER_EDGE_GROUPS = ACTION_DIM


@dataclass(frozen=True)
class GraphPaddingSpec:
    max_nodes: int
    max_edges: int
    node_feature_dim: int
    edge_feature_dim: int
    decision_feature_dim: int
    max_layer_num: int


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


def build_graph_padding_spec(
    case_ids: Sequence[int],
    surrogate: StructGNNSurrogate | None = None,
) -> GraphPaddingSpec:
    normalized_case_ids = _normalize_case_ids(case_ids)
    shared_surrogate = surrogate or StructGNNSurrogate(device="cpu")
    surrogate_output_dim = int(shared_surrogate.y_scale.shape[0])

    max_nodes = 0
    max_edges = 0
    max_layer_num = 0
    node_feature_dim: int | None = None
    edge_feature_dim: int | None = None
    decision_feature_dim = 2 + 2 * ACTION_DIM

    for case_id in normalized_case_ids:
        graph = shared_surrogate.load_case_graph(case_id)
        current_node_feature_dim = int(graph.x.shape[1])
        current_edge_feature_dim = int(graph.edge_attr.shape[1]) + int(surrogate_output_dim)
        if node_feature_dim is None:
            node_feature_dim = current_node_feature_dim
        elif node_feature_dim != current_node_feature_dim:
            raise ValueError(
                f"Inconsistent node feature dimensions across case pool: {node_feature_dim} vs {current_node_feature_dim}.",
            )
        if edge_feature_dim is None:
            edge_feature_dim = current_edge_feature_dim
        elif edge_feature_dim != current_edge_feature_dim:
            raise ValueError(
                f"Inconsistent edge feature dimensions across case pool: {edge_feature_dim} vs {current_edge_feature_dim}.",
            )

        max_nodes = max(max_nodes, int(graph.x.shape[0]))
        max_edges = max(max_edges, int(graph.edge_attr.shape[0]))
        max_layer_num = max(max_layer_num, int(_infer_layer_num(graph)))

    if node_feature_dim is None or edge_feature_dim is None:
        raise RuntimeError("Unable to infer graph padding dimensions from the supplied case ids.")
    return GraphPaddingSpec(
        max_nodes=int(max_nodes),
        max_edges=int(max_edges),
        node_feature_dim=int(node_feature_dim),
        edge_feature_dim=int(edge_feature_dim),
        decision_feature_dim=int(decision_feature_dim),
        max_layer_num=int(max_layer_num),
    )


def _horizontal_group_index(i: int, j: int, max_i: int, max_j: int) -> int:
    if i in {0, max_i} and j in {0, max_j}:
        return 0
    if i in {0, max_i} or j in {0, max_j}:
        return 1
    return 2


def _member_group_action_index(kind: str, group_id: int, position: str) -> int:
    for action_index in range(ACTION_DIM):
        spec = action_spec(action_index)
        if spec.kind == str(kind) and int(spec.group_id) == int(group_id) and spec.position == str(position):
            return int(action_index)
    raise KeyError(f"Unable to map member group ({kind}, {group_id}, {position}) to an action index.")


def _build_edge_member_group_ids(base_env: StructGNNSizeOptimizationEnv) -> np.ndarray:
    edge_count = int(base_env.template_graph.edge_attr.shape[0])
    group_ids = np.full((edge_count,), fill_value=-1, dtype=np.int64)
    for member_group in base_env.member_groups.values():
        action_index = _member_group_action_index(
            kind=member_group.kind,
            group_id=member_group.group_id,
            position=member_group.position,
        )
        group_ids[member_group.edge_indices.detach().cpu().numpy().astype(np.int64, copy=False)] = int(action_index)
    return group_ids


def _pad_matrix(values: np.ndarray, target_rows: int) -> np.ndarray:
    if int(values.shape[0]) > int(target_rows):
        raise ValueError(f"Cannot pad matrix with {values.shape[0]} rows into target size {target_rows}.")
    padded = np.zeros((int(target_rows), int(values.shape[1])), dtype=values.dtype)
    padded[: values.shape[0]] = values
    return padded


def _pad_vector(values: np.ndarray, target_size: int, pad_value: int) -> np.ndarray:
    if int(values.shape[0]) > int(target_size):
        raise ValueError(f"Cannot pad vector with {values.shape[0]} elements into target size {target_size}.")
    padded = np.full((int(target_size),), fill_value=pad_value, dtype=values.dtype)
    padded[: values.shape[0]] = values
    return padded


def _pad_edge_index(edge_index: np.ndarray, target_edges: int) -> np.ndarray:
    if int(edge_index.shape[1]) > int(target_edges):
        raise ValueError(f"Cannot pad edge index with {edge_index.shape[1]} edges into target size {target_edges}.")
    padded = np.full((2, int(target_edges)), fill_value=-1, dtype=np.int64)
    padded[:, : edge_index.shape[1]] = edge_index.astype(np.int64, copy=False)
    return padded


def _prefix_mask(count: int, target_size: int) -> np.ndarray:
    if int(count) > int(target_size):
        raise ValueError(f"Cannot create mask with count {count} into target size {target_size}.")
    mask = np.zeros((int(target_size),), dtype=np.float32)
    mask[: int(count)] = 1.0
    return mask


class _BaseMaskedDiscreteSizingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        base_env: StructGNNSizeOptimizationEnv,
        use_normalized_graph_features: bool = True,
        use_normalized_surrogate_output: bool = True,
        padding_spec: GraphPaddingSpec | None = None,
    ) -> None:
        super().__init__()
        self.use_normalized_graph_features = bool(use_normalized_graph_features)
        self.use_normalized_surrogate_output = bool(use_normalized_surrogate_output)
        self.padding_spec = padding_spec or build_graph_padding_spec((int(base_env.case_id),), surrogate=base_env.surrogate)
        self.current_action_index = 0
        self.partial_sizing = empty_sizing_dict()
        self.selected_actions = np.full((ACTION_DIM,), fill_value=-1, dtype=np.int64)
        self.base_env = base_env
        self.edge_member_group_ids = np.empty((0,), dtype=np.int64)
        self.layer_num = 0
        self._set_base_env(base_env)

        num_nodes = int(self.padding_spec.max_nodes)
        num_edges = int(self.padding_spec.max_edges)
        node_feature_dim = int(self.padding_spec.node_feature_dim)
        edge_feature_dim = int(self.padding_spec.edge_feature_dim)
        decision_feature_dim = int(self.padding_spec.decision_feature_dim)
        float_max = np.finfo(np.float32).max

        self.action_space = gym.spaces.Discrete(MAX_DISCRETE_ACTIONS)
        self.observation_space = gym.spaces.Dict(
            {
            "node_features": gym.spaces.Box(
                low=-float_max,
                high=float_max,
                shape=(num_nodes, node_feature_dim),
                dtype=np.float32,
            ),
            "edge_features": gym.spaces.Box(
                low=-float_max,
                high=float_max,
                shape=(num_edges, edge_feature_dim),
                dtype=np.float32,
            ),
            "decision_features": gym.spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(decision_feature_dim,),
                dtype=np.float32,
            ),
                "edge_index": gym.spaces.Box(
                    low=-1,
                    high=max(num_nodes - 1, 0),
                    shape=(2, num_edges),
                    dtype=np.int64,
                ),
                "edge_group_ids": gym.spaces.Box(
                    low=-1,
                    high=max(NUM_MEMBER_EDGE_GROUPS - 1, 0),
                    shape=(num_edges,),
                    dtype=np.int64,
                ),
                "node_mask": gym.spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(num_nodes,),
                    dtype=np.float32,
                ),
                "edge_mask": gym.spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(num_edges,),
                    dtype=np.float32,
                ),
            },
        )

    def _set_base_env(self, base_env: StructGNNSizeOptimizationEnv) -> None:
        self.base_env = base_env
        self.edge_member_group_ids = _build_edge_member_group_ids(self.base_env)
        self.layer_num = int(_infer_layer_num(self.base_env.template_graph))

    @property
    def edge_index_numpy(self) -> np.ndarray:
        return self.base_env.template_graph.edge_index.detach().cpu().numpy().astype(np.int64, copy=False)

    @property
    def edge_member_group_ids_numpy(self) -> np.ndarray:
        return self.edge_member_group_ids.astype(np.int64, copy=True)

    def _selected_action_features(self) -> np.ndarray:
        encoded = np.full((ACTION_DIM,), fill_value=-1.0, dtype=np.float32)
        for action_index, candidate_index in enumerate(self.selected_actions.tolist()):
            if candidate_index < 0:
                continue
            candidate_count = len(action_candidates(action_index))
            if candidate_count <= 1:
                encoded[action_index] = 1.0
                continue
            encoded[action_index] = float(candidate_index / (candidate_count - 1))
        return encoded

    def _decision_features(self) -> np.ndarray:
        progress = np.zeros((2,), dtype=np.float32)
        progress[0] = float(self.current_action_index / ACTION_DIM)
        progress[1] = float(self.current_action_index / max(ACTION_DIM - 1, 1))

        current_action_one_hot = np.zeros((ACTION_DIM,), dtype=np.float32)
        if self.current_action_index < ACTION_DIM:
            current_action_one_hot[self.current_action_index] = 1.0

        return np.concatenate(
            [
                progress,
                current_action_one_hot,
                self._selected_action_features(),
            ],
            axis=0,
        ).astype(np.float32, copy=False)

    def _materialize_sizing(self) -> Dict[str, Dict[str, int]]:
        sizing = copy.deepcopy(self.base_env.initial_sizing)
        for group_name, members in self.partial_sizing.items():
            for key, value in members.items():
                if int(value) > 0:
                    sizing[group_name][key] = int(value)
        return sizing

    def _observation(self) -> Dict[str, np.ndarray]:
        if self.base_env.last_prediction is None:
            raise RuntimeError("The wrapped sizing environment must be reset before requesting an observation.")
        surrogate_outputs = (
            self.base_env.last_prediction.y_normalized
            if self.use_normalized_surrogate_output
            else self.base_env.last_prediction.y
        )
        if self.use_normalized_graph_features:
            x_scale = self.base_env.surrogate.x_scale.to(self.base_env.current_graph.x.device)
            edge_scale = self.base_env.surrogate.edge_scale.to(self.base_env.current_graph.edge_attr.device)
            graph_x = self.base_env.current_graph.x / x_scale
            graph_edge_attr = self.base_env.current_graph.edge_attr / edge_scale
        else:
            graph_x = self.base_env.current_graph.x
            graph_edge_attr = self.base_env.current_graph.edge_attr
        node_features = graph_x.detach().cpu().numpy().astype(np.float32, copy=False)
        edge_features = np.concatenate(
            [
                graph_edge_attr.detach().cpu().numpy().astype(np.float32, copy=False),
                surrogate_outputs.detach().cpu().numpy().astype(np.float32, copy=False),
            ],
            axis=1,
        ).astype(np.float32, copy=False)
        observation = {
            "node_features": _pad_matrix(node_features, int(self.padding_spec.max_nodes)).astype(np.float32, copy=False),
            "edge_features": _pad_matrix(edge_features, int(self.padding_spec.max_edges)).astype(np.float32, copy=False),
            "decision_features": self._decision_features(),
            "edge_index": _pad_edge_index(self.edge_index_numpy, int(self.padding_spec.max_edges)),
            "edge_group_ids": _pad_vector(self.edge_member_group_ids_numpy, int(self.padding_spec.max_edges), pad_value=-1),
            "node_mask": _prefix_mask(node_features.shape[0], int(self.padding_spec.max_nodes)),
            "edge_mask": _prefix_mask(edge_features.shape[0], int(self.padding_spec.max_edges)),
        }
        return observation

    def action_masks(self) -> np.ndarray:
        if self.current_action_index >= ACTION_DIM:
            return np.zeros((self.action_space.n,), dtype=bool)
        current_sizing = copy.deepcopy(self.base_env.current_sizing)
        constrained_mask = action_candidate_mask(self.current_action_index, current_sizing)
        mask = np.zeros((self.action_space.n,), dtype=bool)
        mask[: constrained_mask.shape[0]] = constrained_mask
        return mask

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Dict[str, Any] | None = None,
    ) -> tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        del options
        super().reset(seed=seed)
        _, info = self.base_env.reset(seed=seed)
        self.current_action_index = 0
        self.partial_sizing = empty_sizing_dict()
        self.selected_actions.fill(-1)
        info = dict(info)
        info["action_sequence"] = [action_spec(index).name for index in range(ACTION_DIM)]
        info["action_mask"] = self.action_masks().astype(np.int8).tolist()
        info["edge_member_group_count"] = int(NUM_MEMBER_EDGE_GROUPS)
        info["use_normalized_graph_features"] = bool(self.use_normalized_graph_features)
        info["use_normalized_surrogate_output"] = bool(self.use_normalized_surrogate_output)
        surrogate_fields = self.base_env.surrogate.norm_dict.get("field_names", {}).get("y")
        info["surrogate_edge_output_fields"] = (
            list(surrogate_fields)
            if isinstance(surrogate_fields, list) and surrogate_fields
            else list(SURROGATE_EDGE_OUTPUT_FIELDS)
        )
        info["layer_num"] = int(self.layer_num)
        info["node_count"] = int(self.base_env.template_graph.x.shape[0])
        info["edge_count"] = int(self.base_env.template_graph.edge_attr.shape[0])
        if self.padding_spec is not None:
            info["graph_padding"] = {
                "max_nodes": int(self.padding_spec.max_nodes),
                "max_edges": int(self.padding_spec.max_edges),
                "max_layer_num": int(self.padding_spec.max_layer_num),
            }
        return self._observation(), info

    def step(self, action: int) -> tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        if self.current_action_index >= ACTION_DIM:
            raise RuntimeError("Episode has terminated. Call reset() before step().")

        current_mask = self.action_masks()
        action = int(action)
        if action < 0 or action >= self.action_space.n:
            raise ValueError(f"Action must be in [0, {self.action_space.n}), got {action}.")
        if not bool(current_mask[action]):
            raise ValueError(
                f"Action index {action} is infeasible for step {self.current_action_index} ({action_spec(self.current_action_index).name}).",
            )

        previous_performance = self.base_env.last_performance
        if previous_performance is None:
            raise RuntimeError("The wrapped sizing environment must be reset before step().")

        apply_discrete_action_to_sizing(self.partial_sizing, self.current_action_index, action)
        self.selected_actions[self.current_action_index] = action
        self.base_env.current_sizing = self._materialize_sizing()
        self.base_env.step_count = self.current_action_index + 1
        self.base_env.current_graph = _apply_sizing_to_graph(
            template_graph=self.base_env.template_graph,
            template_x=self.base_env.template_x,
            template_edge_attr=self.base_env.template_edge_attr,
            physical_mask=self.base_env.physical_mask,
            floor_node_indices=self.base_env.floor_node_indices,
            pseudo_indices=self.base_env.pseudo_indices,
            member_groups=self.base_env.member_groups,
            sizing=self.base_env.current_sizing,
        )
        self.base_env.last_prediction = self.base_env.surrogate.predict(self.base_env.current_graph)
        self.base_env.last_performance = self.base_env._evaluate_performance(
            self.base_env.current_sizing,
            self.base_env.last_prediction,
        )

        shaping_reward = self.base_env._shaping_reward(previous_performance, self.base_env.last_performance)
        self.current_action_index += 1
        terminated = self.current_action_index >= ACTION_DIM
        terminal_reward = self.base_env._terminal_reward(self.base_env.last_performance) if terminated else 0.0
        reward = float(shaping_reward + terminal_reward)

        current_spec = action_spec(self.current_action_index - 1)
        selected_candidate = action_candidates(current_spec.index)[action]
        info = {
            "case_id": self.base_env.case_id,
            "step_count": self.base_env.step_count,
            "action_index": int(current_spec.index),
            "action_name": current_spec.name,
            "action_kind": current_spec.kind,
            "selected_candidate": list(selected_candidate) if isinstance(selected_candidate, tuple) else int(selected_candidate),
            "selected_actions": self.selected_actions.astype(int).tolist(),
            "sizing": copy.deepcopy(self.base_env.current_sizing),
            "prediction_summary": summarize_prediction(self.base_env.last_prediction),
            "performance": self.base_env.last_performance.as_dict(),
            "reward": {
                "shaping_reward": float(shaping_reward),
                "terminal_reward": float(terminal_reward),
                "total_reward": float(reward),
            },
            "action_mask": self.action_masks().astype(np.int8).tolist() if not terminated else [],
            "graph_feature_dim": int(self.observation_space.spaces["node_features"].shape[-1]),
            "node_count": int(self.base_env.current_graph.x.shape[0]),
            "edge_count": int(self.base_env.current_graph.edge_attr.shape[0]),
        }
        return self._observation(), reward, terminated, False, info


class MaskedDiscreteSizingCasePoolEnv(_BaseMaskedDiscreteSizingEnv):
    metadata = {"render_modes": []}

    def __init__(
        self,
        case_ids: Sequence[int],
        surrogate: StructGNNSurrogate | None = None,
        reward_config=None,
        reference_concrete_volume: float | None = None,
        reference_initial_sizing: Dict[str, Dict[str, int]] | None = None,
        use_normalized_graph_features: bool = True,
        use_normalized_surrogate_output: bool = True,
        padding_spec: GraphPaddingSpec | None = None,
        sampling_mode: str = "random",
        initial_sizing_mode: str = "random_feasible",
    ) -> None:
        self.case_ids = _normalize_case_ids(case_ids)
        self.sampling_mode = str(sampling_mode).strip().lower()
        if self.sampling_mode not in {"random", "sequential"}:
            raise ValueError("sampling_mode must be one of {'random', 'sequential'}.")
        self.initial_sizing_mode = str(initial_sizing_mode).strip().lower()
        self.reward_config = reward_config
        self.reference_concrete_volume = reference_concrete_volume
        self.reference_initial_sizing = reference_initial_sizing
        self.shared_surrogate = surrogate or StructGNNSurrogate()
        self.case_rng = np.random.default_rng()
        self._next_case_index = 0
        self._random_case_cycle: list[int] = []
        self._random_case_cycle_index = 0
        self._base_env_cache: dict[int, StructGNNSizeOptimizationEnv] = {}

        prototype_env = self._get_or_create_base_env(self.case_ids[0])
        resolved_padding_spec = padding_spec or build_graph_padding_spec(self.case_ids, surrogate=self.shared_surrogate)
        super().__init__(
            base_env=prototype_env,
            use_normalized_graph_features=use_normalized_graph_features,
            use_normalized_surrogate_output=use_normalized_surrogate_output,
            padding_spec=resolved_padding_spec,
        )

    def _get_or_create_base_env(self, case_id: int) -> StructGNNSizeOptimizationEnv:
        case_id = int(case_id)
        cached = self._base_env_cache.get(case_id)
        if cached is not None:
            return cached
        base_env = StructGNNSizeOptimizationEnv(
            surrogate=self.shared_surrogate,
            case_id=case_id,
            max_steps=ACTION_DIM,
            reward_config=self.reward_config,
            reference_concrete_volume=self.reference_concrete_volume,
            initial_sizing_mode=self.initial_sizing_mode,
            reference_initial_sizing=self.reference_initial_sizing,
        )
        self._base_env_cache[case_id] = base_env
        return base_env

    def _sample_case_id(self) -> int:
        if len(self.case_ids) == 1:
            return int(self.case_ids[0])
        if self.sampling_mode == "sequential":
            case_id = int(self.case_ids[self._next_case_index % len(self.case_ids)])
            self._next_case_index = (self._next_case_index + 1) % len(self.case_ids)
            return case_id
        if self._random_case_cycle_index >= len(self._random_case_cycle):
            shuffled = self.case_rng.permutation(np.asarray(self.case_ids, dtype=np.int64))
            self._random_case_cycle = [int(case_id) for case_id in shuffled.tolist()]
            self._random_case_cycle_index = 0
        case_id = int(self._random_case_cycle[self._random_case_cycle_index])
        self._random_case_cycle_index += 1
        return case_id

    def set_case_ids(
        self,
        case_ids: Sequence[int],
        *,
        sampling_mode: str | None = None,
    ) -> None:
        resolved_case_ids = _normalize_case_ids(case_ids)
        if sampling_mode is not None:
            resolved_sampling_mode = str(sampling_mode).strip().lower()
            if resolved_sampling_mode not in {"random", "sequential"}:
                raise ValueError("sampling_mode must be one of {'random', 'sequential'}.")
            self.sampling_mode = resolved_sampling_mode
        self.case_ids = resolved_case_ids
        self._next_case_index = 0
        self._random_case_cycle = []
        self._random_case_cycle_index = 0
        if int(self.base_env.case_id) not in self.case_ids:
            self._set_base_env(self._get_or_create_base_env(int(self.case_ids[0])))

    def set_active_case_id(self, case_id: int) -> None:
        self.set_case_ids((int(case_id),), sampling_mode="sequential")

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Dict[str, Any] | None = None,
    ) -> tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        if seed is not None:
            self.case_rng = np.random.default_rng(seed)
            self._next_case_index = (
                int(seed) % int(len(self.case_ids))
                if self.sampling_mode == "sequential" and len(self.case_ids) > 1
                else 0
            )
            self._random_case_cycle = []
            self._random_case_cycle_index = 0

        requested_case_id = None
        if options is not None and "case_id" in options:
            requested_case_id = int(options["case_id"])
            if requested_case_id not in self.case_ids:
                raise ValueError(f"Requested case_id {requested_case_id} is not part of this case pool.")

        active_case_id = requested_case_id if requested_case_id is not None else self._sample_case_id()
        self._set_base_env(self._get_or_create_base_env(active_case_id))
        observation, info = super().reset(seed=seed, options=options)
        info["case_pool_size"] = int(len(self.case_ids))
        info["sampling_mode"] = self.sampling_mode
        return observation, info
