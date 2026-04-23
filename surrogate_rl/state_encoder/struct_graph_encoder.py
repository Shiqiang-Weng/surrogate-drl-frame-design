from __future__ import annotations

from functools import partial
from typing import Any, Sequence

import numpy as np
from gymnasium import spaces
from sb3_contrib.common.maskable.distributions import MaskableDistribution
from sb3_contrib.common.maskable.policies import MaskableMultiInputActorCriticPolicy
import torch
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.type_aliases import PyTorchObs, Schedule

from ..action.design_space import ACTION_DIM, ACTION_SPECS
from ..structgnn import GraphNetworkLayer, MLP


RAW_GLOBAL_NODE_FEATURE_NAMES = (
    "n_x",
    "n_y",
    "N_f",
    "l_x",
    "l_y",
    "h",
    "L_x",
    "L_y",
    "H_tot",
)
# `graph.x` follows the StructGNN field order recorded in
# surrogate_rl/assets/structgnn/norm/train_edge_full_refitnorm_norm.json.
DEFAULT_GLOBAL_NODE_FEATURE_INDICES = (0, 1, 5, 2, 3, 4, 6, 7, 8)
CURRENT_ACTION_ONE_HOT_OFFSET = 2


def _build_group_conditioned_head_mapping() -> tuple[tuple[str, ...], tuple[int, ...]]:
    head_names = tuple(str(spec.name) for spec in ACTION_SPECS)
    action_index_to_head_id = tuple(int(spec.index) for spec in ACTION_SPECS)
    return head_names, action_index_to_head_id


GROUP_CONDITIONED_HEAD_NAMES, ACTION_INDEX_TO_GROUP_CONDITIONED_HEAD = _build_group_conditioned_head_mapping()


def compute_struct_graph_features_dim(
    group_embedding_dim: int,
    decision_embedding_dim: int,
    num_edge_groups: int,
    global_feature_dim: int = len(DEFAULT_GLOBAL_NODE_FEATURE_INDICES),
) -> int:
    if int(num_edge_groups) <= 0:
        raise ValueError("num_edge_groups must be > 0.")
    return int(
        int(global_feature_dim)
        + int(group_embedding_dim)
        + int(decision_embedding_dim)
    )


def _build_mlp_stack(
    input_dim: int,
    hidden_dims: Sequence[int],
    activation_fn: type[nn.Module],
) -> tuple[nn.Module, int]:
    layers: list[nn.Module] = []
    last_dim = int(input_dim)
    for hidden_dim in hidden_dims:
        resolved_hidden_dim = int(hidden_dim)
        layers.append(nn.Linear(last_dim, resolved_hidden_dim))
        layers.append(activation_fn())
        last_dim = resolved_hidden_dim
    if not layers:
        return nn.Identity(), last_dim
    return nn.Sequential(*layers), last_dim


class SharedBackboneActorCriticExtractor(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        policy_hidden_dims: Sequence[int],
        value_hidden_dims: Sequence[int],
        activation_fn: type[nn.Module],
    ) -> None:
        super().__init__()
        self.policy_net, self.latent_dim_pi = _build_mlp_stack(
            input_dim=feature_dim,
            hidden_dims=policy_hidden_dims,
            activation_fn=activation_fn,
        )
        self.value_net, self.latent_dim_vf = _build_mlp_stack(
            input_dim=feature_dim,
            hidden_dims=value_hidden_dims,
            activation_fn=activation_fn,
        )

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return self.policy_net(features)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(features)


class GroupConditionedDiscreteActionNet(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        action_index_to_head_id: Sequence[int],
    ) -> None:
        super().__init__()
        self.action_dim = int(action_dim)
        self.head_names = tuple(GROUP_CONDITIONED_HEAD_NAMES)
        self.register_buffer(
            "action_index_to_head_id",
            torch.as_tensor(tuple(int(value) for value in action_index_to_head_id), dtype=torch.long),
            persistent=False,
        )
        self.heads = nn.ModuleList(
            nn.Linear(int(latent_dim), self.action_dim)
            for _ in range(len(self.head_names))
        )

    def forward(
        self,
        latent_pi: torch.Tensor,
        current_action_indices: torch.Tensor,
    ) -> torch.Tensor:
        if latent_pi.ndim == 1:
            latent_pi = latent_pi.unsqueeze(0)
        resolved_action_indices = current_action_indices.to(device=latent_pi.device).long()
        if bool((resolved_action_indices < 0).any()) or bool((resolved_action_indices >= self.action_index_to_head_id.shape[0]).any()):
            raise ValueError("current_action_indices contains invalid action indices for group-conditioned routing.")
        head_ids = self.action_index_to_head_id[resolved_action_indices]
        logits = latent_pi.new_empty((int(latent_pi.shape[0]), self.action_dim))
        for head_id, head in enumerate(self.heads):
            sample_mask = head_ids == int(head_id)
            if bool(sample_mask.any()):
                logits[sample_mask] = head(latent_pi[sample_mask])
        return logits


class StructGraphStateEncoder(nn.Module):
    def __init__(
        self,
        node_feature_dim: int,
        edge_feature_dim: int,
        decision_feature_dim: int,
        num_edge_groups: int,
        hidden_dim: int = 512,
        message_passing_steps: int = 11,
        group_embedding_dim: int = 24,
        group_identity_dim: int = 8,
        decision_embedding_dim: int = 16,
        global_feature_indices: Sequence[int] = DEFAULT_GLOBAL_NODE_FEATURE_INDICES,
        dropout_p: float = 0.0,
        gnn_act: bool = True,
        gnn_dropout: bool = True,
        message_passing_edge_feature_dim: int = 12,
    ) -> None:
        super().__init__()

        self.message_passing_steps = int(message_passing_steps)
        self.num_edge_groups = int(num_edge_groups)
        if self.num_edge_groups <= 0:
            raise ValueError("num_edge_groups must be > 0.")
        self.group_embedding_dim = int(group_embedding_dim)
        self.group_identity_dim = int(group_identity_dim)
        if self.group_identity_dim < 0:
            raise ValueError("group_identity_dim must be >= 0.")
        if self.group_identity_dim >= self.group_embedding_dim:
            raise ValueError("group_identity_dim must be smaller than group_embedding_dim.")
        if self.group_identity_dim > self.num_edge_groups:
            raise ValueError("group_identity_dim cannot exceed num_edge_groups when using group identity features.")
        self.group_content_dim = int(self.group_embedding_dim - self.group_identity_dim)
        self.decision_embedding_dim = int(decision_embedding_dim)
        self.global_feature_indices = tuple(int(index) for index in global_feature_indices)
        self.global_feature_dim = int(len(self.global_feature_indices))
        self.dropout_p = float(dropout_p)
        self.gnn_act = bool(gnn_act)
        self.gnn_dropout = bool(gnn_dropout)
        self.message_passing_edge_feature_dim = int(message_passing_edge_feature_dim)
        if self.message_passing_edge_feature_dim <= 0 or self.message_passing_edge_feature_dim > int(edge_feature_dim):
            raise ValueError(
                "message_passing_edge_feature_dim must be in [1, edge_feature_dim].",
            )

        self.encoder = MLP(node_feature_dim, [], hidden_dim, act=False, dropout=False)
        self.conv_layer = GraphNetworkLayer(
            hidden_dim,
            hidden_dim,
            edge_attr_dim=self.message_passing_edge_feature_dim,
            aggr="mean",
        )
        self.edge_encoder = MLP(hidden_dim * 2 + edge_feature_dim, [hidden_dim], hidden_dim, act=True, dropout=False)
        self.group_projector = MLP(hidden_dim, [], self.group_content_dim, act=False, dropout=False)
        self.group_identity_embedding = (
            nn.Embedding(self.num_edge_groups, self.group_identity_dim)
            if 0 < self.group_identity_dim < self.num_edge_groups
            else None
        )
        self.decision_encoder = (
            MLP(decision_feature_dim, [64], self.decision_embedding_dim, act=True, dropout=False)
            if self.decision_embedding_dim > 0
            else None
        )

    @property
    def output_dim(self) -> int:
        return compute_struct_graph_features_dim(
            num_edge_groups=self.num_edge_groups,
            group_embedding_dim=self.group_embedding_dim,
            decision_embedding_dim=self.decision_embedding_dim,
            global_feature_dim=self.global_feature_dim,
        )

    @staticmethod
    def _current_group_mean_pool(
        edge_embeddings: torch.Tensor,
        group_ids: torch.Tensor,
        current_group_indices: torch.Tensor,
        batch_size: int,
        num_groups: int,
    ) -> torch.Tensor:
        valid_mask = group_ids >= 0
        embedding_dim = int(edge_embeddings.shape[-1])
        pooled = edge_embeddings.new_zeros((int(batch_size), embedding_dim))
        counts = edge_embeddings.new_zeros((int(batch_size), 1))
        if not bool(valid_mask.any()):
            return pooled

        valid_group_ids = group_ids[valid_mask].long()
        valid_batch_ids = torch.div(valid_group_ids, int(num_groups), rounding_mode="floor")
        current_global_group_ids = current_group_indices.long() + torch.arange(
            int(batch_size),
            device=edge_embeddings.device,
            dtype=torch.long,
        ) * int(num_groups)
        selected_mask = valid_group_ids == current_global_group_ids[valid_batch_ids]
        if not bool(selected_mask.any()):
            return pooled

        selected_batch_ids = valid_batch_ids[selected_mask]
        pooled.index_add_(0, selected_batch_ids, edge_embeddings[valid_mask][selected_mask])
        counts.index_add_(0, selected_batch_ids, counts.new_ones((selected_batch_ids.shape[0], 1)))
        return pooled / counts.clamp_min(1.0)

    @staticmethod
    def _batch_mean_pool(
        features: torch.Tensor,
        batch_ids: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        pooled = features.new_zeros((int(batch_size), int(features.shape[-1])))
        counts = features.new_zeros((int(batch_size), 1))
        pooled.index_add_(0, batch_ids.long(), features)
        counts.index_add_(0, batch_ids.long(), counts.new_ones((batch_ids.shape[0], 1)))
        return pooled / counts.clamp_min(1.0)

    def _global_feature_block(
        self,
        node_features: torch.Tensor,
        batch_size: int,
        node_batch_ids: torch.Tensor,
    ) -> torch.Tensor:
        if self.global_feature_dim <= 0:
            return node_features.new_zeros((int(batch_size), 0))
        selected = node_features[:, self.global_feature_indices]
        return self._batch_mean_pool(selected, batch_ids=node_batch_ids, batch_size=batch_size)

    def _group_identity_block(
        self,
        current_group_indices: torch.Tensor,
    ) -> torch.Tensor:
        device = current_group_indices.device
        if self.group_identity_dim <= 0:
            return torch.zeros((int(current_group_indices.shape[0]), 0), device=device)
        group_indices = current_group_indices.long()
        if self.group_identity_embedding is not None:
            identity = self.group_identity_embedding(group_indices)
        else:
            identity = F.one_hot(group_indices, num_classes=int(self.num_edge_groups)).to(dtype=torch.float32)
        return identity

    def _current_group_indices(self, decision_features: torch.Tensor) -> torch.Tensor:
        start = 2
        end = start + int(self.num_edge_groups)
        if int(decision_features.shape[-1]) < end:
            raise ValueError("decision_features does not contain the current-action one-hot block.")
        return torch.argmax(decision_features[:, start:end], dim=-1)

    def _build_edge_state(
        self,
        node_embeddings: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:
        edge_i = edge_index[0].long()
        edge_j = edge_index[1].long()
        edge_state = torch.cat((node_embeddings[edge_i], node_embeddings[edge_j], edge_features), dim=-1)
        return self.edge_encoder(edge_state)

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
        decision_features: torch.Tensor,
        batch_size: int,
        edge_group_ids: torch.Tensor,
        node_batch_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if edge_group_ids is None:
            raise ValueError("edge_group_ids must be provided for shared case-pool encoding.")
        current_group_indices = self._current_group_indices(decision_features)
        if node_batch_ids is None:
            if int(node_features.shape[0]) % int(batch_size) != 0:
                raise ValueError("node_features cannot be evenly split into batches without explicit node_batch_ids.")
            nodes_per_sample = int(node_features.shape[0]) // int(batch_size)
            node_batch_ids = torch.arange(batch_size, device=node_features.device).repeat_interleave(nodes_per_sample)
        else:
            node_batch_ids = node_batch_ids.to(node_features.device).long()

        global_feature_block = self._global_feature_block(
            node_features=node_features,
            batch_size=batch_size,
            node_batch_ids=node_batch_ids,
        )
        x = self.encoder(node_features)
        message_passing_edge_features = edge_features[:, : self.message_passing_edge_feature_dim]
        for _ in range(self.message_passing_steps):
            x = self.conv_layer(x, edge_index, message_passing_edge_features)
            if self.gnn_act:
                x = F.relu(x)
            if self.gnn_dropout:
                x = F.dropout(x, p=self.dropout_p, training=self.training)

        edge_embeddings = self.group_projector(
            self._build_edge_state(
                node_embeddings=x,
                edge_index=edge_index,
                edge_features=edge_features,
            )
        )
        pooled_group_content = self._current_group_mean_pool(
            edge_embeddings=edge_embeddings,
            group_ids=edge_group_ids.to(node_features.device),
            current_group_indices=current_group_indices.to(node_features.device),
            batch_size=batch_size,
            num_groups=self.num_edge_groups,
        )
        group_identity_block = self._group_identity_block(current_group_indices.to(node_features.device))
        pooled_group = torch.cat([pooled_group_content, group_identity_block], dim=-1)
        outputs = [global_feature_block, pooled_group]
        if self.decision_encoder is None:
            return torch.cat(outputs, dim=-1)
        outputs.append(self.decision_encoder(decision_features))
        return torch.cat(outputs, dim=-1)


class StructGraphFeaturesExtractor(BaseFeaturesExtractor):
    def __init__(
        self,
        observation_space,
        num_edge_groups: int,
        dynamic_graph: bool = True,
        hidden_dim: int = 512,
        message_passing_steps: int = 11,
        group_embedding_dim: int = 24,
        group_identity_dim: int = 8,
        decision_embedding_dim: int = 16,
        global_feature_indices: Sequence[int] = DEFAULT_GLOBAL_NODE_FEATURE_INDICES,
        dropout_p: float = 0.0,
        gnn_act: bool = True,
        gnn_dropout: bool = True,
        message_passing_edge_feature_dim: int = 12,
    ) -> None:
        if dynamic_graph is False:
            raise ValueError("Static graph extractors have been removed; shared case-pool training requires dynamic_graph=True.")
        node_feature_dim = int(observation_space.spaces["node_features"].shape[-1])
        edge_feature_dim = int(observation_space.spaces["edge_features"].shape[-1])
        decision_feature_dim = int(observation_space.spaces["decision_features"].shape[-1])
        resolved_num_groups = int(num_edge_groups)
        if resolved_num_groups <= 0:
            raise ValueError("num_edge_groups must be provided for shared case-pool extractors.")

        features_dim = compute_struct_graph_features_dim(
            num_edge_groups=resolved_num_groups,
            group_embedding_dim=group_embedding_dim,
            decision_embedding_dim=decision_embedding_dim,
            global_feature_dim=len(tuple(int(index) for index in global_feature_indices)),
        )
        super().__init__(observation_space, features_dim=features_dim)

        self.state_encoder = StructGraphStateEncoder(
            node_feature_dim=node_feature_dim,
            edge_feature_dim=edge_feature_dim,
            decision_feature_dim=decision_feature_dim,
            num_edge_groups=resolved_num_groups,
            hidden_dim=hidden_dim,
            message_passing_steps=message_passing_steps,
            group_embedding_dim=group_embedding_dim,
            group_identity_dim=group_identity_dim,
            decision_embedding_dim=decision_embedding_dim,
            global_feature_indices=global_feature_indices,
            dropout_p=dropout_p,
            gnn_act=gnn_act,
            gnn_dropout=gnn_dropout,
            message_passing_edge_feature_dim=message_passing_edge_feature_dim,
        )

    @staticmethod
    def _ensure_batch_dim(tensor: torch.Tensor, expected_rank_without_batch: int) -> torch.Tensor:
        if tensor.dim() == expected_rank_without_batch:
            return tensor.unsqueeze(0)
        return tensor

    def _prepare_dynamic_graph_batch(
        self,
        observations,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        node_features = self._ensure_batch_dim(observations["node_features"], expected_rank_without_batch=2)
        edge_features = self._ensure_batch_dim(observations["edge_features"], expected_rank_without_batch=2)
        decision_features = self._ensure_batch_dim(observations["decision_features"], expected_rank_without_batch=1)
        edge_index = self._ensure_batch_dim(observations["edge_index"], expected_rank_without_batch=2).long()
        edge_group_ids = self._ensure_batch_dim(observations["edge_group_ids"], expected_rank_without_batch=1).long()
        node_mask = self._ensure_batch_dim(observations["node_mask"], expected_rank_without_batch=1)
        edge_mask = self._ensure_batch_dim(observations["edge_mask"], expected_rank_without_batch=1)

        batch_size = int(node_features.shape[0])
        flat_node_features: list[torch.Tensor] = []
        flat_edge_features: list[torch.Tensor] = []
        flat_edge_index: list[torch.Tensor] = []
        flat_edge_group_ids: list[torch.Tensor] = []
        flat_node_batch_ids: list[torch.Tensor] = []
        node_offset = 0

        for batch_index in range(batch_size):
            node_count = int(node_mask[batch_index].sum().item())
            edge_count = int(edge_mask[batch_index].sum().item())
            if node_count <= 0:
                raise ValueError("Dynamic graph observations must contain at least one valid node per sample.")

            flat_node_features.append(node_features[batch_index, :node_count])
            flat_node_batch_ids.append(
                edge_group_ids.new_full((node_count,), fill_value=int(batch_index)),
            )

            if edge_count > 0:
                current_edge_index = edge_index[batch_index, :, :edge_count]
                if bool((current_edge_index < 0).any()):
                    raise ValueError("Dynamic graph observations contain invalid padded edge indices inside the valid edge span.")
                current_edge_group_ids = edge_group_ids[batch_index, :edge_count]
                current_edge_group_ids = torch.where(
                    current_edge_group_ids >= 0,
                    current_edge_group_ids + batch_index * int(self.state_encoder.num_edge_groups),
                    current_edge_group_ids,
                )
                flat_edge_index.append(current_edge_index + int(node_offset))
                flat_edge_features.append(edge_features[batch_index, :edge_count])
                flat_edge_group_ids.append(current_edge_group_ids)

            node_offset += node_count

        combined_node_features = torch.cat(flat_node_features, dim=0)
        combined_node_batch_ids = torch.cat(flat_node_batch_ids, dim=0)
        if flat_edge_features:
            combined_edge_features = torch.cat(flat_edge_features, dim=0)
            combined_edge_index = torch.cat(flat_edge_index, dim=1)
            combined_edge_group_ids = torch.cat(flat_edge_group_ids, dim=0)
        else:
            combined_edge_features = edge_features.new_zeros((0, edge_features.shape[-1]))
            combined_edge_index = edge_index.new_zeros((2, 0))
            combined_edge_group_ids = edge_group_ids.new_full((0,), fill_value=-1)
        return (
            combined_node_features,
            combined_edge_index.long(),
            combined_edge_features,
            combined_edge_group_ids.long(),
            combined_node_batch_ids.long(),
            decision_features,
            batch_size,
        )

    def forward(self, observations) -> torch.Tensor:
        (
            node_features,
            edge_index,
            edge_features,
            edge_group_ids,
            node_batch_ids,
            decision_features,
            batch_size,
        ) = self._prepare_dynamic_graph_batch(observations)
        return self.state_encoder(
            node_features=node_features,
            edge_index=edge_index,
            edge_features=edge_features,
            decision_features=decision_features,
            batch_size=batch_size,
            edge_group_ids=edge_group_ids,
            node_batch_ids=node_batch_ids,
        )


class GroupConditionedMaskableMultiInputActorCriticPolicy(MaskableMultiInputActorCriticPolicy):
    def __init__(
        self,
        observation_space: spaces.Dict,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        net_arch: list[int] | dict[str, list[int]] | None = None,
        activation_fn: type[nn.Module] = nn.Tanh,
        ortho_init: bool = True,
        features_extractor_class: type[BaseFeaturesExtractor] = StructGraphFeaturesExtractor,
        features_extractor_kwargs: dict[str, Any] | None = None,
        share_features_extractor: bool = True,
        normalize_images: bool = True,
        optimizer_class: type[torch.optim.Optimizer] = torch.optim.Adam,
        optimizer_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(action_space, spaces.Discrete):
            raise TypeError("GroupConditionedMaskableMultiInputActorCriticPolicy requires a discrete action space.")
        if share_features_extractor is False:
            raise ValueError("GroupConditionedMaskableMultiInputActorCriticPolicy requires share_features_extractor=True.")
        self.group_conditioned_head_names = tuple(GROUP_CONDITIONED_HEAD_NAMES)
        self._action_index_to_head_id = tuple(ACTION_INDEX_TO_GROUP_CONDITIONED_HEAD)
        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            lr_schedule=lr_schedule,
            net_arch=net_arch,
            activation_fn=activation_fn,
            ortho_init=ortho_init,
            features_extractor_class=features_extractor_class,
            features_extractor_kwargs=features_extractor_kwargs,
            share_features_extractor=share_features_extractor,
            normalize_images=normalize_images,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
        )

    def _split_net_arch(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        if isinstance(self.net_arch, dict):
            policy_dims = tuple(int(value) for value in self.net_arch.get("pi", []))
            value_dims = tuple(int(value) for value in self.net_arch.get("vf", []))
            return policy_dims, value_dims
        shared_dims = tuple(int(value) for value in self.net_arch)
        return shared_dims, shared_dims

    def _build_mlp_extractor(self) -> None:
        policy_dims, value_dims = self._split_net_arch()
        self.mlp_extractor = SharedBackboneActorCriticExtractor(
            feature_dim=self.features_dim,
            policy_hidden_dims=policy_dims,
            value_hidden_dims=value_dims,
            activation_fn=self.activation_fn,
        )

    def _build(self, lr_schedule: Schedule) -> None:
        self._build_mlp_extractor()
        self.action_net = GroupConditionedDiscreteActionNet(
            latent_dim=self.mlp_extractor.latent_dim_pi,
            action_dim=int(self.action_space.n),
            action_index_to_head_id=self._action_index_to_head_id,
        )
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        if self.ortho_init:
            module_gains = {
                self.features_extractor: np.sqrt(2),
                self.mlp_extractor: np.sqrt(2),
                self.action_net: 0.01,
                self.value_net: 1,
            }
            if not self.share_features_extractor:
                del module_gains[self.features_extractor]
                module_gains[self.pi_features_extractor] = np.sqrt(2)
                module_gains[self.vf_features_extractor] = np.sqrt(2)
            for module, gain in module_gains.items():
                module.apply(partial(self.init_weights, gain=gain))
        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),  # type: ignore[call-arg]
            **self.optimizer_kwargs,
        )

    @staticmethod
    def _current_action_indices(observation: PyTorchObs) -> torch.Tensor:
        if not isinstance(observation, dict) or "decision_features" not in observation:
            raise KeyError("Group-conditioned routing requires a Dict observation with decision_features.")
        decision_features = observation["decision_features"]
        if decision_features.ndim == 1:
            decision_features = decision_features.unsqueeze(0)
        start = int(CURRENT_ACTION_ONE_HOT_OFFSET)
        end = start + int(ACTION_DIM)
        if int(decision_features.shape[-1]) < end:
            raise ValueError("decision_features does not contain the current-action one-hot block.")
        return torch.argmax(decision_features[:, start:end], dim=-1)

    def _action_distribution_from_observation(
        self,
        latent_pi: torch.Tensor,
        observation: PyTorchObs,
    ) -> MaskableDistribution:
        current_action_indices = self._current_action_indices(observation)
        action_logits = self.action_net(latent_pi, current_action_indices)
        return self.action_dist.proba_distribution(action_logits=action_logits)

    def forward(
        self,
        obs: PyTorchObs,
        deterministic: bool = False,
        action_masks: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.extract_features(obs)
        latent_pi, latent_vf = self.mlp_extractor(features)
        values = self.value_net(latent_vf)
        distribution = self._action_distribution_from_observation(latent_pi, obs)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))  # type: ignore[misc]
        return actions, values, log_prob

    def evaluate_actions(
        self,
        obs: PyTorchObs,
        actions: torch.Tensor,
        action_masks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        features = self.extract_features(obs)
        latent_pi, latent_vf = self.mlp_extractor(features)
        distribution = self._action_distribution_from_observation(latent_pi, obs)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf)
        return values, log_prob, distribution.entropy()

    def get_distribution(
        self,
        obs: PyTorchObs,
        action_masks: np.ndarray | None = None,
    ) -> MaskableDistribution:
        features = self.extract_features(obs)
        latent_pi, _ = self.mlp_extractor(features)
        distribution = self._action_distribution_from_observation(latent_pi, obs)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        return distribution

    def predict_values(self, obs: PyTorchObs) -> torch.Tensor:
        features = self.extract_features(obs)
        _, latent_vf = self.mlp_extractor(features)
        return self.value_net(latent_vf)


def build_masked_ppo_policy_kwargs(
    num_edge_groups: int,
    encoder_hidden_dim: int = 512,
    encoder_steps: int = 11,
    group_embedding_dim: int = 24,
    group_identity_dim: int = 8,
    decision_embedding_dim: int = 16,
    global_feature_indices: Sequence[int] = DEFAULT_GLOBAL_NODE_FEATURE_INDICES,
    dropout_p: float = 0.0,
    gnn_act: bool = True,
    gnn_dropout: bool = True,
    message_passing_edge_feature_dim: int = 12,
    policy_head_dims: Sequence[int] = (1024, 768, 512, 384, 256, 128),
    value_head_dims: Sequence[int] = (1024, 768, 512, 384, 256, 128),
) -> dict:
    extractor_kwargs = {
        "num_edge_groups": int(num_edge_groups),
        "hidden_dim": int(encoder_hidden_dim),
        "message_passing_steps": int(encoder_steps),
        "group_embedding_dim": int(group_embedding_dim),
        "group_identity_dim": int(group_identity_dim),
        "decision_embedding_dim": int(decision_embedding_dim),
        "global_feature_indices": [int(index) for index in global_feature_indices],
        "dropout_p": float(dropout_p),
        "gnn_act": bool(gnn_act),
        "gnn_dropout": bool(gnn_dropout),
        "dynamic_graph": True,
        "message_passing_edge_feature_dim": int(message_passing_edge_feature_dim),
    }

    return {
        "features_extractor_class": StructGraphFeaturesExtractor,
        "features_extractor_kwargs": extractor_kwargs,
        "net_arch": {
            "pi": [int(value) for value in policy_head_dims],
            "vf": [int(value) for value in value_head_dims],
        },
    }
