#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from typing import Any, Sequence

import numpy as np

COMMAND_NAME = "case-pool-smoke-test"
COMMAND_HELP = "Smoke-test the shared case-pool environment and dynamic graph extractor."


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=COMMAND_HELP)
    parser.add_argument("--case-ids", type=int, nargs="+", default=(0, 1, 2))
    parser.add_argument("--seed", type=int, default=20260414)
    parser.add_argument("--surrogate-device", type=str, default="cpu")
    parser.add_argument("--encoder-hidden-dim", type=int, default=512)
    parser.add_argument("--encoder-steps", type=int, default=0)
    parser.add_argument("--group-embedding-dim", type=int, default=20)
    parser.add_argument("--group-identity-dim", type=int, default=12)
    parser.add_argument("--decision-embedding-dim", type=int, default=7)
    parser.add_argument("--dropout-p", type=float, default=0.0)
    return parser.parse_args(argv)


def _stack_observations(observations: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    import torch

    return {
        key: torch.as_tensor(np.stack([observation[key] for observation in observations], axis=0))
        for key in observations[0]
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    import torch

    from surrogate_rl.environment.masked_discrete_env import (
        NUM_MEMBER_EDGE_GROUPS,
        MaskedDiscreteSizingCasePoolEnv,
        build_graph_padding_spec,
    )
    from surrogate_rl.state_encoder.struct_graph_encoder import (
        StructGraphFeaturesExtractor,
        compute_struct_graph_features_dim,
    )
    from surrogate_rl.surrogate.structgnn import StructGNNSurrogate

    case_ids = tuple(int(case_id) for case_id in args.case_ids)
    if len(case_ids) == 0:
        raise ValueError("--case-ids must contain at least one case.")

    surrogate = StructGNNSurrogate(device=args.surrogate_device)
    padding_spec = build_graph_padding_spec(case_ids=case_ids, surrogate=surrogate)
    env = MaskedDiscreteSizingCasePoolEnv(
        case_ids=case_ids,
        surrogate=surrogate,
        padding_spec=padding_spec,
        sampling_mode="sequential",
    )

    observations: list[dict[str, np.ndarray]] = []
    case_summaries: list[dict[str, int]] = []
    for offset, case_id in enumerate(case_ids):
        observation, info = env.reset(seed=int(args.seed) + offset, options={"case_id": int(case_id)})
        observations.append(observation)

        node_count = int(info["node_count"])
        edge_count = int(info["edge_count"])
        if observation["node_features"].shape[0] != int(padding_spec.max_nodes):
            raise AssertionError("node_features padding does not match GraphPaddingSpec.max_nodes.")
        if observation["edge_features"].shape[0] != int(padding_spec.max_edges):
            raise AssertionError("edge_features padding does not match GraphPaddingSpec.max_edges.")
        if int(round(float(observation["node_mask"].sum()))) != node_count:
            raise AssertionError("node_mask sum does not match the active node count.")
        if int(round(float(observation["edge_mask"].sum()))) != edge_count:
            raise AssertionError("edge_mask sum does not match the active edge count.")
        if observation["edge_index"].shape != (2, int(padding_spec.max_edges)):
            raise AssertionError("edge_index padding shape is inconsistent with GraphPaddingSpec.max_edges.")

        valid_actions = np.flatnonzero(env.action_masks())
        if valid_actions.size == 0:
            raise AssertionError("Initial action mask must expose at least one feasible action.")

        case_summaries.append(
            {
                "case_id": int(case_id),
                "node_count": int(node_count),
                "edge_count": int(edge_count),
                "layer_num": int(info["layer_num"]),
                "valid_action_count_step0": int(valid_actions.size),
            },
        )

    encoder_steps = int(args.encoder_steps) if int(args.encoder_steps) > 0 else int(padding_spec.max_layer_num)
    extractor = StructGraphFeaturesExtractor(
        observation_space=env.observation_space,
        num_edge_groups=NUM_MEMBER_EDGE_GROUPS,
        hidden_dim=args.encoder_hidden_dim,
        message_passing_steps=encoder_steps,
        group_embedding_dim=args.group_embedding_dim,
        group_identity_dim=args.group_identity_dim,
        decision_embedding_dim=args.decision_embedding_dim,
        dropout_p=args.dropout_p,
    )
    batched_observation = _stack_observations(observations)
    with torch.no_grad():
        features = extractor(batched_observation)

    expected_features_dim = int(
        compute_struct_graph_features_dim(
            num_edge_groups=NUM_MEMBER_EDGE_GROUPS,
            group_embedding_dim=args.group_embedding_dim,
            decision_embedding_dim=args.decision_embedding_dim,
        )
    )
    if tuple(features.shape) != (len(case_ids), expected_features_dim):
        raise AssertionError(
            f"Dynamic extractor output shape mismatch: got {tuple(features.shape)}, expected {(len(case_ids), expected_features_dim)}.",
        )

    result = {
        "case_ids": [int(case_id) for case_id in case_ids],
        "padding_spec": {
            "max_nodes": int(padding_spec.max_nodes),
            "max_edges": int(padding_spec.max_edges),
            "node_feature_dim": int(padding_spec.node_feature_dim),
            "edge_feature_dim": int(padding_spec.edge_feature_dim),
            "decision_feature_dim": int(padding_spec.decision_feature_dim),
            "max_layer_num": int(padding_spec.max_layer_num),
        },
        "extractor_output_shape": list(features.shape),
        "case_summaries": case_summaries,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0
