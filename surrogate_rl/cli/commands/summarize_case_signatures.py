#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from surrogate_rl.cases.signature import bucket_case_ids_by_signature
from surrogate_rl.surrogate.structgnn import StructGNNSurrogate

COMMAND_NAME = "summarize-case-signatures"
COMMAND_HELP = "Group case ids by graph signature for compatible subset analysis."


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=COMMAND_HELP)
    parser.add_argument("--case-start", type=int, default=0)
    parser.add_argument("--case-count", type=int, default=200)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.case_count <= 0:
        raise ValueError("--case-count must be > 0.")
    if args.top_k <= 0:
        raise ValueError("--top-k must be > 0.")

    case_ids = list(range(int(args.case_start), int(args.case_start) + int(args.case_count)))
    surrogate = StructGNNSurrogate(device=args.device)
    buckets = bucket_case_ids_by_signature(surrogate=surrogate, case_ids=case_ids)

    summary = []
    for key, bucket_case_ids in buckets.items():
        node_count, edge_count, node_feature_dim, edge_feature_dim, layer_num = key
        summary.append(
            {
                "signature": {
                    "node_count": int(node_count),
                    "edge_count": int(edge_count),
                    "node_feature_dim": int(node_feature_dim),
                    "edge_feature_dim": int(edge_feature_dim),
                    "layer_num": int(layer_num),
                },
                "count": int(len(bucket_case_ids)),
                "case_ids": [int(case_id) for case_id in bucket_case_ids],
            }
        )
    summary.sort(key=lambda item: (-item["count"], item["signature"]["node_count"], item["signature"]["edge_count"]))

    result = {
        "case_start": int(args.case_start),
        "case_count": int(args.case_count),
        "bucket_count": int(len(summary)),
        "top_buckets": summary[: int(args.top_k)],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0
