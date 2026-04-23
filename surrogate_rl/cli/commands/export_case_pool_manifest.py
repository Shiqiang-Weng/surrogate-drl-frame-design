#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[3]

from surrogate_rl.cases import StructGNNCaseGraphRepository, build_case_pool_manifest, write_case_pool_manifest

COMMAND_NAME = "export-case-pool-manifest"
COMMAND_HELP = "Export a deduplicated StructGNN case-pool manifest after applying maximum section sizes."
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "case_pools" / "structgnn_max_sizing_deduped_manifest.json"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=COMMAND_HELP)
    parser.add_argument(
        "--case-ids",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit case ids to export. Defaults to all available StructGNN cases.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output JSON manifest path.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Reserved for CLI compatibility. This export path only reads dataset graphs and does not load the surrogate model.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=500,
        help="Print progress every N processed cases. Set 0 to disable progress logging.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    repository = StructGNNCaseGraphRepository()

    def _progress(processed: int, total: int, unique_count: int) -> None:
        print(
            json.dumps(
                {
                    "processed_case_count": int(processed),
                    "total_case_count": int(total),
                    "unique_case_count": int(unique_count),
                },
                ensure_ascii=False,
            )
        )

    manifest = build_case_pool_manifest(
        surrogate=repository,
        case_ids=args.case_ids,
        progress_every=max(int(args.progress_every), 0),
        progress_callback=_progress if int(args.progress_every) > 0 else None,
    )
    output_path = write_case_pool_manifest(args.output, manifest)

    summary = {
        "output_path": str(output_path),
        "source_case_count": int(manifest["source_case_count"]),
        "unique_case_count": int(manifest["unique_case_count"]),
        "duplicate_case_count": int(manifest["duplicate_case_count"]),
        "max_duplicate_group_size": int(manifest["max_duplicate_group_size"]),
        "largest_duplicate_group_sizes": [int(value) for value in manifest["largest_duplicate_group_sizes"]],
        "first_case_ids": [int(case_id) for case_id in manifest["all_case_ids"][:20]],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0
