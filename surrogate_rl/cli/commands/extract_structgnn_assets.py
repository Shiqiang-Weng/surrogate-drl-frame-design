from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Sequence

from ...structgnn_norms import parse_norm_dict


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE = PROJECT_ROOT / "reference" / "surrogated model" / "StructGNN.zip"
DEFAULT_OUTPUT = PROJECT_ROOT / "surrogate_rl" / "assets" / "structgnn"
COMMAND_NAME = "extract-structgnn-assets"
COMMAND_HELP = "Optional legacy utility: import assets from StructGNN.zip into the repo-local StructGNN cache."

CONFIG_MEMBER = "StructGNN/configs/train_y11_full.json"
CHECKPOINT_MEMBER = (
    "StructGNN/Results/train_y11_full_refitnorm_epoch129_bundle/"
    "train_y11_full_refitnorm_best_epoch129_20260412_202700.pt"
)
LOG_MEMBER = (
    "StructGNN/Results/train_y11_full_refitnorm_epoch129_bundle/"
    "train_y11_full_refitnorm_20260411_221050.log"
)
LEGACY_DATASET_PREFIX = "StructGNN/Data/y11_targets/"
EDGE_DATASET_PREFIX = "StructGNN/Data/Y_edge_targets_zip_batches/"
DEFAULT_NORM_FILENAME = "train_edge_full_refitnorm_norm.json"
LEGACY_NORM_FILENAME = "train_y11_full_refitnorm_norm.json"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=COMMAND_HELP)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--include-dataset-archives",
        action="store_true",
        help="Also import the inner pt_cases_*.zip dataset archives into surrogate_rl/assets/structgnn/Data/.",
    )
    return parser.parse_args(argv)


def write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    source = args.source.resolve()
    output = args.output.resolve()

    with zipfile.ZipFile(source) as archive:
        write_bytes(output / "configs" / "train_edge_full.json", archive.read(CONFIG_MEMBER))
        write_bytes(
            output / "checkpoints" / "best.pt",
            archive.read(CHECKPOINT_MEMBER),
        )
        norm_dict = parse_norm_dict(archive.read(LOG_MEMBER).decode("utf-8-sig", errors="ignore"))
        write_json(output / "norm" / DEFAULT_NORM_FILENAME, norm_dict)
        write_json(output / "norm" / LEGACY_NORM_FILENAME, norm_dict)

        if args.include_dataset_archives:
            for member in archive.namelist():
                if not member.endswith(".zip"):
                    continue
                if not (member.startswith(LEGACY_DATASET_PREFIX) or member.startswith(EDGE_DATASET_PREFIX)):
                    continue
                relative_name = member.split("StructGNN/", 1)[1]
                write_bytes(output / relative_name, archive.read(member))

    print(f"Imported legacy StructGNN assets into {output}")
    if args.include_dataset_archives:
        print("Dataset archives were imported into the repo-local Data cache.")
    else:
        print("Only model/config/norm assets were imported; case graphs remain wherever your dataset cache lives.")
    return 0
