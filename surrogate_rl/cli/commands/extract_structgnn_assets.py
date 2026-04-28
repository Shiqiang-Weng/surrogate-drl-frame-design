from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Sequence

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

EDGE_Y_GROUPS = {
    "y_group_drift": {"indices": [0, 1, 2, 3]},
    "y_group_period_ratio": {"indices": [4]},
    "y_group_end_force": {"indices": [5, 6]},
}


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


def _read_torch_object(raw_bytes: bytes):
    import torch

    buffer = io.BytesIO(raw_bytes)
    try:
        return torch.load(buffer, map_location="cpu", weights_only=False)
    except TypeError:
        buffer.seek(0)
        return torch.load(buffer, map_location="cpu")


def _update_max_abs(max_abs_by_group: dict[str, float], y: Any) -> None:
    if y is None or y.numel() == 0:
        return
    for group_name, spec in EDGE_Y_GROUPS.items():
        indices = list(spec["indices"])
        max_abs_by_group[group_name] = max(
            max_abs_by_group[group_name],
            float(y[:, indices].abs().max().item()),
        )


def _edge_y_groups_from_source_archive(archive: zipfile.ZipFile) -> dict[str, dict[str, object]]:
    max_abs_by_group = {group_name: 0.0 for group_name in EDGE_Y_GROUPS}
    found_graph = False
    for member in archive.namelist():
        if not member.endswith(".zip") or not member.startswith(EDGE_DATASET_PREFIX):
            continue
        with zipfile.ZipFile(io.BytesIO(archive.read(member))) as inner_archive:
            for inner_member in inner_archive.namelist():
                if not inner_member.endswith(".pt"):
                    continue
                graph = _read_torch_object(inner_archive.read(inner_member))
                _update_max_abs(max_abs_by_group, graph.y)
                found_graph = True
    if not found_graph:
        raise FileNotFoundError(f"No edge target .pt graphs found under {EDGE_DATASET_PREFIX!r}.")
    y_groups: dict[str, dict[str, object]] = {}
    for group_name, spec in EDGE_Y_GROUPS.items():
        scale = max(max_abs_by_group[group_name], 1.0)
        y_groups[group_name] = {
            "indices": list(spec["indices"]),
            "max_abs": float(scale),
            "fixed_scale": False,
        }
    return y_groups


def _edge_norm_dict_from_archive(
    archive: zipfile.ZipFile,
    base_norm_dict: dict[str, object],
) -> dict[str, object]:
    from ...structgnn.modeling import EDGE_TARGET_FIELD_NAMES

    norm_dict = json.loads(json.dumps(base_norm_dict))
    field_names = dict(norm_dict.get("field_names", {}))
    field_names["y"] = list(EDGE_TARGET_FIELD_NAMES)
    norm_dict["field_names"] = field_names
    norm_dict["y_groups"] = _edge_y_groups_from_source_archive(archive)
    return norm_dict


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    source = args.source.resolve()
    output = args.output.resolve()
    if not source.is_file():
        print(
            f"Legacy StructGNN source archive not found: {source}\n"
            "Normal training/evaluation uses the repo-local assets under "
            f"{DEFAULT_OUTPUT}. Only run this command when rebuilding those "
            "assets from a legacy archive; pass --source if the archive lives elsewhere.",
            file=sys.stderr,
        )
        return 2

    with zipfile.ZipFile(source) as archive:
        write_bytes(output / "configs" / "train_edge_full.json", archive.read(CONFIG_MEMBER))
        write_bytes(
            output / "checkpoints" / "best.pt",
            archive.read(CHECKPOINT_MEMBER),
        )
        base_norm_dict = parse_norm_dict(archive.read(LOG_MEMBER).decode("utf-8-sig", errors="ignore"))
        norm_dict = _edge_norm_dict_from_archive(archive, base_norm_dict)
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
