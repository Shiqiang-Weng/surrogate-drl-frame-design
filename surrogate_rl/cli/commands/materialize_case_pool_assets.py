#!/usr/bin/env python3

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import zipfile
from pathlib import Path
from typing import Sequence

from surrogate_rl.cases.manifest import resolve_case_pool_manifest
from surrogate_rl.structgnn.assets import (
    COMPACT_CASE_POOL_PREFIX,
    DEFAULT_DATASET_PREFIX,
    DEFAULT_DATASET_ROOT,
    PACKAGED_CASE_POOL_MANIFEST,
    PACKAGED_STRUCTGNN_ROOT,
)

COMMAND_NAME = "materialize-case-pool-assets"
COMMAND_HELP = (
    "Extract the representative case graphs referenced by a case-pool manifest "
    "into a repo-local compact RL cache."
)
DEFAULT_MANIFEST = PACKAGED_CASE_POOL_MANIFEST
DEFAULT_OUTPUT_ROOT = PACKAGED_STRUCTGNN_ROOT / "cases"
DEFAULT_OUTPUT_PREFIX = None
DEFAULT_METADATA_NAME = "case_pool_bundle.json"
DEFAULT_ARCHIVE_CASE_COUNT = 500

CASE_GRAPH_MEMBER_PATTERNS = (
    re.compile(r"structure_graph_NodeAsNode_pseudo_case_(\d+)\.pt"),
    re.compile(r"case_(\d+)\.pt"),
    re.compile(r"case(\d+)\.pt"),
    re.compile(r"(\d+)\.pt"),
)
ZIP_CASE_ARCHIVE_PATTERNS = (
    re.compile(r"pt_cases_(\d+)-(\d+)\.zip"),
    re.compile(r"case(\d+)_(\d+)\.zip"),
)


class StructGNNAssetReader:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self._zip_file: zipfile.ZipFile | None = None

    def _zip(self) -> zipfile.ZipFile:
        if self._zip_file is None:
            self._zip_file = zipfile.ZipFile(self.root)
        return self._zip_file

    @staticmethod
    def _candidate_members(member: str) -> tuple[str, ...]:
        normalized = str(member).replace("\\", "/").strip("/")
        candidates = [normalized]
        if normalized.startswith("StructGNN/"):
            candidates.append(normalized[len("StructGNN/") :])
        return tuple(dict.fromkeys(candidate for candidate in candidates if candidate))

    def read_bytes(self, member: str) -> bytes:
        member_path = Path(str(member))
        if member_path.is_absolute() and member_path.exists():
            return member_path.read_bytes()
        if self.root.is_dir():
            for candidate in self._candidate_members(member):
                path = self.root / candidate
                if path.exists():
                    return path.read_bytes()
            raise FileNotFoundError(f"Member not found under directory root {self.root}: {member}")
        archive = self._zip()
        for candidate in self._candidate_members(member):
            try:
                return archive.read(candidate)
            except KeyError:
                continue
        raise FileNotFoundError(f"Member not found inside archive root {self.root}: {member}")

    def list_names(self, prefix: str = "") -> tuple[str, ...]:
        if self.root.is_dir():
            for candidate in self._candidate_members(prefix or "."):
                base = self.root if candidate == "." else self.root / candidate
                if base.exists():
                    return tuple(
                        str(path.relative_to(self.root)).replace("\\", "/")
                        for path in base.rglob("*")
                        if path.is_file()
                    )
            return ()
        archive_names = tuple(self._zip().namelist())
        if not prefix:
            return archive_names
        for candidate in self._candidate_members(prefix):
            matched = tuple(name for name in archive_names if str(name).startswith(candidate))
            if matched:
                return matched
        return ()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=COMMAND_HELP)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Case-pool manifest that defines the representative case ids to materialize.",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=None,
        help="Optional source dataset root. Defaults to dataset_root from the manifest, then the current StructGNN defaults.",
    )
    parser.add_argument(
        "--source-prefix",
        type=str,
        default=None,
        help="Optional source dataset prefix. Defaults to dataset_prefix from the manifest, then the current StructGNN defaults.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Destination root for the compact RL case cache.",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default=DEFAULT_OUTPUT_PREFIX,
        help="Destination prefix relative to --output-root. Defaults to the final directory name of the source prefix.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the existing compact case cache under the destination prefix.",
    )
    parser.add_argument(
        "--archive-case-count",
        type=int,
        default=DEFAULT_ARCHIVE_CASE_COUNT,
        help="Number of representative cases to pack into each compact zip archive.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=250,
        help="Print progress every N extracted cases. Set 0 to disable progress output.",
    )
    return parser.parse_args(argv)


def _normalize_prefix(prefix: str | None) -> str:
    if prefix is None:
        return ""
    return str(prefix).replace("\\", "/").strip().strip("/")


def _case_id_from_basename(name: str) -> int | None:
    for pattern in CASE_GRAPH_MEMBER_PATTERNS:
        match = pattern.fullmatch(str(name))
        if match is not None:
            return int(match.group(1))
    return None


def _case_member_candidates(case_id: int) -> list[str]:
    return [
        f"structure_graph_NodeAsNode_pseudo_case_{case_id}.pt",
        f"case{case_id}.pt",
        f"case_{case_id}.pt",
        f"{case_id}.pt",
        f"case{int(case_id):04d}.pt",
        f"case{int(case_id):05d}.pt",
        f"case{int(case_id):06d}.pt",
    ]


def _index_case_archives(members: Sequence[str]) -> list[tuple[int, int, str]]:
    archives: list[tuple[int, int, str]] = []
    for member in members:
        normalized = str(member).replace("\\", "/")
        if not normalized.lower().endswith(".zip"):
            continue
        base_name = Path(normalized).name
        for pattern in ZIP_CASE_ARCHIVE_PATTERNS:
            match = pattern.fullmatch(base_name)
            if match is None:
                continue
            lower, upper = match.groups()
            archives.append((int(lower), int(upper), normalized))
            break
    archives.sort(key=lambda item: item[0])
    return archives


def _resolve_source_root(args: argparse.Namespace, resolved_manifest) -> Path:
    if args.source_root is not None:
        return args.source_root.resolve(strict=False)
    if resolved_manifest.dataset_root is not None:
        return resolved_manifest.dataset_root.resolve(strict=False)
    return Path(DEFAULT_DATASET_ROOT).resolve(strict=False)


def _resolve_source_prefix(args: argparse.Namespace, resolved_manifest) -> str:
    if args.source_prefix is not None:
        return _normalize_prefix(args.source_prefix)
    if resolved_manifest.dataset_prefix:
        return _normalize_prefix(str(resolved_manifest.dataset_prefix))
    return _normalize_prefix(str(DEFAULT_DATASET_PREFIX))


def _resolve_output_prefix(args: argparse.Namespace, source_prefix: str) -> str:
    if args.output_prefix is not None:
        return _normalize_prefix(args.output_prefix)
    normalized_source_prefix = _normalize_prefix(source_prefix)
    if normalized_source_prefix and normalized_source_prefix not in {
        "Y_edge_targets_zip_batches",
        "y11_targets",
    }:
        basename = Path(normalized_source_prefix).name
        if basename:
            return basename
    return COMPACT_CASE_POOL_PREFIX


def _resolve_effective_source(
    *,
    source_root: Path,
    source_prefix: str,
    output_root: Path,
    output_prefix: str,
) -> tuple[Path, str]:
    normalized_source_prefix = _normalize_prefix(source_prefix)
    normalized_output_prefix = _normalize_prefix(output_prefix)
    if (
        source_root.resolve(strict=False) == output_root.resolve(strict=False)
        and normalized_source_prefix == normalized_output_prefix
    ):
        fallback_root = PACKAGED_STRUCTGNN_ROOT / "checkpoints"
        fallback_prefix = "Y_edge_targets_zip_batches"
        if fallback_root.exists():
            return fallback_root.resolve(strict=False), fallback_prefix
    return source_root, normalized_source_prefix


def _build_direct_member_index(members: Sequence[str]) -> dict[str, str]:
    return {
        Path(str(member).replace("\\", "/")).name: str(member).replace("\\", "/")
        for member in members
        if str(member).replace("\\", "/").lower().endswith(".pt")
    }


def _member_name_for_output(output_prefix: str, name: str) -> str:
    normalized_prefix = _normalize_prefix(output_prefix)
    normalized_name = str(name).replace("\\", "/").strip("/")
    if not normalized_prefix:
        return normalized_name
    return f"{normalized_prefix}/{normalized_name}"


def _resolve_archive_member_name(
    archive_names: Sequence[str],
    case_id: int,
) -> str:
    by_basename = {
        Path(str(name).replace("\\", "/")).name: str(name).replace("\\", "/")
        for name in archive_names
        if str(name).replace("\\", "/").lower().endswith(".pt")
    }
    for candidate in _case_member_candidates(case_id):
        matched = by_basename.get(candidate)
        if matched is not None:
            return matched
    fallback_matches = [
        str(name).replace("\\", "/")
        for name in archive_names
        if str(name).replace("\\", "/").lower().endswith(".pt")
        and str(case_id) in Path(str(name)).stem
    ]
    if fallback_matches:
        return sorted(fallback_matches)[0]
    raise FileNotFoundError(f"Unable to locate case {case_id} inside the selected archive.")


class CompactArchiveWriter:
    def __init__(
        self,
        *,
        output_root: Path,
        output_prefix: str,
        case_ids: Sequence[int],
        archive_case_count: int,
        overwrite: bool,
    ) -> None:
        self.output_root = output_root
        self.output_prefix = _normalize_prefix(output_prefix)
        self.output_dir = output_root / self.output_prefix if self.output_prefix else output_root
        self.archive_case_count = int(archive_case_count)
        if self.archive_case_count <= 0:
            raise ValueError("--archive-case-count must be > 0.")
        self.overwrite = bool(overwrite)
        self._archive_plans = self._build_archive_plans(case_ids)
        self._archive_paths = {record["archive_path"] for record in self._archive_plans}
        self._archive_handles: dict[Path, zipfile.ZipFile] = {}
        self._prepare_output_dir()

    def _prepare_output_dir(self) -> None:
        if self.output_dir.exists():
            if not self.overwrite:
                existing = list(self.output_dir.iterdir())
                if existing:
                    raise FileExistsError(
                        f"Compact case cache already exists under {self.output_dir}. Pass --overwrite to rebuild it.",
                    )
            else:
                for child in self.output_dir.iterdir():
                    if child.is_dir():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _build_archive_plans(self, case_ids: Sequence[int]) -> list[dict[str, object]]:
        plans: list[dict[str, object]] = []
        normalized_case_ids = [int(case_id) for case_id in case_ids]
        for offset in range(0, len(normalized_case_ids), self.archive_case_count):
            chunk = normalized_case_ids[offset : offset + self.archive_case_count]
            if not chunk:
                continue
            archive_name = f"case{min(chunk)}_{max(chunk)}.zip"
            archive_path = self.output_dir / archive_name
            plans.append(
                {
                    "archive_name": archive_name,
                    "archive_path": archive_path,
                    "member_name": _member_name_for_output(self.output_prefix, archive_name),
                    "case_ids": tuple(chunk),
                    "case_id_set": frozenset(int(case_id) for case_id in chunk),
                }
            )
        return plans

    def _archive_path_for_case(self, case_id: int) -> Path:
        resolved_case_id = int(case_id)
        for record in self._archive_plans:
            if resolved_case_id in record["case_id_set"]:
                return record["archive_path"]
        raise KeyError(f"Archive plan does not contain case {resolved_case_id}.")

    def _handle_for_case(self, case_id: int) -> zipfile.ZipFile:
        archive_path = self._archive_path_for_case(case_id)
        handle = self._archive_handles.get(archive_path)
        if handle is None:
            handle = zipfile.ZipFile(
                archive_path,
                mode="w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=6,
            )
            self._archive_handles[archive_path] = handle
        return handle

    def write_case(self, case_id: int, payload: bytes) -> None:
        case_id = int(case_id)
        handle = self._handle_for_case(case_id)
        handle.writestr(
            f"structure_graph_NodeAsNode_pseudo_case_{case_id}.pt",
            payload,
        )

    def close(self) -> None:
        for handle in self._archive_handles.values():
            handle.close()
        self._archive_handles.clear()

    def archive_metadata(self) -> list[dict[str, object]]:
        return [
            {
                "member_name": str(record["member_name"]),
                "archive_name": str(record["archive_name"]),
                "case_count": int(len(record["case_ids"])),
                "case_ids": [int(case_id) for case_id in record["case_ids"]],
            }
            for record in self._archive_plans
        ]


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    manifest_path = args.manifest.resolve()
    resolved_manifest = resolve_case_pool_manifest(manifest_path)
    case_ids = tuple(int(case_id) for case_id in resolved_manifest.all_case_ids)
    if not case_ids:
        raise ValueError(f"Manifest does not contain any all_case_ids: {manifest_path}")

    source_root = _resolve_source_root(args, resolved_manifest)
    source_prefix = _resolve_source_prefix(args, resolved_manifest)
    output_root = args.output_root.resolve()
    output_prefix = _resolve_output_prefix(args, source_prefix)
    source_root, source_prefix = _resolve_effective_source(
        source_root=source_root,
        source_prefix=source_prefix,
        output_root=output_root,
        output_prefix=output_prefix,
    )
    output_dir = output_root / output_prefix

    reader = StructGNNAssetReader(source_root)
    source_members = tuple(reader.list_names(source_prefix))
    if not source_members:
        raise FileNotFoundError(
            f"No dataset members were found under source prefix {source_prefix!r} in {source_root}.",
        )

    direct_member_index = _build_direct_member_index(source_members)
    archive_index = _index_case_archives(source_members)
    archive_case_ids: dict[str, list[int]] = {}
    direct_case_ids: list[int] = []
    missing_case_ids: list[int] = []

    for case_id in case_ids:
        resolved_direct = None
        for candidate in _case_member_candidates(case_id):
            resolved_direct = direct_member_index.get(candidate)
            if resolved_direct is not None:
                break
        if resolved_direct is not None:
            direct_case_ids.append(int(case_id))
            continue

        archive_member = None
        for lower, upper, member_name in archive_index:
            if int(lower) <= int(case_id) <= int(upper):
                archive_member = str(member_name).replace("\\", "/")
                break
        if archive_member is None:
            missing_case_ids.append(int(case_id))
            continue
        archive_case_ids.setdefault(archive_member, []).append(int(case_id))

    if missing_case_ids:
        raise FileNotFoundError(
            f"Unable to resolve {len(missing_case_ids)} case ids from the source dataset: {missing_case_ids[:20]}",
        )

    writer = CompactArchiveWriter(
        output_root=output_root,
        output_prefix=output_prefix,
        case_ids=case_ids,
        archive_case_count=int(args.archive_case_count),
        overwrite=bool(args.overwrite),
    )
    extracted_count = 0
    for case_id in direct_case_ids:
        member_name = None
        for candidate in _case_member_candidates(case_id):
            member_name = direct_member_index.get(candidate)
            if member_name is not None:
                break
        if member_name is None:
            raise FileNotFoundError(f"Direct member lookup unexpectedly failed for case {case_id}.")
        writer.write_case(
            case_id=case_id,
            payload=reader.read_bytes(member_name),
        )
        extracted_count += 1
        if int(args.progress_every) > 0 and extracted_count % int(args.progress_every) == 0:
            print(
                json.dumps(
                    {
                        "processed_case_count": int(extracted_count),
                        "total_case_count": int(len(case_ids)),
                        "extracted_case_count": int(extracted_count),
                        "skipped_case_count": 0,
                    },
                    ensure_ascii=False,
                ),
            )

    for archive_member, member_case_ids in archive_case_ids.items():
        archive_bytes = reader.read_bytes(archive_member)
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            archive_names = tuple(archive.namelist())
            for case_id in member_case_ids:
                inner_name = _resolve_archive_member_name(archive_names, int(case_id))
                writer.write_case(
                    case_id=case_id,
                    payload=archive.read(inner_name),
                )
                extracted_count += 1
                if int(args.progress_every) > 0 and extracted_count % int(args.progress_every) == 0:
                    print(
                        json.dumps(
                            {
                                "processed_case_count": int(extracted_count),
                                "total_case_count": int(len(case_ids)),
                                "extracted_case_count": int(extracted_count),
                                "skipped_case_count": 0,
                            },
                            ensure_ascii=False,
                        ),
                    )
    writer.close()

    metadata_path = output_root / DEFAULT_METADATA_NAME
    metadata = {
        "manifest_path": str(manifest_path),
        "output_root": str(output_root),
        "output_prefix": f"{output_prefix}/" if output_prefix else "",
        "storage_format": "zip_archives",
        "archive_case_count": int(args.archive_case_count),
        "archives": writer.archive_metadata(),
        "case_count": int(len(case_ids)),
        "extracted_case_count": int(extracted_count),
        "skipped_case_count": 0,
        "first_case_ids": [int(case_id) for case_id in case_ids[:20]],
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    console_payload = dict(metadata)
    console_payload["archive_count"] = int(len(metadata["archives"]))
    console_payload.pop("archives", None)
    print(json.dumps(console_payload, indent=2, ensure_ascii=False))
    return 0
