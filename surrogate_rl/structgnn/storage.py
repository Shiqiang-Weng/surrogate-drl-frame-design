from __future__ import annotations

import copy
import io
import json
import re
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import torch
from torch_geometric.data import Data

from .assets import (
    COMPACT_CASE_POOL_PREFIX,
    DEFAULT_DATASET_PREFIX,
    DEFAULT_DATASET_ROOT,
    DIRECT_EDGE_DATASET_PREFIX,
    LEGACY_SOURCE_DATASET_PREFIXES,
)

CASE_POOL_METADATA_NAME = "case_pool_bundle.json"


class StructGNNAssetReader:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self._zip_file: zipfile.ZipFile | None = None

    def _zip(self) -> zipfile.ZipFile:
        if self._zip_file is None:
            self._zip_file = zipfile.ZipFile(self.root)
        return self._zip_file

    @staticmethod
    def _candidate_members(member: str) -> list[str]:
        normalized = str(member).replace("\\", "/")
        candidates = [normalized]
        if normalized.startswith("StructGNN/"):
            candidates.append(normalized[len("StructGNN/") :])
        return candidates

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

    def read_text(self, member: str) -> str:
        return self.read_bytes(member).decode("utf-8-sig", errors="ignore")

    def list_names(self, prefix: str = "") -> Iterable[str]:
        if self.root.is_dir():
            for candidate in self._candidate_members(prefix):
                base = self.root / candidate
                if base.exists():
                    return [
                        str(path.relative_to(self.root)).replace("\\", "/")
                        for path in base.rglob("*")
                        if path.is_file()
                    ]
            return []
        archive_names = self._zip().namelist()
        for candidate in self._candidate_members(prefix):
            matched = [name for name in archive_names if str(name).startswith(candidate)]
            if matched:
                return matched
        return []


def _read_torch_object(raw_bytes: bytes):
    buffer = io.BytesIO(raw_bytes)
    try:
        return torch.load(buffer, map_location="cpu", weights_only=False)
    except TypeError:
        buffer.seek(0)
        return torch.load(buffer, map_location="cpu")


def _cache_path(path: str | Path) -> str:
    return str(Path(path).resolve())


def _clone_graph(graph: Data) -> Data:
    return copy.deepcopy(graph)


ZIP_CASE_ARCHIVE_PATTERNS = (
    re.compile(r"pt_cases_(\d+)-(\d+)\.zip"),
    re.compile(r"case(\d+)_(\d+)\.zip"),
)
CASE_GRAPH_MEMBER_PATTERNS = (
    re.compile(r"structure_graph_NodeAsNode_pseudo_case_(\d+)\.pt"),
    re.compile(r"case_(\d+)\.pt"),
    re.compile(r"case(\d+)\.pt"),
    re.compile(r"(\d+)\.pt"),
)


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


def _infer_dataset_prefix(reader: StructGNNAssetReader) -> str:
    candidates = (
        f"StructGNN/Data/{COMPACT_CASE_POOL_PREFIX}/",
        f"cases/{COMPACT_CASE_POOL_PREFIX}/",
        DIRECT_EDGE_DATASET_PREFIX,
        *LEGACY_SOURCE_DATASET_PREFIXES,
    )
    for prefix in candidates:
        if list(reader.list_names(prefix)):
            return prefix
    return DEFAULT_DATASET_PREFIX


def _index_case_archives(members: Iterable[str]) -> list[tuple[int, int, str]]:
    archives = []
    for member in members:
        name = str(member).replace("\\", "/")
        if not name.endswith(".zip"):
            continue
        base_name = Path(name).name
        for pattern in ZIP_CASE_ARCHIVE_PATTERNS:
            match = pattern.fullmatch(base_name)
            if match is None:
                continue
            lower, upper = match.groups()
            archives.append((int(lower), int(upper), name))
            break
    archives.sort(key=lambda item: item[0])
    return archives


def _case_id_from_member_name(member: str) -> int | None:
    base_name = Path(str(member).replace("\\", "/")).name
    for pattern in CASE_GRAPH_MEMBER_PATTERNS:
        match = pattern.fullmatch(base_name)
        if match is not None:
            return int(match.group(1))
    return None


def _normalize_member_name(member: str) -> str:
    return str(member).replace("\\", "/").strip("/")


def _metadata_path_candidates(root: Path) -> tuple[Path, ...]:
    candidates = [root / CASE_POOL_METADATA_NAME]
    if root.parent != root:
        candidates.append(root.parent / CASE_POOL_METADATA_NAME)
    unique_candidates: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        resolved_key = str(candidate.resolve(strict=False))
        if resolved_key in seen:
            continue
        seen.add(resolved_key)
        unique_candidates.append(candidate)
    return tuple(unique_candidates)


def _remap_metadata_member_name(member_name: str, dataset_root: Path, metadata_root: Path) -> str | None:
    normalized_member_name = _normalize_member_name(member_name)
    if not normalized_member_name:
        return None
    resolved_dataset_root = dataset_root.resolve(strict=False)
    resolved_metadata_root = metadata_root.resolve(strict=False)
    if resolved_dataset_root == resolved_metadata_root:
        return normalized_member_name
    try:
        relative_root = resolved_dataset_root.relative_to(resolved_metadata_root).as_posix().strip("/")
    except ValueError:
        return normalized_member_name
    if not relative_root:
        return normalized_member_name
    if normalized_member_name == relative_root:
        return None
    prefix = f"{relative_root}/"
    if normalized_member_name.startswith(prefix):
        return normalized_member_name[len(prefix) :]
    return None


def _load_archive_case_ids_from_metadata(
    dataset_root: Path,
    dataset_prefix: str | None,
) -> dict[str, frozenset[int]]:
    normalized_prefix = _normalize_member_name(dataset_prefix or "")
    for metadata_path in _metadata_path_candidates(dataset_root):
        if not metadata_path.exists():
            continue
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            continue
        output_prefix = _normalize_member_name(payload.get("output_prefix", ""))
        if normalized_prefix and output_prefix != normalized_prefix:
            continue
        if not isinstance(payload.get("archives"), list):
            continue
        archive_case_ids: dict[str, frozenset[int]] = {}
        for archive_payload in payload["archives"]:
            if not isinstance(archive_payload, dict):
                continue
            member_name = archive_payload.get("member_name")
            case_ids = archive_payload.get("case_ids")
            if member_name is None or not isinstance(case_ids, list):
                continue
            remapped_member_name = _remap_metadata_member_name(
                str(member_name),
                dataset_root=dataset_root,
                metadata_root=metadata_path.parent,
            )
            if remapped_member_name is None:
                continue
            archive_case_ids[remapped_member_name] = frozenset(int(case_id) for case_id in case_ids)
        if archive_case_ids:
            return archive_case_ids
    return {}


def _archive_index_from_case_map(
    archive_case_ids: dict[str, frozenset[int]],
) -> list[tuple[int, int, str]]:
    archives: list[tuple[int, int, str]] = []
    for member_name, case_ids in archive_case_ids.items():
        if not case_ids:
            continue
        sorted_case_ids = sorted(int(case_id) for case_id in case_ids)
        archives.append((sorted_case_ids[0], sorted_case_ids[-1], member_name))
    archives.sort(key=lambda item: (item[0], item[1], item[2]))
    return archives


def _index_available_case_ids(members: Iterable[str]) -> tuple[int, ...]:
    case_ids: set[int] = set()
    for member in members:
        normalized = str(member).replace("\\", "/")
        if normalized.endswith(".zip"):
            base_name = Path(normalized).name
            for pattern in ZIP_CASE_ARCHIVE_PATTERNS:
                match = pattern.fullmatch(base_name)
                if match is None:
                    continue
                lower, upper = match.groups()
                case_ids.update(range(int(lower), int(upper) + 1))
                break
            continue
        if not normalized.endswith(".pt"):
            continue
        case_id = _case_id_from_member_name(normalized)
        if case_id is not None:
            case_ids.add(int(case_id))
    return tuple(sorted(case_ids))


class StructGNNCaseGraphRepository:
    _graph_cache: "OrderedDict[tuple[str, str, int], Data]" = OrderedDict()
    _graph_cache_max_size = 32

    def __init__(
        self,
        dataset_root: str | Path = DEFAULT_DATASET_ROOT,
        dataset_prefix: str | None = None,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.reader = StructGNNAssetReader(self.dataset_root)
        self._configured_dataset_prefix = str(dataset_prefix).strip() if dataset_prefix else ""
        self._dataset_prefix: str | None = None
        self._dataset_members: tuple[str, ...] | None = None
        self._case_archives: list[tuple[int, int, str]] | None = None
        self._archive_case_ids: dict[str, frozenset[int]] | None = None
        self._available_case_ids: tuple[int, ...] | None = None

    @property
    def dataset_prefix(self) -> str:
        if self._dataset_prefix is None:
            self._dataset_prefix = self._configured_dataset_prefix or _infer_dataset_prefix(self.reader)
        return self._dataset_prefix

    def _ensure_index(self) -> None:
        if self._dataset_members is not None:
            return
        dataset_members = tuple(self.reader.list_names(self.dataset_prefix))
        self._dataset_members = dataset_members
        direct_case_ids = {
            int(case_id)
            for case_id in (_case_id_from_member_name(member) for member in dataset_members)
            if case_id is not None
        }
        archive_case_ids = _load_archive_case_ids_from_metadata(
            dataset_root=self.dataset_root,
            dataset_prefix=self.dataset_prefix,
        )
        if archive_case_ids:
            self._archive_case_ids = archive_case_ids
            self._case_archives = _archive_index_from_case_map(archive_case_ids)
            available_case_ids = set(direct_case_ids)
            for case_ids in archive_case_ids.values():
                available_case_ids.update(int(case_id) for case_id in case_ids)
            self._available_case_ids = tuple(sorted(available_case_ids))
            return
        self._archive_case_ids = None
        self._case_archives = _index_case_archives(dataset_members)
        self._available_case_ids = _index_available_case_ids(dataset_members)

    @classmethod
    def _get_cached_graph(cls, cache_key: tuple[str, str, int]) -> Data | None:
        cached = cls._graph_cache.get(cache_key)
        if cached is None:
            return None
        cls._graph_cache.move_to_end(cache_key)
        return _clone_graph(cached)

    @classmethod
    def _store_cached_graph(cls, cache_key: tuple[str, str, int], graph: Data) -> None:
        cls._graph_cache[cache_key] = _clone_graph(graph)
        cls._graph_cache.move_to_end(cache_key)
        while len(cls._graph_cache) > cls._graph_cache_max_size:
            cls._graph_cache.popitem(last=False)

    def available_case_ids(self) -> tuple[int, ...]:
        self._ensure_index()
        if not self._available_case_ids:
            raise RuntimeError(
                f"No case ids were discovered under dataset prefix {self.dataset_prefix!r} in {self.dataset_root}.",
            )
        return tuple(int(case_id) for case_id in self._available_case_ids)

    def load_case_graph(self, case_id: int) -> Data:
        self._ensure_index()
        case_id = int(case_id)
        cache_key = (_cache_path(self.dataset_root), self.dataset_prefix, case_id)
        cached_graph = self._get_cached_graph(cache_key)
        if cached_graph is not None:
            return cached_graph

        for inner_name in _case_member_candidates(case_id):
            direct_member = f"{self.dataset_prefix.rstrip('/')}/{inner_name}"
            try:
                graph = _read_torch_object(self.reader.read_bytes(direct_member))
                self._store_cached_graph(cache_key, graph)
                return _clone_graph(graph)
            except FileNotFoundError:
                continue

        archive_member = None
        for lower, upper, member_name in self._case_archives or ():
            if lower <= case_id <= upper:
                if self._archive_case_ids is not None:
                    archive_case_ids = self._archive_case_ids.get(member_name)
                    if archive_case_ids is not None and case_id not in archive_case_ids:
                        continue
                archive_member = member_name
                break
        if archive_member is None and self._archive_case_ids is not None:
            for member_name, archive_case_ids in self._archive_case_ids.items():
                if case_id in archive_case_ids:
                    archive_member = member_name
                    break
        if archive_member is None:
            raise FileNotFoundError(f"Case {case_id} was not found in StructGNN archives under {self.dataset_root}.")

        inner_bytes = self.reader.read_bytes(archive_member)
        with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner_zip:
            archive_names = tuple(inner_zip.namelist())
            inner_name = None
            for candidate in _case_member_candidates(case_id):
                matched = [name for name in archive_names if Path(name).name == candidate]
                if matched:
                    inner_name = sorted(matched)[0]
                    break
            if inner_name is None:
                fallback_matches = [
                    name
                    for name in archive_names
                    if str(name).lower().endswith(".pt") and str(case_id) in Path(name).stem
                ]
                if fallback_matches:
                    inner_name = sorted(fallback_matches)[0]
            if inner_name is None:
                raise FileNotFoundError(f"Unable to locate case {case_id} inside archive {archive_member}.")
            graph = _read_torch_object(inner_zip.read(inner_name))
        self._store_cached_graph(cache_key, graph)
        return _clone_graph(graph)


__all__ = [
    "StructGNNAssetReader",
    "StructGNNCaseGraphRepository",
    "_cache_path",
    "_case_member_candidates",
    "_clone_graph",
    "_index_available_case_ids",
    "_index_case_archives",
    "_infer_dataset_prefix",
    "_read_torch_object",
]
