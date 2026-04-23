from __future__ import annotations

import os
from pathlib import Path


MODULE_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = MODULE_DIR.parent
PROJECT_ROOT = PACKAGE_ROOT.parent
PACKAGED_STRUCTGNN_ROOT = PACKAGE_ROOT / "assets" / "structgnn"
PACKAGED_CASE_POOL_MANIFEST = PACKAGED_STRUCTGNN_ROOT / "checkpoints" / "structgnn_max_sizing_deduped_manifest.json"
COMPACT_CASE_POOL_PREFIX = "case_pool_compact"
PACKAGED_EDGE_DATASET_PREFIX = f"cases/{COMPACT_CASE_POOL_PREFIX}/"
DIRECT_EDGE_DATASET_PREFIX = f"{COMPACT_CASE_POOL_PREFIX}/"
LEGACY_SOURCE_DATASET_PREFIXES = (
    "cases/Y_edge_targets_zip_batches/",
    "cases/y11_targets/",
    "checkpoints/Y_edge_targets_zip_batches/",
    "checkpoints/y11_targets/",
    "Data/Y_edge_targets_zip_batches/",
    "Data/y11_targets/",
    "Y_edge_targets_zip_batches/",
    "y11_targets/",
)
DEFAULT_CONFIG_FILENAME = "train_edge_full.json"
LEGACY_CONFIG_FILENAME = "train_y11_full.json"
DEFAULT_NORM_FILENAME = "train_edge_full_refitnorm_norm.json"
LEGACY_NORM_FILENAME = "train_y11_full_refitnorm_norm.json"
PACKAGED_NORM_JSON = PACKAGED_STRUCTGNN_ROOT / "norm" / DEFAULT_NORM_FILENAME
LEGACY_PACKAGED_NORM_JSON = PACKAGED_STRUCTGNN_ROOT / "norm" / LEGACY_NORM_FILENAME


def _configured_path(env_name: str) -> Path | None:
    configured = os.getenv(env_name)
    if configured is None:
        return None
    configured = configured.strip()
    if not configured:
        return None
    return Path(configured)


def _workspace_structgnn_roots() -> list[Path]:
    candidates = [
        PROJECT_ROOT / "StructGNN",
        PROJECT_ROOT.parent / "StructGNN",
    ]
    unique_candidates: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        resolved_key = str(candidate.resolve(strict=False))
        if resolved_key in seen:
            continue
        seen.add(resolved_key)
        unique_candidates.append(candidate)
    return unique_candidates


def _path_exists(root: Path, relative_path: str) -> bool:
    normalized = str(relative_path).replace("\\", "/").strip("/")
    return (root / normalized).exists()


def _dataset_prefix_candidates() -> tuple[str, ...]:
    return (
        f"cases/{COMPACT_CASE_POOL_PREFIX}/",
        DIRECT_EDGE_DATASET_PREFIX,
        *LEGACY_SOURCE_DATASET_PREFIXES,
    )


def _detect_dataset_prefix(root: Path) -> str | None:
    if not root.is_dir():
        return None
    for prefix in _dataset_prefix_candidates():
        if _path_exists(root, prefix):
            return prefix
    return None


def _packaged_case_roots() -> list[Path]:
    return [
        PACKAGED_STRUCTGNN_ROOT / "cases",
        PACKAGED_STRUCTGNN_ROOT / "checkpoints",
        PACKAGED_STRUCTGNN_ROOT,
    ]


def _candidate_case_data_roots() -> list[Path]:
    candidates = [
        *_packaged_case_roots(),
        *_workspace_structgnn_roots(),
    ]
    unique_candidates: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        resolved_key = str(candidate.resolve(strict=False))
        if resolved_key in seen:
            continue
        seen.add(resolved_key)
        unique_candidates.append(candidate)
    return unique_candidates


def _preferred_packaged_case_root() -> Path:
    for candidate in _packaged_case_roots():
        if candidate.exists():
            return candidate
    return PACKAGED_STRUCTGNN_ROOT / "checkpoints"


def _latest_results_checkpoint(root: Path | None) -> str | None:
    if root is None or not root.is_dir():
        return None
    results_root = root / "Results"
    if not results_root.is_dir():
        return None
    candidates = sorted(
        (path for path in results_root.rglob("best.pt") if path.is_file()),
        key=lambda path: (path.stat().st_mtime, str(path)),
        reverse=True,
    )
    if not candidates:
        return None
    return str(candidates[0])


def _member_aliases(member: str) -> tuple[str, ...]:
    normalized = str(member).replace("\\", "/").strip("/")
    aliases: list[str] = []
    if normalized == f"configs/{DEFAULT_CONFIG_FILENAME}":
        aliases.append(f"configs/{LEGACY_CONFIG_FILENAME}")
    if normalized == f"norm/{DEFAULT_NORM_FILENAME}":
        aliases.append(f"norm/{LEGACY_NORM_FILENAME}")
    return tuple(aliases)


def _candidate_model_members(root: Path, member: str) -> tuple[str, ...]:
    normalized = str(member).replace("\\", "/").strip("/")
    candidates = [normalized]
    candidates.extend(_member_aliases(normalized))
    if root == PACKAGED_STRUCTGNN_ROOT:
        candidates.append(f"checkpoints/{normalized}")
    return tuple(dict.fromkeys(candidates))


def _first_existing_model_member(root: Path, member: str) -> str | None:
    if not root.is_dir():
        return None
    for candidate in _candidate_model_members(root, member):
        if _path_exists(root, candidate):
            return candidate
    return None


def resolve_model_root() -> Path:
    configured = _configured_path("STRUCTGNN_ASSET_ROOT")
    if configured is not None:
        return configured
    if PACKAGED_STRUCTGNN_ROOT.exists():
        return PACKAGED_STRUCTGNN_ROOT
    for candidate in _workspace_structgnn_roots():
        if not candidate.is_dir():
            continue
        if (candidate / "checkpoints" / "best.pt").exists():
            return candidate
        if (candidate / "configs" / DEFAULT_CONFIG_FILENAME).exists():
            return candidate
        if (candidate / "configs" / LEGACY_CONFIG_FILENAME).exists():
            return candidate
        results_checkpoint = _latest_results_checkpoint(candidate)
        if results_checkpoint is not None:
            return candidate
    return PACKAGED_STRUCTGNN_ROOT


def resolve_dataset_root() -> Path:
    configured = _configured_path("STRUCTGNN_DATA_ROOT")
    if configured is not None:
        return configured
    for candidate in _candidate_case_data_roots():
        if _detect_dataset_prefix(candidate) is not None:
            return candidate
    return _preferred_packaged_case_root()


def resolve_dataset_prefix(root: Path | None = None) -> str:
    configured = os.getenv("STRUCTGNN_DATASET_PREFIX")
    if configured is not None:
        value = configured.strip()
        if value:
            return value
    resolved_root = DEFAULT_DATASET_ROOT if root is None else Path(root)
    detected = _detect_dataset_prefix(resolved_root)
    if detected is not None:
        return detected
    if resolved_root == PACKAGED_STRUCTGNN_ROOT:
        for packaged_root in _packaged_case_roots():
            detected = _detect_dataset_prefix(packaged_root)
            if detected is not None:
                if packaged_root == PACKAGED_STRUCTGNN_ROOT:
                    return detected
                relative_root = packaged_root.relative_to(PACKAGED_STRUCTGNN_ROOT).as_posix().strip("/")
                return f"{relative_root}/{detected}"
    if resolved_root.name == "cases":
        return DIRECT_EDGE_DATASET_PREFIX
    if resolved_root.name == "checkpoints":
        return "Y_edge_targets_zip_batches/"
    return PACKAGED_EDGE_DATASET_PREFIX


def _default_member(env_name: str, packaged_member: str, *, root: Path | None = None) -> str:
    configured = os.getenv(env_name)
    if configured is not None:
        return configured
    resolved_root = DEFAULT_STRUCTGNN_ROOT if root is None else Path(root)
    existing_member = _first_existing_model_member(resolved_root, packaged_member)
    if existing_member is not None:
        return existing_member
    if _path_exists(PACKAGED_STRUCTGNN_ROOT, packaged_member):
        return packaged_member
    fallback_member = _first_existing_model_member(PACKAGED_STRUCTGNN_ROOT, packaged_member)
    if fallback_member is not None:
        return fallback_member
    return packaged_member


def default_checkpoint_member(root: Path | None = None) -> str:
    resolved_root = DEFAULT_STRUCTGNN_ROOT if root is None else Path(root)
    return (
        os.getenv("STRUCTGNN_CHECKPOINT_MEMBER")
        or _first_existing_model_member(resolved_root, "checkpoints/best.pt")
        or _latest_results_checkpoint(resolved_root)
        or _first_existing_model_member(PACKAGED_STRUCTGNN_ROOT, "checkpoints/best.pt")
        or _latest_results_checkpoint(PACKAGED_STRUCTGNN_ROOT)
        or "checkpoints/best.pt"
    )


DEFAULT_STRUCTGNN_ROOT = resolve_model_root()
DEFAULT_DATASET_ROOT = resolve_dataset_root()
DEFAULT_DATASET_PREFIX = resolve_dataset_prefix(DEFAULT_DATASET_ROOT)
DEFAULT_CHECKPOINT_MEMBER = default_checkpoint_member(DEFAULT_STRUCTGNN_ROOT)
DEFAULT_CONFIG_MEMBER = _default_member(
    "STRUCTGNN_CONFIG_MEMBER",
    f"configs/{DEFAULT_CONFIG_FILENAME}",
    root=DEFAULT_STRUCTGNN_ROOT,
)
DEFAULT_NORM_MEMBER = _default_member(
    "STRUCTGNN_NORM_MEMBER",
    f"norm/{DEFAULT_NORM_FILENAME}",
    root=DEFAULT_STRUCTGNN_ROOT,
)
DEFAULT_LOG_MEMBER = os.getenv(
    "STRUCTGNN_LOG_MEMBER",
    "Results/train_y11_full_refitnorm_epoch129_bundle/"
    "train_y11_full_refitnorm_20260411_221050.log",
)
DEFAULT_DEVICE = os.getenv("STRUCTGNN_DEVICE", "auto")


__all__ = [
    "COMPACT_CASE_POOL_PREFIX",
    "DEFAULT_CHECKPOINT_MEMBER",
    "DEFAULT_CONFIG_MEMBER",
    "DEFAULT_DATASET_PREFIX",
    "DEFAULT_DATASET_ROOT",
    "DEFAULT_DEVICE",
    "DEFAULT_LOG_MEMBER",
    "DEFAULT_NORM_MEMBER",
    "DEFAULT_STRUCTGNN_ROOT",
    "PACKAGED_CASE_POOL_MANIFEST",
    "PACKAGED_EDGE_DATASET_PREFIX",
    "LEGACY_NORM_FILENAME",
    "LEGACY_PACKAGED_NORM_JSON",
    "PACKAGED_NORM_JSON",
    "PACKAGED_STRUCTGNN_ROOT",
    "PROJECT_ROOT",
    "default_checkpoint_member",
    "resolve_dataset_root",
    "resolve_dataset_prefix",
    "resolve_model_root",
]
