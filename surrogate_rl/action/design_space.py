from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np


COLUMN_MIN_MM = 400
COLUMN_MAX_MM = 800
COLUMN_STEP_MM = 50

BEAM_WIDTH_MIN_MM = 150
BEAM_WIDTH_MAX_MM = 400
BEAM_HEIGHT_MIN_MM = 400
BEAM_HEIGHT_MAX_MM = 800
BEAM_STEP_MM = 50


def column_candidates_mm() -> Tuple[int, ...]:
    return tuple(range(COLUMN_MIN_MM, COLUMN_MAX_MM + COLUMN_STEP_MM, COLUMN_STEP_MM))


def beam_pair_candidates_mm() -> Tuple[Tuple[int, int], ...]:
    pairs: List[Tuple[int, int]] = []
    for width in range(BEAM_WIDTH_MIN_MM, BEAM_WIDTH_MAX_MM + BEAM_STEP_MM, BEAM_STEP_MM):
        for depth in range(BEAM_HEIGHT_MIN_MM, BEAM_HEIGHT_MAX_MM + BEAM_STEP_MM, BEAM_STEP_MM):
            pairs.append((width, depth))
    return tuple(pairs)


COLUMN_CANDIDATES_MM = column_candidates_mm()
BEAM_PAIR_CANDIDATES_MM = beam_pair_candidates_mm()


COLUMN_ACTION_SEQUENCE = (
    "C_G3_Interior_b",
    "C_G3_Edge_b",
    "C_G3_Corner_b",
    "C_G2_Interior_b",
    "C_G2_Edge_b",
    "C_G2_Corner_b",
    "C_G1_Interior_b",
    "C_G1_Edge_b",
    "C_G1_Corner_b",
)

BEAM_ACTION_SEQUENCE = (
    "B_G3_Interior",
    "B_G3_Edge",
    "B_G2_Interior",
    "B_G2_Edge",
    "B_G1_Interior",
    "B_G1_Edge",
)

# Reverse the original interleaved sizing order so training starts from the
# final Group3 interior column decision and ends at Group1 corner column.
ACTION_SEQUENCE = (
    "C_G3_Interior_b",
    "B_G3_Interior",
    "C_G3_Edge_b",
    "B_G3_Edge",
    "C_G3_Corner_b",
    "C_G2_Interior_b",
    "B_G2_Interior",
    "C_G2_Edge_b",
    "B_G2_Edge",
    "C_G2_Corner_b",
    "C_G1_Interior_b",
    "B_G1_Interior",
    "C_G1_Edge_b",
    "B_G1_Edge",
    "C_G1_Corner_b",
)
ACTION_DIM = len(ACTION_SEQUENCE)
MAX_DISCRETE_ACTIONS = max(len(COLUMN_CANDIDATES_MM), len(BEAM_PAIR_CANDIDATES_MM))


@dataclass(frozen=True)
class DiscreteActionSpec:
    index: int
    name: str
    kind: str
    group_id: int
    position: str


ACTION_SPECS: Tuple[DiscreteActionSpec, ...] = tuple(
    DiscreteActionSpec(
        index=index,
        name=name,
        kind="column" if name.startswith("C_") else "beam",
        group_id=int(name[3]),
        position="Edge" if name.endswith("Edge") else ("Interior" if name.endswith("Interior") else name.split("_")[2]),
    )
    for index, name in enumerate(ACTION_SEQUENCE)
)
ACTION_INDEX_LOOKUP: Dict[Tuple[str, int, str], int] = {
    (str(spec.kind), int(spec.group_id), str(spec.position)): int(spec.index)
    for spec in ACTION_SPECS
}
CONSTRAINED_ACTION_SAMPLING_ORDER = (
    ACTION_INDEX_LOOKUP[("column", 1, "Interior")],
    ACTION_INDEX_LOOKUP[("beam", 1, "Interior")],
    ACTION_INDEX_LOOKUP[("column", 1, "Edge")],
    ACTION_INDEX_LOOKUP[("beam", 1, "Edge")],
    ACTION_INDEX_LOOKUP[("column", 1, "Corner")],
    ACTION_INDEX_LOOKUP[("column", 2, "Interior")],
    ACTION_INDEX_LOOKUP[("beam", 2, "Interior")],
    ACTION_INDEX_LOOKUP[("column", 2, "Edge")],
    ACTION_INDEX_LOOKUP[("beam", 2, "Edge")],
    ACTION_INDEX_LOOKUP[("column", 2, "Corner")],
    ACTION_INDEX_LOOKUP[("column", 3, "Interior")],
    ACTION_INDEX_LOOKUP[("beam", 3, "Interior")],
    ACTION_INDEX_LOOKUP[("column", 3, "Edge")],
    ACTION_INDEX_LOOKUP[("beam", 3, "Edge")],
    ACTION_INDEX_LOOKUP[("column", 3, "Corner")],
)


def split_story_groups(num_stories: int) -> Dict[str, Dict[str, List[int]]]:
    if num_stories <= 0:
        counts = [0, 0, 0]
    else:
        group1 = min(num_stories, 2)
        remaining = max(num_stories - group1, 0)
        group2 = remaining // 2 + (1 if remaining % 2 else 0)
        group3 = remaining - group2
        counts = [group1, group2, group3]

    start = 1
    labels = ["bottom", "middle", "top"]
    groups: Dict[str, Dict[str, List[int]]] = {}
    story_to_group: Dict[int, str] = {}
    for idx, count in enumerate(counts):
        group_name = f"Group{idx + 1}"
        stories = list(range(start, start + count))
        groups[group_name] = {"label": labels[idx], "stories": stories}
        for story in stories:
            story_to_group[story] = group_name
        start += count
    return {"groups": groups, "story_to_group": story_to_group}


def story_to_group_id(story: int, num_stories: int) -> int:
    mapping = split_story_groups(num_stories)["story_to_group"]
    group_name = mapping[int(story)]
    return int(group_name[-1])


def empty_sizing_dict() -> Dict[str, Dict[str, int]]:
    sizing: Dict[str, Dict[str, int]] = {}
    for group_id in range(1, 4):
        sizing[f"Group{group_id}"] = {
            f"C_G{group_id}_Corner_b": 0,
            f"C_G{group_id}_Edge_b": 0,
            f"C_G{group_id}_Interior_b": 0,
            f"B_G{group_id}_Edge_b": 0,
            f"B_G{group_id}_Edge_h": 0,
            f"B_G{group_id}_Interior_b": 0,
            f"B_G{group_id}_Interior_h": 0,
        }
    return sizing


def clone_sizing_dict(sizing: Mapping[str, Mapping[str, int]]) -> Dict[str, Dict[str, int]]:
    cloned = empty_sizing_dict()
    for group_name, members in cloned.items():
        payload = sizing.get(group_name, {})
        for key in members:
            if key in payload:
                members[key] = int(payload[key])
    return cloned


def coerce_sizing_dict(
    sizing: Mapping[str, Mapping[str, int]],
    *,
    require_positive: bool = True,
) -> Dict[str, Dict[str, int]]:
    normalized = empty_sizing_dict()
    missing: list[str] = []
    invalid: list[str] = []
    for group_name, members in normalized.items():
        payload = sizing.get(group_name)
        if not isinstance(payload, Mapping):
            missing.extend(f"{group_name}.{key}" for key in members)
            continue
        for key in members:
            if key not in payload:
                missing.append(f"{group_name}.{key}")
                continue
            value = int(payload[key])
            if require_positive and value <= 0:
                invalid.append(f"{group_name}.{key}={value}")
                continue
            members[key] = value
    if missing:
        raise ValueError(f"Sizing payload is missing required entries: {missing}")
    if invalid:
        raise ValueError(f"Sizing payload contains invalid entries: {invalid}")
    return normalized


def maximum_sizing_dict() -> Dict[str, Dict[str, int]]:
    sizing = empty_sizing_dict()
    for group_id in range(1, 4):
        group_name = f"Group{group_id}"
        sizing[group_name][f"C_G{group_id}_Corner_b"] = int(COLUMN_MAX_MM)
        sizing[group_name][f"C_G{group_id}_Edge_b"] = int(COLUMN_MAX_MM)
        sizing[group_name][f"C_G{group_id}_Interior_b"] = int(COLUMN_MAX_MM)
        sizing[group_name][f"B_G{group_id}_Edge_b"] = int(BEAM_WIDTH_MAX_MM)
        sizing[group_name][f"B_G{group_id}_Edge_h"] = int(BEAM_HEIGHT_MAX_MM)
        sizing[group_name][f"B_G{group_id}_Interior_b"] = int(BEAM_WIDTH_MAX_MM)
        sizing[group_name][f"B_G{group_id}_Interior_h"] = int(BEAM_HEIGHT_MAX_MM)
    return sizing


def action_spec(action_index: int) -> DiscreteActionSpec:
    if not 0 <= int(action_index) < ACTION_DIM:
        raise IndexError(f"Action index must be in [0, {ACTION_DIM}), got {action_index}.")
    return ACTION_SPECS[int(action_index)]


def flatten_sizing_to_sequence(sizing: Dict[str, Dict[str, int]]) -> List[int]:
    values: List[int] = []
    for action_name in ACTION_SEQUENCE:
        if action_name.startswith("C_"):
            group_id = int(action_name[3])
            values.append(int(sizing[f"Group{group_id}"][action_name]))
            continue
        group_id = int(action_name[3])
        position = "Edge" if action_name.endswith("Edge") else "Interior"
        values.append(int(sizing[f"Group{group_id}"][f"B_G{group_id}_{position}_b"]))
        values.append(int(sizing[f"Group{group_id}"][f"B_G{group_id}_{position}_h"]))
    return values


def action_candidate_count(action_index: int) -> int:
    spec = action_spec(action_index)
    return len(COLUMN_CANDIDATES_MM) if spec.kind == "column" else len(BEAM_PAIR_CANDIDATES_MM)


def action_candidates(action_index: int) -> Tuple[int | Tuple[int, int], ...]:
    spec = action_spec(action_index)
    if spec.kind == "column":
        return tuple(COLUMN_CANDIDATES_MM)
    return tuple(BEAM_PAIR_CANDIDATES_MM)


def _section_value(candidate: int | Tuple[int, int]) -> Tuple[int, ...]:
    if isinstance(candidate, tuple):
        return tuple(int(value) for value in candidate)
    return (int(candidate),)


def _section_satisfies_lower(candidate: int | Tuple[int, int], lower: int | Tuple[int, int]) -> bool:
    candidate_values = _section_value(candidate)
    lower_values = _section_value(lower)
    if len(candidate_values) != len(lower_values):
        raise ValueError("Section comparison requires matching dimensionality.")
    return all(candidate_value >= lower_value for candidate_value, lower_value in zip(candidate_values, lower_values))


def _section_satisfies_upper(candidate: int | Tuple[int, int], upper: int | Tuple[int, int]) -> bool:
    candidate_values = _section_value(candidate)
    upper_values = _section_value(upper)
    if len(candidate_values) != len(upper_values):
        raise ValueError("Section comparison requires matching dimensionality.")
    return all(candidate_value <= upper_value for candidate_value, upper_value in zip(candidate_values, upper_values))


def _selected_action_value(sizing: Dict[str, Dict[str, int]], action_index: int) -> int | Tuple[int, int] | None:
    spec = action_spec(action_index)
    group_name = f"Group{spec.group_id}"
    if spec.kind == "column":
        key = f"C_G{spec.group_id}_{spec.position}_b"
        value = int(sizing.get(group_name, {}).get(key, 0))
        return value if value > 0 else None
    width_key = f"B_G{spec.group_id}_{spec.position}_b"
    depth_key = f"B_G{spec.group_id}_{spec.position}_h"
    width_value = int(sizing.get(group_name, {}).get(width_key, 0))
    depth_value = int(sizing.get(group_name, {}).get(depth_key, 0))
    if width_value <= 0 or depth_value <= 0:
        return None
    return (width_value, depth_value)


def _same_group_upper_bound_action_index(spec: DiscreteActionSpec) -> int | None:
    if spec.kind == "column":
        if spec.position == "Edge":
            return ACTION_INDEX_LOOKUP[("column", int(spec.group_id), "Interior")]
        if spec.position == "Corner":
            return ACTION_INDEX_LOOKUP[("column", int(spec.group_id), "Edge")]
        return None
    if spec.position == "Edge":
        return ACTION_INDEX_LOOKUP[("beam", int(spec.group_id), "Interior")]
    return None


def _lower_story_upper_bound_action_index(spec: DiscreteActionSpec) -> int | None:
    if int(spec.group_id) <= 1:
        return None
    return ACTION_INDEX_LOOKUP[(str(spec.kind), int(spec.group_id) - 1, str(spec.position))]


def _upper_story_lower_bound_action_index(spec: DiscreteActionSpec) -> int | None:
    if int(spec.group_id) >= 3:
        return None
    return ACTION_INDEX_LOOKUP[(str(spec.kind), int(spec.group_id) + 1, str(spec.position))]


def _beam_geometry_is_feasible(candidate: Tuple[int, int]) -> bool:
    width_mm = int(candidate[0])
    depth_mm = int(candidate[1])
    if width_mm <= 0 or depth_mm <= 0:
        return False
    if width_mm > depth_mm:
        return False
    aspect_ratio = float(depth_mm) / float(width_mm)
    return 1.5 <= aspect_ratio <= 3.0


def _candidate_satisfies_engineering_rules(
    *,
    action_index: int,
    sizing: Dict[str, Dict[str, int]],
    candidate: int | Tuple[int, int],
) -> bool:
    spec = action_spec(action_index)
    if spec.kind == "beam" and not _beam_geometry_is_feasible(tuple(int(value) for value in candidate)):
        return False

    lower_bounds: list[int | Tuple[int, int]] = []
    upper_bounds: list[int | Tuple[int, int]] = []

    same_group_upper_action_index = _same_group_upper_bound_action_index(spec)
    if same_group_upper_action_index is not None:
        upper_candidate = _selected_action_value(sizing, same_group_upper_action_index)
        if upper_candidate is not None:
            upper_bounds.append(upper_candidate)

    lower_story_upper_action_index = _lower_story_upper_bound_action_index(spec)
    if lower_story_upper_action_index is not None:
        upper_candidate = _selected_action_value(sizing, lower_story_upper_action_index)
        if upper_candidate is not None:
            upper_bounds.append(upper_candidate)

    upper_story_lower_action_index = _upper_story_lower_bound_action_index(spec)
    if upper_story_lower_action_index is not None:
        lower_candidate = _selected_action_value(sizing, upper_story_lower_action_index)
        if lower_candidate is not None:
            lower_bounds.append(lower_candidate)

    if any(not _section_satisfies_lower(candidate, lower_bound) for lower_bound in lower_bounds):
        return False
    if any(not _section_satisfies_upper(candidate, upper_bound) for upper_bound in upper_bounds):
        return False
    return True


def action_candidate_mask(action_index: int, sizing: Dict[str, Dict[str, int]]) -> np.ndarray:
    candidates = action_candidates(action_index)
    valid_mask = np.ones((len(candidates),), dtype=bool)

    for candidate_index, candidate in enumerate(candidates):
        if not _candidate_satisfies_engineering_rules(
            action_index=int(action_index),
            sizing=sizing,
            candidate=candidate,
        ):
            valid_mask[candidate_index] = False

    if not bool(valid_mask.any()):
        raise RuntimeError(f"No constrained candidates are available for action index {action_index}.")
    return valid_mask


def _column_value(sizing: Dict[str, Dict[str, int]], group_id: int, position: str) -> int:
    return int(sizing[f"Group{group_id}"][f"C_G{group_id}_{position}_b"])


def _beam_value(sizing: Dict[str, Dict[str, int]], group_id: int, position: str) -> Tuple[int, int]:
    group_name = f"Group{group_id}"
    return (
        int(sizing[group_name][f"B_G{group_id}_{position}_b"]),
        int(sizing[group_name][f"B_G{group_id}_{position}_h"]),
    )


def _select_candidate(candidates: Sequence[int], scalar: float) -> int:
    if len(candidates) == 0:
        raise ValueError("No feasible candidates are available.")
    clipped = max(-1.0, min(1.0, float(scalar)))
    scaled = (clipped + 1.0) * 0.5
    index = int(round(scaled * (len(candidates) - 1)))
    return int(candidates[index])


def _select_pair(candidates: Sequence[Tuple[int, int]], scalar: float) -> Tuple[int, int]:
    if len(candidates) == 0:
        raise ValueError("No feasible beam candidates are available.")
    clipped = max(-1.0, min(1.0, float(scalar)))
    scaled = (clipped + 1.0) * 0.5
    index = int(round(scaled * (len(candidates) - 1)))
    return tuple(int(v) for v in candidates[index])


def apply_discrete_action_to_sizing(
    sizing: Dict[str, Dict[str, int]],
    action_index: int,
    candidate_index: int,
) -> Dict[str, Dict[str, int]]:
    spec = action_spec(action_index)
    candidates = action_candidates(action_index)
    if not 0 <= int(candidate_index) < len(candidates):
        raise IndexError(
            f"Candidate index must be in [0, {len(candidates)}), got {candidate_index} for action {spec.name}.",
        )

    group_name = f"Group{spec.group_id}"
    candidate = candidates[int(candidate_index)]
    if spec.kind == "column":
        sizing[group_name][f"C_G{spec.group_id}_{spec.position}_b"] = int(candidate)
        return sizing

    width_mm, depth_mm = candidate
    sizing[group_name][f"B_G{spec.group_id}_{spec.position}_b"] = int(width_mm)
    sizing[group_name][f"B_G{spec.group_id}_{spec.position}_h"] = int(depth_mm)
    return sizing


def sizing_from_discrete_actions(action_indices: Sequence[int]) -> Dict[str, Dict[str, int]]:
    if len(action_indices) != ACTION_DIM:
        raise ValueError(f"Expected {ACTION_DIM} discrete actions, got {len(action_indices)}.")
    sizing = empty_sizing_dict()
    for action_index, candidate_index in enumerate(action_indices):
        apply_discrete_action_to_sizing(sizing, action_index, int(candidate_index))
    return sizing


def sample_random_discrete_sizing(
    rng: np.random.Generator,
    *,
    respect_constraints: bool = True,
) -> tuple[Dict[str, Dict[str, int]], Tuple[int, ...]]:
    sizing = empty_sizing_dict()
    action_indices: List[int] = [-1 for _ in range(ACTION_DIM)]
    sampling_order = CONSTRAINED_ACTION_SAMPLING_ORDER if respect_constraints else tuple(range(ACTION_DIM))
    for action_index in sampling_order:
        candidate_count = action_candidate_count(action_index)
        if candidate_count <= 0:
            raise RuntimeError(f"No discrete candidates are available for action index {action_index}.")
        if respect_constraints:
            candidate_mask = action_candidate_mask(action_index, sizing)
            candidate_choices = np.flatnonzero(candidate_mask)
            if candidate_choices.size == 0:
                raise RuntimeError(f"No constrained candidates are available for action index {action_index}.")
            candidate_index = int(candidate_choices[int(rng.integers(low=0, high=int(candidate_choices.size)))])
        else:
            candidate_index = int(rng.integers(low=0, high=candidate_count))
        apply_discrete_action_to_sizing(sizing, action_index, candidate_index)
        action_indices[action_index] = int(candidate_index)

    if any(int(candidate_index) < 0 for candidate_index in action_indices):
        raise RuntimeError("Random discrete sizing failed to populate every action index.")
    if respect_constraints:
        for action_index, candidate_index in enumerate(action_indices):
            full_mask = action_candidate_mask(action_index, sizing)
            if not bool(full_mask[int(candidate_index)]):
                raise RuntimeError(
                    f"Random discrete sizing produced an invalid constrained action at index {action_index}: {candidate_index}.",
                )
    return sizing, tuple(int(candidate_index) for candidate_index in action_indices)


def sizing_from_continuous_action(action: Sequence[float]) -> Dict[str, Dict[str, int]]:
    if len(action) != ACTION_DIM:
        raise ValueError(f"Expected action dimension {ACTION_DIM}, got {len(action)}.")

    sizing = empty_sizing_dict()
    for action_index, scalar in enumerate(action):
        spec = action_spec(action_index)
        group_name = f"Group{spec.group_id}"
        if spec.kind == "column":
            sizing[group_name][f"C_G{spec.group_id}_{spec.position}_b"] = int(
                _select_candidate(COLUMN_CANDIDATES_MM, scalar),
            )
            continue
        width_mm, depth_mm = _select_pair(BEAM_PAIR_CANDIDATES_MM, scalar)
        sizing[group_name][f"B_G{spec.group_id}_{spec.position}_b"] = int(width_mm)
        sizing[group_name][f"B_G{spec.group_id}_{spec.position}_h"] = int(depth_mm)

    return sizing
