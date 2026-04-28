from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch_geometric.data import Data

from ..action.design_space import (
    ACTION_DIM,
    coerce_sizing_dict,
    sample_random_discrete_sizing,
    sizing_from_continuous_action,
    story_to_group_id,
)
from ..surrogate.structgnn import StructGNNSurrogate, SurrogatePrediction


MM_TO_M = 1e-3
CONCRETE_UNIT_WEIGHT = 25.0
GRAVITY_ACCEL = 9.80665
CONCRETE_STRENGTH_MPA_TO_KN_PER_M2 = 1000.0
TORSION_RATIO_LIMIT = 0.95
DRIFT_LIMIT_PERMILLE = 1000.0 / 550.0
COLUMN_AXIAL_COMPRESSION_LIMIT = 0.75
BEAM_REINFORCEMENT_LIMIT = 0.0275
DEFAULT_DISCOUNT_FACTOR = 0.95
DEFAULT_TERMINAL_BONUS_MU = 0.15
DEFAULT_TERMINAL_PENALTY_NU = 3.5
DEFAULT_CONSTRAINT_WEIGHT_TORSION = 0.80
DEFAULT_CONSTRAINT_WEIGHT_DRIFT = 0.50
DEFAULT_CONSTRAINT_WEIGHT_COLUMN = 0.75
DEFAULT_CONSTRAINT_WEIGHT_BEAM = 1.45
DEFAULT_SHAPING_VOLUME_WEIGHT = 0.0
DEFAULT_SHAPING_BOUNDARY_WEIGHT = 0.75
DEFAULT_SHAPING_VIOLATION_WEIGHT = 1.8
DEFAULT_SHAPING_ABSOLUTE_VIOLATION_WEIGHT = 0.08
DEFAULT_SHAPING_COLUMN_VIOLATION_WEIGHT = 0.25
DEFAULT_SHAPING_BEAM_VIOLATION_WEIGHT = 0.35
DEFAULT_PERIOD_RATIO_TARGET = 0.95
DEFAULT_SHAPING_PERIOD_RATIO_WEIGHT = 0.0
DEFAULT_SHAPING_PERIOD_RATIO_EXCESS_WEIGHT = 0.0
DEFAULT_SHAPING_PERIOD_RATIO_BONUS_WEIGHT = 0.0
DEFAULT_ADAPTIVE_LOWER_BOUND_ETA = 0.0
DEFAULT_VIOLATION_LINEAR_WEIGHT = 1.4
DEFAULT_VIOLATION_QUADRATIC_WEIGHT = 5.5
DEFAULT_TERMINAL_CORRIDOR_PENALTY_WEIGHT = 0.35
DEFAULT_TERMINAL_VIOLATION_PENALTY_WEIGHT = 0.35
DEFAULT_TERMINAL_COLUMN_VIOLATION_PENALTY_WEIGHT = 0.20
DEFAULT_TERMINAL_BEAM_VIOLATION_PENALTY_WEIGHT = 0.30
DEFAULT_TERMINAL_CONSTRAINT_LIMIT_SCALE = 0.90
DEFAULT_VOLUME_GROUP_VERTICAL_WEIGHTS = (0.7, 1.0, 1.3)
DEFAULT_VOLUME_COLUMN_POSITION_WEIGHTS = (1.25, 1.0, 0.75)
DEFAULT_VOLUME_BEAM_POSITION_WEIGHTS = (0.60, 0.35)
DEFAULT_BEAM_POSITION_SHAPING_LIMIT_SCALES = (0.9, 0.85)
DEFAULT_UTILIZATION_NODE_VERTICAL_WEIGHTS = (1.3, 1.15, 0.95, 0.6)
DEFAULT_UTILIZATION_NODE_POSITION_WEIGHTS = (0.75, 1.0, 1.25)
DEFAULT_OVERALL_VIOLATION_PENALTY_SCALE = 4.0
DEFAULT_TORSION_CORRIDOR_LOWER = 1.0
DEFAULT_TORSION_CORRIDOR_UPPER = 1.0
DEFAULT_DRIFT_CORRIDOR_LOWER = 1.0
DEFAULT_DRIFT_CORRIDOR_UPPER = 1.0
DEFAULT_COLUMN_CORRIDOR_LOWER = 1.0
DEFAULT_COLUMN_CORRIDOR_UPPER = 1.0
DEFAULT_BEAM_CORRIDOR_LOWER = 1.0
DEFAULT_BEAM_CORRIDOR_UPPER = 1.0
DEFAULT_REBAR_YIELD_STRENGTH_MPA = 360.0
DEFAULT_BEAM_RESULTANT_OFFSET_MM = 60.0
DEFAULT_BEAM_REBAR_DIAMETER_MM = 25.0
DEFAULT_BEAM_SINGLE_LAYER_CENTROID_MM = 42.5
DEFAULT_BEAM_DOUBLE_LAYER_CENTROID_MM = 67.5
DEFAULT_BEAM_COMPRESSION_LAYER_CENTROID_MM = 42.5
DEFAULT_BEAM_REBAR_CLEAR_SPACING_MM = 25.0
DEFAULT_BEAM_REBAR_ELASTIC_MODULUS_MPA = 200000.0
DEFAULT_BEAM_CONCRETE_ALPHA1 = 1.0
DEFAULT_BEAM_CONCRETE_BETA1 = 0.8
DEFAULT_BEAM_CONCRETE_EPSILON_CU = 0.0033
# The updated StructGNN surrogate emits edge-level targets:
#   [i_story_drift_X, i_story_drift_Y, j_story_drift_X, j_story_drift_Y,
#    period_ratio_torsion_to_max_trans, i_end_P_or_M3, j_end_P_or_M3]
# Drift is interpreted per member end, period_ratio is treated as a frame-level
# torsion indicator repeated on edges, and the end response represents axial
# force for columns or flexural demand for beams.
DEFAULT_BEAM_FACE_AXES = ("y", "y", "x", "x")
GROUP_STRENGTH = {
    1: {"E": 32500000.0, "f_c": 19.1, "ftd": 1.71},
    2: {"E": 31500000.0, "f_c": 16.7, "ftd": 1.57},
    3: {"E": 31500000.0, "f_c": 16.7, "ftd": 1.57},
}
X_INDEX_I = 9
X_INDEX_J = 10
X_INDEX_K = 11
X_INDEX_M_SW_COL = 17
X_INDEX_M_SW_BEAM = 18
X_INDEX_M_TOTAL = 23
EDGE_Y_INDEX_I_STORY_DRIFT_X = 0
EDGE_Y_INDEX_I_STORY_DRIFT_Y = 1
EDGE_Y_INDEX_J_STORY_DRIFT_X = 2
EDGE_Y_INDEX_J_STORY_DRIFT_Y = 3
EDGE_Y_INDEX_PERIOD_RATIO = 4
EDGE_Y_INDEX_I_END_RESPONSE = 5
EDGE_Y_INDEX_J_END_RESPONSE = 6
NODE_POOL_VERTICAL_LABELS = ("Base", "Group1", "Group2", "Group3")
NODE_POOL_HORIZONTAL_LABELS = ("Corner", "Edge", "Interior")
BEAM_POSITION_LABELS = ("Edge", "Interior")


@dataclass(frozen=True)
class MemberRecord:
    kind: str
    group_id: int
    position: str
    story: int
    undirected_nodes: Tuple[int, int]
    directed_edge_indices: Tuple[int, ...]
    length: float


@dataclass(frozen=True)
class MemberGroupRecord:
    kind: str
    group_id: int
    position: str
    edge_indices: torch.Tensor
    node_i: torch.Tensor
    node_j: torch.Tensor
    lengths: torch.Tensor


@dataclass(frozen=True)
class NodeFaceLookup:
    column_neg_z: MemberRecord | None = None
    column_pos_z: MemberRecord | None = None
    beam_neg_x: MemberRecord | None = None
    beam_pos_x: MemberRecord | None = None
    beam_neg_y: MemberRecord | None = None
    beam_pos_y: MemberRecord | None = None


@dataclass(frozen=True)
class RewardConfig:
    discount_factor: float = DEFAULT_DISCOUNT_FACTOR
    terminal_bonus_mu: float = DEFAULT_TERMINAL_BONUS_MU
    terminal_penalty_nu: float = DEFAULT_TERMINAL_PENALTY_NU
    constraint_weight_torsion: float = DEFAULT_CONSTRAINT_WEIGHT_TORSION
    constraint_weight_drift: float = DEFAULT_CONSTRAINT_WEIGHT_DRIFT
    constraint_weight_column: float = DEFAULT_CONSTRAINT_WEIGHT_COLUMN
    constraint_weight_beam: float = DEFAULT_CONSTRAINT_WEIGHT_BEAM
    shaping_volume_weight: float = DEFAULT_SHAPING_VOLUME_WEIGHT
    shaping_boundary_weight: float = DEFAULT_SHAPING_BOUNDARY_WEIGHT
    shaping_violation_weight: float = DEFAULT_SHAPING_VIOLATION_WEIGHT
    shaping_absolute_violation_weight: float = DEFAULT_SHAPING_ABSOLUTE_VIOLATION_WEIGHT
    shaping_column_violation_weight: float = DEFAULT_SHAPING_COLUMN_VIOLATION_WEIGHT
    shaping_beam_violation_weight: float = DEFAULT_SHAPING_BEAM_VIOLATION_WEIGHT
    period_ratio_target: float = DEFAULT_PERIOD_RATIO_TARGET
    shaping_period_ratio_weight: float = DEFAULT_SHAPING_PERIOD_RATIO_WEIGHT
    shaping_period_ratio_excess_weight: float = DEFAULT_SHAPING_PERIOD_RATIO_EXCESS_WEIGHT
    shaping_period_ratio_bonus_weight: float = DEFAULT_SHAPING_PERIOD_RATIO_BONUS_WEIGHT
    adaptive_lower_bound_eta: float = DEFAULT_ADAPTIVE_LOWER_BOUND_ETA
    violation_linear_weight: float = DEFAULT_VIOLATION_LINEAR_WEIGHT
    violation_quadratic_weight: float = DEFAULT_VIOLATION_QUADRATIC_WEIGHT
    terminal_corridor_penalty_weight: float = DEFAULT_TERMINAL_CORRIDOR_PENALTY_WEIGHT
    terminal_violation_penalty_weight: float = DEFAULT_TERMINAL_VIOLATION_PENALTY_WEIGHT
    terminal_column_violation_penalty_weight: float = DEFAULT_TERMINAL_COLUMN_VIOLATION_PENALTY_WEIGHT
    terminal_beam_violation_penalty_weight: float = DEFAULT_TERMINAL_BEAM_VIOLATION_PENALTY_WEIGHT
    terminal_constraint_limit_scale: float = DEFAULT_TERMINAL_CONSTRAINT_LIMIT_SCALE
    volume_group_vertical_weights: Tuple[float, float, float] = DEFAULT_VOLUME_GROUP_VERTICAL_WEIGHTS
    volume_column_position_weights: Tuple[float, float, float] = DEFAULT_VOLUME_COLUMN_POSITION_WEIGHTS
    volume_beam_position_weights: Tuple[float, float] = DEFAULT_VOLUME_BEAM_POSITION_WEIGHTS
    beam_position_shaping_limit_scales: Tuple[float, float] = DEFAULT_BEAM_POSITION_SHAPING_LIMIT_SCALES
    utilization_node_vertical_weights: Tuple[float, float, float, float] = DEFAULT_UTILIZATION_NODE_VERTICAL_WEIGHTS
    utilization_node_position_weights: Tuple[float, float, float] = DEFAULT_UTILIZATION_NODE_POSITION_WEIGHTS
    overall_violation_penalty_scale: float = DEFAULT_OVERALL_VIOLATION_PENALTY_SCALE
    torsion_corridor_lower: float = DEFAULT_TORSION_CORRIDOR_LOWER
    torsion_corridor_upper: float = DEFAULT_TORSION_CORRIDOR_UPPER
    drift_corridor_lower: float = DEFAULT_DRIFT_CORRIDOR_LOWER
    drift_corridor_upper: float = DEFAULT_DRIFT_CORRIDOR_UPPER
    column_corridor_lower: float = DEFAULT_COLUMN_CORRIDOR_LOWER
    column_corridor_upper: float = DEFAULT_COLUMN_CORRIDOR_UPPER
    beam_corridor_lower: float = DEFAULT_BEAM_CORRIDOR_LOWER
    beam_corridor_upper: float = DEFAULT_BEAM_CORRIDOR_UPPER
    beam_rebar_yield_strength_mpa: float = DEFAULT_REBAR_YIELD_STRENGTH_MPA
    beam_resultant_offset_mm: float = DEFAULT_BEAM_RESULTANT_OFFSET_MM
    beam_rebar_diameter_mm: float = DEFAULT_BEAM_REBAR_DIAMETER_MM
    beam_single_layer_centroid_mm: float = DEFAULT_BEAM_SINGLE_LAYER_CENTROID_MM
    beam_double_layer_centroid_mm: float = DEFAULT_BEAM_DOUBLE_LAYER_CENTROID_MM
    beam_compression_layer_centroid_mm: float = DEFAULT_BEAM_COMPRESSION_LAYER_CENTROID_MM
    beam_rebar_clear_spacing_mm: float = DEFAULT_BEAM_REBAR_CLEAR_SPACING_MM
    beam_rebar_elastic_modulus_mpa: float = DEFAULT_BEAM_REBAR_ELASTIC_MODULUS_MPA
    beam_concrete_alpha1: float = DEFAULT_BEAM_CONCRETE_ALPHA1
    beam_concrete_beta1: float = DEFAULT_BEAM_CONCRETE_BETA1
    beam_concrete_epsilon_cu: float = DEFAULT_BEAM_CONCRETE_EPSILON_CU
    beam_face_axes: Tuple[str, str, str, str] = DEFAULT_BEAM_FACE_AXES

    @staticmethod
    def _coerce_positive_weight_tuple(
        values: Sequence[float],
        *,
        expected_len: int,
        name: str,
    ) -> Tuple[float, ...]:
        resolved = tuple(float(value) for value in values)
        if len(resolved) != int(expected_len):
            raise ValueError(f"{name} must contain exactly {expected_len} entries.")
        if any(value <= 0.0 for value in resolved):
            raise ValueError(f"All entries in {name} must be > 0.")
        return resolved

    @staticmethod
    def _normalize_relative_weights(values: Sequence[float]) -> Tuple[float, ...]:
        resolved = tuple(float(value) for value in values)
        total = sum(resolved)
        if total <= 0.0:
            raise ValueError("Relative weights must sum to a positive value.")
        scale = float(len(resolved)) / total
        return tuple(float(value * scale) for value in resolved)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "volume_group_vertical_weights",
            self._coerce_positive_weight_tuple(
                self.volume_group_vertical_weights,
                expected_len=3,
                name="volume_group_vertical_weights",
            ),
        )
        object.__setattr__(
            self,
            "volume_column_position_weights",
            self._coerce_positive_weight_tuple(
                self.volume_column_position_weights,
                expected_len=3,
                name="volume_column_position_weights",
            ),
        )
        object.__setattr__(
            self,
            "volume_beam_position_weights",
            self._coerce_positive_weight_tuple(
                self.volume_beam_position_weights,
                expected_len=2,
                name="volume_beam_position_weights",
            ),
        )
        object.__setattr__(
            self,
            "beam_position_shaping_limit_scales",
            self._coerce_positive_weight_tuple(
                self.beam_position_shaping_limit_scales,
                expected_len=2,
                name="beam_position_shaping_limit_scales",
            ),
        )
        object.__setattr__(
            self,
            "utilization_node_vertical_weights",
            self._coerce_positive_weight_tuple(
                self.utilization_node_vertical_weights,
                expected_len=4,
                name="utilization_node_vertical_weights",
            ),
        )
        object.__setattr__(
            self,
            "utilization_node_position_weights",
            self._coerce_positive_weight_tuple(
                self.utilization_node_position_weights,
                expected_len=3,
                name="utilization_node_position_weights",
            ),
        )
        if not 0.0 < float(self.discount_factor) < 1.0:
            raise ValueError("discount_factor must be in (0, 1).")
        if float(self.terminal_bonus_mu) <= 0.0:
            raise ValueError("terminal_bonus_mu must be > 0.")
        if float(self.terminal_penalty_nu) <= 0.0:
            raise ValueError("terminal_penalty_nu must be > 0.")
        if float(self.constraint_weight_torsion) < 0.0:
            raise ValueError("constraint_weight_torsion must be >= 0.")
        if float(self.constraint_weight_drift) < 0.0:
            raise ValueError("constraint_weight_drift must be >= 0.")
        if float(self.constraint_weight_column) < 0.0:
            raise ValueError("constraint_weight_column must be >= 0.")
        if float(self.constraint_weight_beam) < 0.0:
            raise ValueError("constraint_weight_beam must be >= 0.")
        if (
            float(self.constraint_weight_torsion)
            + float(self.constraint_weight_drift)
            + float(self.constraint_weight_column)
            + float(self.constraint_weight_beam)
            <= 0.0
        ):
            raise ValueError("At least one constraint weight must be > 0.")
        if float(self.shaping_volume_weight) < 0.0:
            raise ValueError("shaping_volume_weight must be >= 0.")
        if float(self.shaping_boundary_weight) < 0.0:
            raise ValueError("shaping_boundary_weight must be >= 0.")
        if float(self.shaping_violation_weight) < 0.0:
            raise ValueError("shaping_violation_weight must be >= 0.")
        if float(self.shaping_absolute_violation_weight) < 0.0:
            raise ValueError("shaping_absolute_violation_weight must be >= 0.")
        if float(self.shaping_column_violation_weight) < 0.0:
            raise ValueError("shaping_column_violation_weight must be >= 0.")
        if float(self.shaping_beam_violation_weight) < 0.0:
            raise ValueError("shaping_beam_violation_weight must be >= 0.")
        if float(self.period_ratio_target) <= 0.0:
            raise ValueError("period_ratio_target must be > 0.")
        if float(self.shaping_period_ratio_weight) < 0.0:
            raise ValueError("shaping_period_ratio_weight must be >= 0.")
        if float(self.shaping_period_ratio_excess_weight) < 0.0:
            raise ValueError("shaping_period_ratio_excess_weight must be >= 0.")
        if float(self.shaping_period_ratio_bonus_weight) < 0.0:
            raise ValueError("shaping_period_ratio_bonus_weight must be >= 0.")
        if float(self.adaptive_lower_bound_eta) < 0.0:
            raise ValueError("adaptive_lower_bound_eta must be >= 0.")
        if float(self.violation_linear_weight) < 0.0:
            raise ValueError("violation_linear_weight must be >= 0.")
        if float(self.violation_quadratic_weight) < 0.0:
            raise ValueError("violation_quadratic_weight must be >= 0.")
        if float(self.violation_linear_weight) + float(self.violation_quadratic_weight) <= 0.0:
            raise ValueError("At least one violation weight must be > 0.")
        if float(self.terminal_corridor_penalty_weight) < 0.0:
            raise ValueError("terminal_corridor_penalty_weight must be >= 0.")
        if float(self.terminal_violation_penalty_weight) < 0.0:
            raise ValueError("terminal_violation_penalty_weight must be >= 0.")
        if float(self.terminal_column_violation_penalty_weight) < 0.0:
            raise ValueError("terminal_column_violation_penalty_weight must be >= 0.")
        if float(self.terminal_beam_violation_penalty_weight) < 0.0:
            raise ValueError("terminal_beam_violation_penalty_weight must be >= 0.")
        if not 0.0 < float(self.terminal_constraint_limit_scale) <= 1.0:
            raise ValueError("terminal_constraint_limit_scale must be in (0, 1].")
        if any(float(value) > 1.0 for value in self.beam_position_shaping_limit_scales):
            raise ValueError("beam_position_shaping_limit_scales must be in (0, 1].")
        if float(self.overall_violation_penalty_scale) <= 0.0:
            raise ValueError("overall_violation_penalty_scale must be > 0.")
        corridor_bounds = (
            ("torsion", self.torsion_corridor_lower, self.torsion_corridor_upper),
            ("drift", self.drift_corridor_lower, self.drift_corridor_upper),
            ("column", self.column_corridor_lower, self.column_corridor_upper),
            ("beam", self.beam_corridor_lower, self.beam_corridor_upper),
        )
        for name, lower, upper in corridor_bounds:
            lower_value = float(lower)
            upper_value = float(upper)
            if lower_value < 0.0:
                raise ValueError(f"{name}_corridor_lower must be >= 0.")
            if upper_value < lower_value:
                raise ValueError(f"{name}_corridor_upper must be >= {name}_corridor_lower.")
        if float(self.beam_rebar_yield_strength_mpa) <= 0.0:
            raise ValueError("beam_rebar_yield_strength_mpa must be > 0.")
        if float(self.beam_resultant_offset_mm) <= 0.0:
            raise ValueError("beam_resultant_offset_mm must be > 0.")
        if float(self.beam_rebar_diameter_mm) <= 0.0:
            raise ValueError("beam_rebar_diameter_mm must be > 0.")
        if float(self.beam_single_layer_centroid_mm) <= 0.0:
            raise ValueError("beam_single_layer_centroid_mm must be > 0.")
        if float(self.beam_double_layer_centroid_mm) <= float(self.beam_single_layer_centroid_mm):
            raise ValueError("beam_double_layer_centroid_mm must be > beam_single_layer_centroid_mm.")
        if float(self.beam_compression_layer_centroid_mm) <= 0.0:
            raise ValueError("beam_compression_layer_centroid_mm must be > 0.")
        if float(self.beam_rebar_clear_spacing_mm) < 0.0:
            raise ValueError("beam_rebar_clear_spacing_mm must be >= 0.")
        if float(self.beam_rebar_elastic_modulus_mpa) <= 0.0:
            raise ValueError("beam_rebar_elastic_modulus_mpa must be > 0.")
        if float(self.beam_concrete_alpha1) <= 0.0:
            raise ValueError("beam_concrete_alpha1 must be > 0.")
        if float(self.beam_concrete_beta1) <= 0.0:
            raise ValueError("beam_concrete_beta1 must be > 0.")
        if float(self.beam_concrete_epsilon_cu) <= 0.0:
            raise ValueError("beam_concrete_epsilon_cu must be > 0.")
        if len(self.beam_face_axes) != 4 or any(axis not in {"x", "y"} for axis in self.beam_face_axes):
            raise ValueError("beam_face_axes must contain four entries drawn from {'x', 'y'}.")

    def as_dict(self) -> Dict[str, object]:
        return {
            "discount_factor": float(self.discount_factor),
            "terminal_bonus_mu": float(self.terminal_bonus_mu),
            "terminal_penalty_nu": float(self.terminal_penalty_nu),
            "constraint_weight_torsion": float(self.constraint_weight_torsion),
            "constraint_weight_drift": float(self.constraint_weight_drift),
            "constraint_weight_column": float(self.constraint_weight_column),
            "constraint_weight_beam": float(self.constraint_weight_beam),
            "shaping_volume_weight": float(self.shaping_volume_weight),
            "shaping_boundary_weight": float(self.shaping_boundary_weight),
            "shaping_violation_weight": float(self.shaping_violation_weight),
            "shaping_absolute_violation_weight": float(self.shaping_absolute_violation_weight),
            "shaping_column_violation_weight": float(self.shaping_column_violation_weight),
            "shaping_beam_violation_weight": float(self.shaping_beam_violation_weight),
            "period_ratio_target": float(self.period_ratio_target),
            "shaping_period_ratio_weight": float(self.shaping_period_ratio_weight),
            "shaping_period_ratio_excess_weight": float(self.shaping_period_ratio_excess_weight),
            "shaping_period_ratio_bonus_weight": float(self.shaping_period_ratio_bonus_weight),
            "adaptive_lower_bound_eta": float(self.adaptive_lower_bound_eta),
            "violation_linear_weight": float(self.violation_linear_weight),
            "violation_quadratic_weight": float(self.violation_quadratic_weight),
            "terminal_corridor_penalty_weight": float(self.terminal_corridor_penalty_weight),
            "terminal_violation_penalty_weight": float(self.terminal_violation_penalty_weight),
            "terminal_column_violation_penalty_weight": float(
                self.terminal_column_violation_penalty_weight
            ),
            "terminal_beam_violation_penalty_weight": float(self.terminal_beam_violation_penalty_weight),
            "terminal_constraint_limit_scale": float(self.terminal_constraint_limit_scale),
            "volume_group_vertical_weights": [float(value) for value in self.volume_group_vertical_weights],
            "volume_column_position_weights": [float(value) for value in self.volume_column_position_weights],
            "volume_beam_position_weights": [float(value) for value in self.volume_beam_position_weights],
            "beam_position_shaping_limit_scales": [
                float(value) for value in self.beam_position_shaping_limit_scales
            ],
            "utilization_node_vertical_weights": [float(value) for value in self.utilization_node_vertical_weights],
            "utilization_node_position_weights": [float(value) for value in self.utilization_node_position_weights],
            "overall_violation_penalty_scale": float(self.overall_violation_penalty_scale),
            "torsion_corridor_lower": float(self.torsion_corridor_lower),
            "torsion_corridor_upper": float(self.torsion_corridor_upper),
            "drift_corridor_lower": float(self.drift_corridor_lower),
            "drift_corridor_upper": float(self.drift_corridor_upper),
            "column_corridor_lower": float(self.column_corridor_lower),
            "column_corridor_upper": float(self.column_corridor_upper),
            "beam_corridor_lower": float(self.beam_corridor_lower),
            "beam_corridor_upper": float(self.beam_corridor_upper),
            "beam_rebar_yield_strength_mpa": float(self.beam_rebar_yield_strength_mpa),
            "beam_resultant_offset_mm": float(self.beam_resultant_offset_mm),
            "beam_rebar_diameter_mm": float(self.beam_rebar_diameter_mm),
            "beam_single_layer_centroid_mm": float(self.beam_single_layer_centroid_mm),
            "beam_double_layer_centroid_mm": float(self.beam_double_layer_centroid_mm),
            "beam_compression_layer_centroid_mm": float(self.beam_compression_layer_centroid_mm),
            "beam_rebar_clear_spacing_mm": float(self.beam_rebar_clear_spacing_mm),
            "beam_rebar_elastic_modulus_mpa": float(self.beam_rebar_elastic_modulus_mpa),
            "beam_concrete_alpha1": float(self.beam_concrete_alpha1),
            "beam_concrete_beta1": float(self.beam_concrete_beta1),
            "beam_concrete_epsilon_cu": float(self.beam_concrete_epsilon_cu),
            "beam_face_axes": list(self.beam_face_axes),
        }

    def constraint_weights(self) -> Tuple[float, float, float, float]:
        return (
            float(self.constraint_weight_torsion),
            float(self.constraint_weight_drift),
            float(self.constraint_weight_column),
            float(self.constraint_weight_beam),
        )

    def utilization_corridors(self) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
        return (
            (float(self.torsion_corridor_lower), float(self.torsion_corridor_upper)),
            (float(self.drift_corridor_lower), float(self.drift_corridor_upper)),
            (float(self.column_corridor_lower), float(self.column_corridor_upper)),
            (float(self.beam_corridor_lower), float(self.beam_corridor_upper)),
        )

    @property
    def constraint_limit_scale(self) -> float:
        return float(self.terminal_constraint_limit_scale)

    def normalized_volume_group_vertical_weights(self) -> Tuple[float, float, float]:
        return self._normalize_relative_weights(self.volume_group_vertical_weights)

    def normalized_volume_column_position_weights(self) -> Tuple[float, float, float]:
        return self._normalize_relative_weights(self.volume_column_position_weights)

    def normalized_volume_beam_position_weights(self) -> Tuple[float, float]:
        return self._normalize_relative_weights(self.volume_beam_position_weights)

    def normalized_utilization_node_vertical_weights(self) -> Tuple[float, float, float, float]:
        return self._normalize_relative_weights(self.utilization_node_vertical_weights)

    def normalized_utilization_node_position_weights(self) -> Tuple[float, float, float]:
        return self._normalize_relative_weights(self.utilization_node_position_weights)


@dataclass(frozen=True)
class DesignPerformance:
    concrete_volume: float
    normalized_volume: float
    weighted_normalized_volume: float
    torsion_ratio: float
    max_story_drift_permille: float
    max_column_axial_ratio: float
    max_beam_reinf_ratio: float
    utor: float
    udrift: float
    ucol: float
    ubeam: float
    boundary_score: float
    violation_severity: float
    column_violation_severity: float
    beam_violation_severity: float
    corridor_penalty: float
    drift_group_utilization: Tuple[Tuple[str, float], ...] = ()
    column_group_utilization: Tuple[Tuple[str, float], ...] = ()
    beam_group_utilization: Tuple[Tuple[str, float], ...] = ()

    @property
    def feasible(self) -> bool:
        return self.utor <= 1.0 and self.udrift <= 1.0 and self.ucol <= 1.0 and self.ubeam <= 1.0

    def engineering_indicator_vector(self) -> Tuple[float, float, float, float, float]:
        return (
            float(self.normalized_volume),
            float(self.torsion_ratio),
            float(self.max_story_drift_permille),
            float(self.max_column_axial_ratio),
            float(self.max_beam_reinf_ratio),
        )

    def utilization_vector(self) -> Tuple[float, float, float, float]:
        return (float(self.utor), float(self.udrift), float(self.ucol), float(self.ubeam))

    @staticmethod
    def _group_utilization_dict(entries: Tuple[Tuple[str, float], ...]) -> Dict[str, float]:
        return {str(key): float(value) for key, value in entries}

    def as_dict(self) -> Dict[str, object]:
        return {
            "concrete_volume": float(self.concrete_volume),
            "normalized_volume": float(self.normalized_volume),
            "weighted_normalized_volume": float(self.weighted_normalized_volume),
            "period_ratio": float(self.torsion_ratio),
            "torsion_ratio": float(self.torsion_ratio),
            "max_story_drift_permille": float(self.max_story_drift_permille),
            "max_column_axial_ratio": float(self.max_column_axial_ratio),
            "max_beam_reinf_ratio": float(self.max_beam_reinf_ratio),
            "utilization": {
                "utor": float(self.utor),
                "udrift": float(self.udrift),
                "ucol": float(self.ucol),
                "ubeam": float(self.ubeam),
            },
            "boundary_score": float(self.boundary_score),
            "violation_severity": float(self.violation_severity),
            "column_violation_severity": float(self.column_violation_severity),
            "beam_violation_severity": float(self.beam_violation_severity),
            "corridor_penalty": float(self.corridor_penalty),
            "group_utilization": {
                "drift": self._group_utilization_dict(self.drift_group_utilization),
                "column": self._group_utilization_dict(self.column_group_utilization),
                "beam": self._group_utilization_dict(self.beam_group_utilization),
            },
            "feasible": bool(self.feasible),
        }


def _member_group_key(kind: str, group_id: int, position: str) -> str:
    return f"{kind}:{group_id}:{position}"


def _response_group_key(group_id: int, position: str) -> str:
    return f"G{int(group_id)}:{position}"


def _node_pool_group_key(vertical_label: str, horizontal_label: str) -> str:
    return f"{vertical_label}:{horizontal_label}"


def _sorted_group_entries(group_values: Dict[str, float]) -> Tuple[Tuple[str, float], ...]:
    return tuple((str(key), float(group_values[key])) for key in sorted(group_values))


def _group_entry_values(entries: Tuple[Tuple[str, float], ...]) -> Tuple[float, ...] | None:
    if len(entries) == 0:
        return None
    return tuple(float(value) for _, value in entries)


def _aligned_initial_group_values(
    current_entries: Tuple[Tuple[str, float], ...],
    initial_entries: Tuple[Tuple[str, float], ...],
) -> Tuple[float, ...] | None:
    if len(current_entries) == 0:
        return None
    initial_map = {str(key): float(value) for key, value in initial_entries}
    # Keep adaptive lower-bound scaling keyed by the same node-pool group as the
    # current grouped utilization instead of collapsing back to one case-level scalar.
    return tuple(initial_map.get(str(key), float(current_value)) for key, current_value in current_entries)


def _group_entry_weights(
    entries: Tuple[Tuple[str, float], ...],
    weight_map: Dict[str, float],
) -> Tuple[float, ...] | None:
    if len(entries) == 0:
        return None
    return tuple(float(weight_map.get(str(key), 1.0)) for key, _ in entries)


def _weighted_average(values: Sequence[float], weights: Sequence[float] | None = None) -> float:
    if len(values) == 0:
        return 0.0
    if weights is None or len(weights) != len(values):
        return float(sum(float(value) for value in values) / len(values))
    total_weight = sum(float(weight) for weight in weights)
    if total_weight <= 1e-12:
        return float(sum(float(value) for value in values) / len(values))
    return float(
        sum(float(value) * float(weight) for value, weight in zip(values, weights))
        / total_weight
    )


def _adaptive_lower_bound_scale(
    lower: float,
    *,
    initial_value: float | None = None,
    adaptive_lower_bound_eta: float = 0.0,
) -> float:
    if initial_value is None or adaptive_lower_bound_eta <= 0.0:
        return 1.0
    return float(1.0 + adaptive_lower_bound_eta * max(0.0, float(lower) - float(initial_value)))


def _safe_divide(numerator: float, denominator: float) -> float:
    if abs(float(denominator)) <= 1e-12:
        return float("inf") if abs(float(numerator)) > 1e-12 else 0.0
    return float(numerator) / float(denominator)


def _column_position(i: int, j: int, max_i: int, max_j: int) -> str:
    if i in {0, max_i} and j in {0, max_j}:
        return "Corner"
    if i in {0, max_i} or j in {0, max_j}:
        return "Edge"
    return "Interior"


def _beam_position(i0: int, j0: int, i1: int, j1: int, max_i: int, max_j: int) -> str:
    if i0 != i1:
        return "Edge" if j0 in {0, max_j} else "Interior"
    return "Edge" if i0 in {0, max_i} else "Interior"


def _node_pool_group_key_for_node(
    node_index: int,
    graph: Data,
    node_face_lookup: Dict[int, NodeFaceLookup],
    max_i: int,
    max_j: int,
    max_k: int,
) -> str:
    i = int(graph.x[node_index, X_INDEX_I].item())
    j = int(graph.x[node_index, X_INDEX_J].item())
    k = int(graph.x[node_index, X_INDEX_K].item())
    horizontal_label = _column_position(i, j, max_i, max_j)
    if k == 0:
        vertical_label = NODE_POOL_VERTICAL_LABELS[0]
    else:
        lookup = node_face_lookup.get(int(node_index))
        lower_column = lookup.column_neg_z if lookup is not None else None
        vertical_label = (
            f"Group{int(lower_column.group_id)}"
            if lower_column is not None
            else f"Group{int(story_to_group_id(k, max_k))}"
        )
    return _node_pool_group_key(vertical_label, horizontal_label)


def _parse_graph_topology(graph: Data) -> Dict[str, object]:
    x = graph.x
    physical_mask = x[:, X_INDEX_I] >= 0
    max_i = int(torch.max(x[physical_mask, X_INDEX_I]).item())
    max_j = int(torch.max(x[physical_mask, X_INDEX_J]).item())
    max_k = int(torch.max(x[physical_mask, X_INDEX_K]).item())
    floor_node_indices = {
        level: torch.nonzero(physical_mask & (x[:, X_INDEX_K] == float(level)), as_tuple=False).view(-1)
        for level in range(0, max_k + 1)
    }
    pseudo_indices = {
        int(x[idx, X_INDEX_K].item()): int(idx)
        for idx in range(x.shape[0])
        if x[idx, X_INDEX_I] < 0 and x[idx, X_INDEX_J] < 0
    }

    members: Dict[Tuple[int, int], MemberRecord] = {}
    for edge_index in range(graph.edge_index.shape[1]):
        source = int(graph.edge_index[0, edge_index])
        target = int(graph.edge_index[1, edge_index])
        if not (physical_mask[source] and physical_mask[target]):
            continue

        edge_kind = tuple(float(v) for v in graph.edge_attr[edge_index, 0:2].tolist())
        if edge_kind not in {(0.0, 1.0), (1.0, 0.0)}:
            continue

        i0 = int(x[source, X_INDEX_I].item())
        j0 = int(x[source, X_INDEX_J].item())
        k0 = int(x[source, X_INDEX_K].item())
        i1 = int(x[target, X_INDEX_I].item())
        j1 = int(x[target, X_INDEX_J].item())
        k1 = int(x[target, X_INDEX_K].item())

        key = tuple(sorted((source, target)))
        if key not in members:
            if i0 == i1 and j0 == j1 and abs(k0 - k1) == 1:
                story = max(k0, k1)
                group_id = story_to_group_id(story, max_k)
                members[key] = MemberRecord(
                    kind="column",
                    group_id=group_id,
                    position=_column_position(i0, j0, max_i, max_j),
                    story=story,
                    undirected_nodes=key,
                    directed_edge_indices=(edge_index,),
                    length=float(graph.edge_attr[edge_index, 5].item()),
                )
            elif k0 == k1 and abs(i0 - i1) + abs(j0 - j1) == 1:
                story = k0
                group_id = story_to_group_id(story, max_k)
                members[key] = MemberRecord(
                    kind="beam",
                    group_id=group_id,
                    position=_beam_position(i0, j0, i1, j1, max_i, max_j),
                    story=story,
                    undirected_nodes=key,
                    directed_edge_indices=(edge_index,),
                    length=float(graph.edge_attr[edge_index, 5].item()),
                )
            else:
                continue
        else:
            existing = members[key]
            members[key] = MemberRecord(
                kind=existing.kind,
                group_id=existing.group_id,
                position=existing.position,
                story=existing.story,
                undirected_nodes=existing.undirected_nodes,
                directed_edge_indices=existing.directed_edge_indices + (edge_index,),
                length=existing.length,
            )

    return {
        "physical_mask": physical_mask,
        "max_i": max_i,
        "max_j": max_j,
        "max_k": max_k,
        "floor_node_indices": floor_node_indices,
        "pseudo_indices": pseudo_indices,
        "members": list(members.values()),
    }


def _extract_initial_sizing(graph: Data, members: List[MemberRecord]) -> Dict[str, Dict[str, int]]:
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

    for member in members:
        edge_attr = graph.edge_attr[member.directed_edge_indices[0]]
        group_name = f"Group{member.group_id}"
        if member.kind == "column":
            size_mm = int(round(float(edge_attr[2].item()) / MM_TO_M))
            sizing[group_name][f"C_G{member.group_id}_{member.position}_b"] = size_mm
            continue
        width_mm = int(round(float(edge_attr[2].item()) / MM_TO_M))
        depth_mm = int(round(float(edge_attr[3].item()) / MM_TO_M))
        sizing[group_name][f"B_G{member.group_id}_{member.position}_b"] = width_mm
        sizing[group_name][f"B_G{member.group_id}_{member.position}_h"] = depth_mm
    return sizing


def _build_member_groups(members: List[MemberRecord]) -> Dict[str, MemberGroupRecord]:
    grouped: Dict[Tuple[str, int, str], Dict[str, List[float | int]]] = {}
    for member in members:
        key = (member.kind, member.group_id, member.position)
        bucket = grouped.setdefault(
            key,
            {"edge_indices": [], "node_i": [], "node_j": [], "lengths": []},
        )
        bucket["edge_indices"].extend(member.directed_edge_indices)
        bucket["node_i"].append(member.undirected_nodes[0])
        bucket["node_j"].append(member.undirected_nodes[1])
        bucket["lengths"].append(member.length)

    member_groups: Dict[str, MemberGroupRecord] = {}
    for (kind, group_id, position), bucket in grouped.items():
        member_groups[_member_group_key(kind, group_id, position)] = MemberGroupRecord(
            kind=kind,
            group_id=group_id,
            position=position,
            edge_indices=torch.tensor(bucket["edge_indices"], dtype=torch.long),
            node_i=torch.tensor(bucket["node_i"], dtype=torch.long),
            node_j=torch.tensor(bucket["node_j"], dtype=torch.long),
            lengths=torch.tensor(bucket["lengths"], dtype=torch.float32),
        )
    return member_groups


def _build_node_face_lookup(graph: Data, members: List[MemberRecord]) -> Dict[int, NodeFaceLookup]:
    raw_lookup: Dict[int, Dict[str, MemberRecord]] = {}
    for member in members:
        node_a, node_b = member.undirected_nodes
        i_a = int(graph.x[node_a, X_INDEX_I].item())
        j_a = int(graph.x[node_a, X_INDEX_J].item())
        k_a = int(graph.x[node_a, X_INDEX_K].item())
        i_b = int(graph.x[node_b, X_INDEX_I].item())
        j_b = int(graph.x[node_b, X_INDEX_J].item())
        k_b = int(graph.x[node_b, X_INDEX_K].item())

        if member.kind == "column":
            lower_node = node_a if k_a < k_b else node_b
            upper_node = node_b if k_a < k_b else node_a
            raw_lookup.setdefault(lower_node, {})["column_pos_z"] = member
            raw_lookup.setdefault(upper_node, {})["column_neg_z"] = member
            continue

        if i_a != i_b:
            negative_x_node = node_a if i_a < i_b else node_b
            positive_x_node = node_b if i_a < i_b else node_a
            raw_lookup.setdefault(negative_x_node, {})["beam_pos_x"] = member
            raw_lookup.setdefault(positive_x_node, {})["beam_neg_x"] = member
        elif j_a != j_b:
            negative_y_node = node_a if j_a < j_b else node_b
            positive_y_node = node_b if j_a < j_b else node_a
            raw_lookup.setdefault(negative_y_node, {})["beam_pos_y"] = member
            raw_lookup.setdefault(positive_y_node, {})["beam_neg_y"] = member

    return {node_index: NodeFaceLookup(**fields) for node_index, fields in raw_lookup.items()}


def _member_section_dims_mm(member: MemberRecord, sizing: Dict[str, Dict[str, int]]) -> Tuple[int, int]:
    group_name = f"Group{member.group_id}"
    if member.kind == "column":
        size_mm = int(sizing[group_name][f"C_G{member.group_id}_{member.position}_b"])
        return size_mm, size_mm
    width_mm = int(sizing[group_name][f"B_G{member.group_id}_{member.position}_b"])
    depth_mm = int(sizing[group_name][f"B_G{member.group_id}_{member.position}_h"])
    return width_mm, depth_mm


def _member_area_m2(member: MemberRecord, sizing: Dict[str, Dict[str, int]]) -> float:
    width_mm, depth_mm = _member_section_dims_mm(member, sizing)
    return float(width_mm) * MM_TO_M * float(depth_mm) * MM_TO_M


def _member_reference_edge_index(member: MemberRecord) -> int:
    return int(member.directed_edge_indices[0])


def _member_section_dims_mm_from_graph(member: MemberRecord, graph: Data) -> Tuple[int, int]:
    edge_attr = graph.edge_attr[_member_reference_edge_index(member)]
    width_mm = int(round(float(edge_attr[2].item()) / MM_TO_M))
    depth_mm = int(round(float(edge_attr[3].item()) / MM_TO_M))
    return width_mm, depth_mm


def _member_area_m2_from_graph(member: MemberRecord, graph: Data) -> float:
    edge_attr = graph.edge_attr[_member_reference_edge_index(member)]
    return float(edge_attr[4].item())


def _member_concrete_strength_mpa(member: MemberRecord, graph: Data) -> float:
    edge_attr = graph.edge_attr[_member_reference_edge_index(member)]
    return float(edge_attr[9].item())


def _column_axial_compression_ratio(
    axial_force_kn: float,
    member: MemberRecord,
    graph: Data,
) -> float:
    area_m2 = _member_area_m2_from_graph(member, graph)
    f_c = _member_concrete_strength_mpa(member, graph)
    capacity_kn = f_c * CONCRETE_STRENGTH_MPA_TO_KN_PER_M2 * area_m2
    return _safe_divide(abs(float(axial_force_kn)), capacity_kn)


def _beam_flexural_reinforcement_ratio(
    moment_kn_m: float,
    member: MemberRecord,
    graph: Data,
    reward_config: RewardConfig,
) -> float:
    width_mm, _ = _member_section_dims_mm_from_graph(member, graph)
    single_row_centroid_mm = float(reward_config.beam_single_layer_centroid_mm)
    single_row_ratio, single_row_steel_area_mm2 = _beam_reinforcement_ratio_for_layout(
        moment_kn_m=moment_kn_m,
        member=member,
        graph=graph,
        reward_config=reward_config,
        tension_centroid_mm=single_row_centroid_mm,
    )
    single_row_capacity_mm2 = _beam_single_row_max_tension_steel_area_mm2(width_mm, reward_config)
    if single_row_steel_area_mm2 <= single_row_capacity_mm2 + 1e-9:
        return single_row_ratio

    double_row_ratio, _ = _beam_reinforcement_ratio_for_layout(
        moment_kn_m=moment_kn_m,
        member=member,
        graph=graph,
        reward_config=reward_config,
        tension_centroid_mm=float(reward_config.beam_double_layer_centroid_mm),
    )
    return double_row_ratio


def _beam_reinforcement_ratio_for_layout(
    moment_kn_m: float,
    member: MemberRecord,
    graph: Data,
    reward_config: RewardConfig,
    tension_centroid_mm: float,
) -> Tuple[float, float]:
    width_mm, depth_mm = _member_section_dims_mm_from_graph(member, graph)
    h0_mm = max(float(depth_mm) - float(tension_centroid_mm), 1.0)
    steel_area_mm2 = _beam_required_tension_steel_area_mm2(
        moment_kn_m=moment_kn_m,
        member=member,
        graph=graph,
        reward_config=reward_config,
        tension_centroid_mm=tension_centroid_mm,
    )
    reinforcement_ratio = _safe_divide(steel_area_mm2, float(width_mm) * h0_mm)
    return float(reinforcement_ratio), float(steel_area_mm2)


def _beam_required_tension_steel_area_mm2(
    moment_kn_m: float,
    member: MemberRecord,
    graph: Data,
    reward_config: RewardConfig,
    tension_centroid_mm: float,
) -> float:
    width_mm, depth_mm = _member_section_dims_mm_from_graph(member, graph)
    h0_mm = max(float(depth_mm) - float(tension_centroid_mm), 1.0)
    moment_n_mm = abs(float(moment_kn_m)) * 1_000_000.0
    if moment_n_mm <= 1e-12:
        return 0.0

    alpha_1 = float(reward_config.beam_concrete_alpha1)
    f_c = _member_concrete_strength_mpa(member, graph)
    f_y = float(reward_config.beam_rebar_yield_strength_mpa)
    section_capacity_factor = alpha_1 * f_c * float(width_mm) * h0_mm**2
    alpha_s = _safe_divide(moment_n_mm, section_capacity_factor)
    discriminant = 1.0 - 2.0 * alpha_s
    if discriminant >= 0.0:
        xi = 1.0 - math.sqrt(discriminant)
    else:
        xi = 1.0

    xi_b = _beam_relative_limit_compression_zone_height_ratio(reward_config)
    if xi <= xi_b + 1e-12:
        x_mm = xi * h0_mm
        return float(alpha_1 * f_c * float(width_mm) * x_mm / f_y)

    x_mm = xi_b * h0_mm
    concrete_moment_n_mm = alpha_1 * f_c * float(width_mm) * x_mm * (h0_mm - 0.5 * x_mm)
    compression_centroid_mm = min(float(reward_config.beam_compression_layer_centroid_mm), h0_mm - 1.0)
    compression_steel_area_mm2 = max(
        _safe_divide(moment_n_mm - concrete_moment_n_mm, f_y * max(h0_mm - compression_centroid_mm, 1.0)),
        0.0,
    )
    tension_steel_area_mm2 = (
        alpha_1 * f_c * float(width_mm) * x_mm + f_y * compression_steel_area_mm2
    ) / f_y
    return float(max(tension_steel_area_mm2, 0.0))


def _beam_relative_limit_compression_zone_height_ratio(reward_config: RewardConfig) -> float:
    return float(
        float(reward_config.beam_concrete_beta1)
        / (
            1.0
            + float(reward_config.beam_rebar_yield_strength_mpa)
            / (
                float(reward_config.beam_rebar_elastic_modulus_mpa)
                * float(reward_config.beam_concrete_epsilon_cu)
            )
        )
    )


def _beam_single_row_max_tension_steel_area_mm2(width_mm: int, reward_config: RewardConfig) -> float:
    diameter_mm = float(reward_config.beam_rebar_diameter_mm)
    bar_area_mm2 = math.pi * diameter_mm**2 / 4.0
    max_bar_count = _beam_single_row_max_bar_count(width_mm, reward_config)
    return float(max_bar_count * bar_area_mm2)


def _beam_single_row_max_bar_count(width_mm: int, reward_config: RewardConfig) -> int:
    diameter_mm = float(reward_config.beam_rebar_diameter_mm)
    clear_spacing_mm = float(reward_config.beam_rebar_clear_spacing_mm)
    side_cover_mm = max(float(reward_config.beam_single_layer_centroid_mm) - 0.5 * diameter_mm, 0.0)
    available_width_mm = max(float(width_mm) - 2.0 * side_cover_mm, diameter_mm)
    max_bar_count = math.floor((available_width_mm + clear_spacing_mm) / (diameter_mm + clear_spacing_mm))
    return max(int(max_bar_count), 1)


def _concrete_volume(members: List[MemberRecord], sizing: Dict[str, Dict[str, int]]) -> float:
    return float(sum(_member_area_m2(member, sizing) * float(member.length) for member in members))


def _relative_weight_scale(weight_map: Dict[str, float]) -> Dict[str, float]:
    if not weight_map:
        return {}
    total = sum(float(value) for value in weight_map.values())
    if total <= 0.0:
        raise ValueError("Weight map must sum to a positive value.")
    scale = float(len(weight_map)) / total
    return {str(key): float(value) * scale for key, value in weight_map.items()}


def _volume_group_weight_map(reward_config: RewardConfig) -> Dict[str, float]:
    vertical_weights = reward_config.normalized_volume_group_vertical_weights()
    column_position_weights = reward_config.normalized_volume_column_position_weights()
    # Beam weights are intentionally left on the raw scale so lowering both entries
    # reduces the volume reward for shrinking beams relative to columns.
    beam_position_weights = tuple(float(value) for value in reward_config.volume_beam_position_weights)
    raw_weights: Dict[str, float] = {}
    for group_id in range(1, 4):
        vertical_weight = float(vertical_weights[group_id - 1])
        for position, position_weight in zip(NODE_POOL_HORIZONTAL_LABELS, column_position_weights):
            raw_weights[_member_group_key("column", group_id, position)] = float(vertical_weight * position_weight)
        for position, position_weight in zip(BEAM_POSITION_LABELS, beam_position_weights):
            raw_weights[_member_group_key("beam", group_id, position)] = float(vertical_weight * position_weight)
    return _relative_weight_scale(raw_weights)


def _beam_position_shaping_limit_map(reward_config: RewardConfig) -> Dict[str, float]:
    return {
        str(position): float(limit_scale)
        for position, limit_scale in zip(BEAM_POSITION_LABELS, reward_config.beam_position_shaping_limit_scales)
    }


def _node_pool_group_weight_map(reward_config: RewardConfig) -> Dict[str, float]:
    vertical_weights = reward_config.normalized_utilization_node_vertical_weights()
    position_weights = reward_config.normalized_utilization_node_position_weights()
    raw_weights: Dict[str, float] = {}
    for vertical_label, vertical_weight in zip(NODE_POOL_VERTICAL_LABELS, vertical_weights):
        for horizontal_label, position_weight in zip(NODE_POOL_HORIZONTAL_LABELS, position_weights):
            raw_weights[_node_pool_group_key(vertical_label, horizontal_label)] = float(
                float(vertical_weight) * float(position_weight)
            )
    return _relative_weight_scale(raw_weights)


def _weighted_concrete_volume(
    members: List[MemberRecord],
    sizing: Dict[str, Dict[str, int]],
    reward_config: RewardConfig,
) -> float:
    weight_map = _volume_group_weight_map(reward_config)
    return float(
        sum(
            float(weight_map.get(_member_group_key(member.kind, member.group_id, member.position), 1.0))
            * _member_area_m2(member, sizing)
            * float(member.length)
            for member in members
        )
    )


def _grouped_worst_distance_component(
    scalar_value: float,
    corridor: Tuple[float, float],
    reward_config: RewardConfig,
    scalar_initial_value: float,
    grouped_values: Sequence[float] | None = None,
    grouped_initial_values: Sequence[float] | None = None,
    grouped_weights: Sequence[float] | None = None,
) -> float:
    lower, upper = corridor
    adaptive_lower_bound_eta = float(reward_config.adaptive_lower_bound_eta)
    worst_distance = _corridor_distance(
        float(scalar_value),
        lower,
        upper,
        initial_value=float(scalar_initial_value),
        adaptive_lower_bound_eta=adaptive_lower_bound_eta,
    )
    if grouped_values is None or len(grouped_values) == 0:
        return float(worst_distance)
    if grouped_initial_values is None or len(grouped_initial_values) != len(grouped_values):
        grouped_initial_values = tuple(float(value) for value in grouped_values)
    if grouped_weights is None or len(grouped_weights) != len(grouped_values):
        grouped_weights = tuple(1.0 for _ in grouped_values)
    grouped_distances = tuple(
        float(weight)
        * _corridor_distance(
            float(value),
            lower,
            upper,
            initial_value=float(initial_value),
            adaptive_lower_bound_eta=adaptive_lower_bound_eta,
        )
        for value, initial_value, weight in zip(grouped_values, grouped_initial_values, grouped_weights)
    )
    return float(max((worst_distance, *grouped_distances), default=0.0))


def _grouped_boundary_component(
    scalar_value: float,
    corridor: Tuple[float, float],
    reward_config: RewardConfig,
    scalar_initial_value: float,
    grouped_values: Sequence[float] | None = None,
    grouped_initial_values: Sequence[float] | None = None,
    grouped_weights: Sequence[float] | None = None,
) -> float:
    return float(
        1.0
        - _grouped_worst_distance_component(
            float(scalar_value),
            corridor,
            reward_config,
            scalar_initial_value=float(scalar_initial_value),
            grouped_values=grouped_values,
            grouped_initial_values=grouped_initial_values,
            grouped_weights=grouped_weights,
        )
    )


def _grouped_violation_component(
    scalar_value: float,
    reward_config: RewardConfig,
    grouped_values: Sequence[float] | None = None,
    grouped_weights: Sequence[float] | None = None,
) -> float:
    linear_weight = float(reward_config.violation_linear_weight)
    quadratic_weight = float(reward_config.violation_quadratic_weight)
    scalar_penalty = float(
        linear_weight * max(0.0, float(scalar_value) - 1.0)
        + quadratic_weight * max(0.0, float(scalar_value) - 1.0) ** 2
    )
    if grouped_values is None or len(grouped_values) == 0:
        return float(scalar_penalty)
    if grouped_weights is None or len(grouped_weights) != len(grouped_values):
        grouped_weights = tuple(1.0 for _ in grouped_values)
    grouped_penalties = tuple(
        float(weight)
        * (
            linear_weight * max(0.0, float(value) - 1.0)
            + quadratic_weight * max(0.0, float(value) - 1.0) ** 2
        )
        for value, weight in zip(grouped_values, grouped_weights)
    )
    return float(max((scalar_penalty, *grouped_penalties), default=0.0))


def _grouped_corridor_penalty_component(
    scalar_value: float,
    corridor: Tuple[float, float],
    reward_config: RewardConfig,
    scalar_initial_value: float,
    grouped_values: Sequence[float] | None = None,
    grouped_initial_values: Sequence[float] | None = None,
    grouped_weights: Sequence[float] | None = None,
) -> float:
    return float(
        _grouped_worst_distance_component(
            float(scalar_value),
            corridor,
            reward_config,
            scalar_initial_value=float(scalar_initial_value),
            grouped_values=grouped_values,
            grouped_initial_values=grouped_initial_values,
            grouped_weights=grouped_weights,
        )
    )


def _boundary_score(
    utor: float,
    udrift: float,
    ucol: float,
    ubeam: float,
    reward_config: RewardConfig,
    initial_utilization: Tuple[float, float, float, float] | None = None,
    grouped_utilizations: Tuple[
        Sequence[float] | None,
        Sequence[float] | None,
        Sequence[float] | None,
        Sequence[float] | None,
    ]
    | None = None,
    grouped_initial_utilizations: Tuple[
        Sequence[float] | None,
        Sequence[float] | None,
        Sequence[float] | None,
        Sequence[float] | None,
    ]
    | None = None,
    grouped_weights: Tuple[
        Sequence[float] | None,
        Sequence[float] | None,
        Sequence[float] | None,
        Sequence[float] | None,
    ]
    | None = None,
) -> float:
    weight_torsion, weight_drift, weight_column, weight_beam = reward_config.constraint_weights()
    torsion_corridor, drift_corridor, column_corridor, beam_corridor = reward_config.utilization_corridors()
    initial_utor, initial_udrift, initial_ucol, initial_ubeam = initial_utilization or (
        float(utor),
        float(udrift),
        float(ucol),
        float(ubeam),
    )
    grouped_torsion, grouped_drift, grouped_column, grouped_beam = grouped_utilizations or (None, None, None, None)
    (
        grouped_initial_torsion,
        grouped_initial_drift,
        grouped_initial_column,
        grouped_initial_beam,
    ) = grouped_initial_utilizations or (None, None, None, None)
    grouped_weight_torsion, grouped_weight_drift, grouped_weight_column, grouped_weight_beam = grouped_weights or (
        None,
        None,
        None,
        None,
    )
    return float(
        weight_torsion
        * _grouped_boundary_component(
            float(utor),
            torsion_corridor,
            reward_config,
            scalar_initial_value=float(initial_utor),
            grouped_values=grouped_torsion,
            grouped_initial_values=grouped_initial_torsion,
            grouped_weights=grouped_weight_torsion,
        )
        + weight_drift
        * _grouped_boundary_component(
            float(udrift),
            drift_corridor,
            reward_config,
            scalar_initial_value=float(initial_udrift),
            grouped_values=grouped_drift,
            grouped_initial_values=grouped_initial_drift,
            grouped_weights=grouped_weight_drift,
        )
        + weight_column
        * _grouped_boundary_component(
            float(ucol),
            column_corridor,
            reward_config,
            scalar_initial_value=float(initial_ucol),
            grouped_values=grouped_column,
            grouped_initial_values=grouped_initial_column,
            grouped_weights=grouped_weight_column,
        )
        + weight_beam
        * _grouped_boundary_component(
            float(ubeam),
            beam_corridor,
            reward_config,
            scalar_initial_value=float(initial_ubeam),
            grouped_values=grouped_beam,
            grouped_initial_values=grouped_initial_beam,
            grouped_weights=grouped_weight_beam,
        )
    )


def _violation_severity(
    utor: float,
    udrift: float,
    ucol: float,
    ubeam: float,
    reward_config: RewardConfig,
    grouped_utilizations: Tuple[
        Sequence[float] | None,
        Sequence[float] | None,
        Sequence[float] | None,
        Sequence[float] | None,
    ]
    | None = None,
    grouped_weights: Tuple[
        Sequence[float] | None,
        Sequence[float] | None,
        Sequence[float] | None,
        Sequence[float] | None,
    ]
    | None = None,
) -> float:
    weight_torsion, weight_drift, weight_column, weight_beam = reward_config.constraint_weights()
    grouped_torsion, grouped_drift, grouped_column, grouped_beam = grouped_utilizations or (None, None, None, None)
    grouped_weight_torsion, grouped_weight_drift, grouped_weight_column, grouped_weight_beam = grouped_weights or (
        None,
        None,
        None,
        None,
    )
    base_penalty = float(
        weight_torsion
        * _grouped_violation_component(
            float(utor),
            reward_config,
            grouped_values=grouped_torsion,
            grouped_weights=grouped_weight_torsion,
        )
        + weight_drift
        * _grouped_violation_component(
            float(udrift),
            reward_config,
            grouped_values=grouped_drift,
            grouped_weights=grouped_weight_drift,
        )
        + weight_column
        * _grouped_violation_component(
            float(ucol),
            reward_config,
            grouped_values=grouped_column,
            grouped_weights=grouped_weight_column,
        )
        + weight_beam
        * _grouped_violation_component(
            float(ubeam),
            reward_config,
            grouped_values=grouped_beam,
            grouped_weights=grouped_weight_beam,
        )
    )
    return float(float(reward_config.overall_violation_penalty_scale) * base_penalty)


def _column_violation_severity(
    ucol: float,
    reward_config: RewardConfig,
    grouped_utilizations: Sequence[float] | None = None,
    grouped_weights: Sequence[float] | None = None,
) -> float:
    _, _, weight_column, _ = reward_config.constraint_weights()
    column_penalty = float(
        weight_column
        * _grouped_violation_component(
            float(ucol),
            reward_config,
            grouped_values=grouped_utilizations,
            grouped_weights=grouped_weights,
        )
    )
    return float(float(reward_config.overall_violation_penalty_scale) * column_penalty)


def _beam_violation_severity(
    ubeam: float,
    reward_config: RewardConfig,
    grouped_utilizations: Sequence[float] | None = None,
    grouped_weights: Sequence[float] | None = None,
) -> float:
    _, _, _, weight_beam = reward_config.constraint_weights()
    beam_penalty = float(
        weight_beam
        * _grouped_violation_component(
            float(ubeam),
            reward_config,
            grouped_values=grouped_utilizations,
            grouped_weights=grouped_weights,
        )
    )
    return float(float(reward_config.overall_violation_penalty_scale) * beam_penalty)


def _corridor_distance(
    value: float,
    lower: float,
    upper: float,
    *,
    initial_value: float | None = None,
    adaptive_lower_bound_eta: float = 0.0,
) -> float:
    if value < lower:
        distance = float(lower - value)
        return float(
            distance
            * _adaptive_lower_bound_scale(
                lower,
                initial_value=initial_value,
                adaptive_lower_bound_eta=adaptive_lower_bound_eta,
            )
        )
    if value > upper:
        return float(value - upper)
    return 0.0


def _corridor_penalty(
    utor: float,
    udrift: float,
    ucol: float,
    ubeam: float,
    reward_config: RewardConfig,
    initial_utilization: Tuple[float, float, float, float] | None = None,
    grouped_utilizations: Tuple[
        Sequence[float] | None,
        Sequence[float] | None,
        Sequence[float] | None,
        Sequence[float] | None,
    ]
    | None = None,
    grouped_initial_utilizations: Tuple[
        Sequence[float] | None,
        Sequence[float] | None,
        Sequence[float] | None,
        Sequence[float] | None,
    ]
    | None = None,
    grouped_weights: Tuple[
        Sequence[float] | None,
        Sequence[float] | None,
        Sequence[float] | None,
        Sequence[float] | None,
    ]
    | None = None,
) -> float:
    weight_torsion, weight_drift, weight_column, weight_beam = reward_config.constraint_weights()
    torsion_corridor, drift_corridor, column_corridor, beam_corridor = reward_config.utilization_corridors()
    initial_utor, initial_udrift, initial_ucol, initial_ubeam = initial_utilization or (
        float(utor),
        float(udrift),
        float(ucol),
        float(ubeam),
    )
    grouped_torsion, grouped_drift, grouped_column, grouped_beam = grouped_utilizations or (None, None, None, None)
    (
        grouped_initial_torsion,
        grouped_initial_drift,
        grouped_initial_column,
        grouped_initial_beam,
    ) = grouped_initial_utilizations or (None, None, None, None)
    grouped_weight_torsion, grouped_weight_drift, grouped_weight_column, grouped_weight_beam = grouped_weights or (
        None,
        None,
        None,
        None,
    )
    return float(
        weight_torsion
        * _grouped_corridor_penalty_component(
            float(utor),
            torsion_corridor,
            reward_config,
            scalar_initial_value=float(initial_utor),
            grouped_values=grouped_torsion,
            grouped_initial_values=grouped_initial_torsion,
            grouped_weights=grouped_weight_torsion,
        )
        + weight_drift
        * _grouped_corridor_penalty_component(
            float(udrift),
            drift_corridor,
            reward_config,
            scalar_initial_value=float(initial_udrift),
            grouped_values=grouped_drift,
            grouped_initial_values=grouped_initial_drift,
            grouped_weights=grouped_weight_drift,
        )
        + weight_column
        * _grouped_corridor_penalty_component(
            float(ucol),
            column_corridor,
            reward_config,
            scalar_initial_value=float(initial_ucol),
            grouped_values=grouped_column,
            grouped_initial_values=grouped_initial_column,
            grouped_weights=grouped_weight_column,
        )
        + weight_beam
        * _grouped_corridor_penalty_component(
            float(ubeam),
            beam_corridor,
            reward_config,
            scalar_initial_value=float(initial_ubeam),
            grouped_values=grouped_beam,
            grouped_initial_values=grouped_initial_beam,
            grouped_weights=grouped_weight_beam,
        )
    )


def _terminal_constraint_utilization_map(
    performance: DesignPerformance,
    reward_config: RewardConfig,
) -> Dict[str, float]:
    scale = float(reward_config.constraint_limit_scale)
    return {
        "torsion": _safe_divide(float(performance.utor), scale),
        "drift": _safe_divide(float(performance.udrift), scale),
        "column": _safe_divide(float(performance.ucol), scale),
        "beam": _safe_divide(float(performance.ubeam), scale),
    }


def _terminal_max_constraint_utilization(
    performance: DesignPerformance,
    reward_config: RewardConfig,
) -> float:
    return float(max(_terminal_constraint_utilization_map(performance, reward_config).values(), default=0.0))


def _period_ratio_excess(period_ratio: float, period_ratio_target: float) -> float:
    target = float(period_ratio_target)
    if target <= 0.0:
        raise ValueError("period_ratio_target must be > 0.")
    return float(max(0.0, float(period_ratio) / target - 1.0))


def _period_ratio_in_band_score(period_ratio: float, period_ratio_target: float) -> float:
    return 1.0 if float(period_ratio) <= float(period_ratio_target) else 0.0


def _member_group_edge_attr(member_group: MemberGroupRecord, sizing: Dict[str, Dict[str, int]]) -> torch.Tensor:
    group_name = f"Group{member_group.group_id}"
    material = GROUP_STRENGTH[member_group.group_id]
    if member_group.kind == "column":
        size_mm = sizing[group_name][f"C_G{member_group.group_id}_{member_group.position}_b"]
        width = size_mm * MM_TO_M
        depth = size_mm * MM_TO_M
        chi_beam, chi_col = 0.0, 1.0
        i3_factor = 1.0
    else:
        width_mm = sizing[group_name][f"B_G{member_group.group_id}_{member_group.position}_b"]
        depth_mm = sizing[group_name][f"B_G{member_group.group_id}_{member_group.position}_h"]
        width = width_mm * MM_TO_M
        depth = depth_mm * MM_TO_M
        chi_beam, chi_col = 1.0, 0.0
        i3_factor = 1.5 if member_group.position == "Edge" else 2.0

    area = width * depth
    ix = width * depth**3 / 12.0
    iy = depth * width**3 / 12.0
    return torch.tensor(
        [
            chi_beam,
            chi_col,
            width,
            depth,
            area,
            0.0,
            material["E"],
            ix,
            iy,
            material["f_c"],
            material["ftd"],
            i3_factor,
        ],
        dtype=torch.float32,
    )


def _apply_sizing_to_graph(
    template_graph: Data,
    template_x: torch.Tensor,
    template_edge_attr: torch.Tensor,
    physical_mask: torch.Tensor,
    floor_node_indices: Dict[int, torch.Tensor],
    pseudo_indices: Dict[int, int],
    member_groups: Dict[str, MemberGroupRecord],
    sizing: Dict[str, Dict[str, int]],
) -> Data:
    x = template_x.clone()
    edge_attr = template_edge_attr.clone()

    x[physical_mask, X_INDEX_M_SW_COL] = 0.0
    x[physical_mask, X_INDEX_M_SW_BEAM] = 0.0

    for member_group in member_groups.values():
        edge_template = _member_group_edge_attr(member_group, sizing)
        edge_values = edge_template.repeat(member_group.edge_indices.numel(), 1)
        edge_values[:, 5] = edge_attr[member_group.edge_indices, 5]
        edge_attr[member_group.edge_indices] = edge_values

        area = float(edge_template[4].item())
        half_masses = member_group.lengths * (0.5 * CONCRETE_UNIT_WEIGHT * area / GRAVITY_ACCEL)
        if member_group.kind == "column":
            x[:, X_INDEX_M_SW_COL].index_add_(0, member_group.node_i, half_masses)
            x[:, X_INDEX_M_SW_COL].index_add_(0, member_group.node_j, half_masses)
        else:
            x[:, X_INDEX_M_SW_BEAM].index_add_(0, member_group.node_i, half_masses)
            x[:, X_INDEX_M_SW_BEAM].index_add_(0, member_group.node_j, half_masses)

    x[physical_mask, X_INDEX_M_TOTAL] = torch.sum(x[physical_mask, X_INDEX_M_SW_COL:X_INDEX_M_TOTAL], dim=1)

    for level, pseudo_index in pseudo_indices.items():
        floor_indices = floor_node_indices[level]
        x[pseudo_index, X_INDEX_M_TOTAL] = torch.sum(x[floor_indices, X_INDEX_M_TOTAL])

    return Data(x=x, edge_index=template_graph.edge_index, edge_attr=edge_attr)


def _member_prediction_tensor(prediction_y: torch.Tensor, member: MemberRecord) -> torch.Tensor:
    member_indices = torch.as_tensor(member.directed_edge_indices, dtype=torch.long, device=prediction_y.device)
    return prediction_y.index_select(0, member_indices)


def _member_prediction_summary(prediction_y: torch.Tensor, member: MemberRecord) -> tuple[float, float, float, float]:
    member_y = torch.abs(_member_prediction_tensor(prediction_y, member))
    max_story_drift_x = float(
        member_y[:, [EDGE_Y_INDEX_I_STORY_DRIFT_X, EDGE_Y_INDEX_J_STORY_DRIFT_X]].max().item()
    )
    max_story_drift_y = float(
        member_y[:, [EDGE_Y_INDEX_I_STORY_DRIFT_Y, EDGE_Y_INDEX_J_STORY_DRIFT_Y]].max().item()
    )
    period_ratio = float(member_y[:, EDGE_Y_INDEX_PERIOD_RATIO].mean().item())
    end_response = float(
        member_y[:, [EDGE_Y_INDEX_I_END_RESPONSE, EDGE_Y_INDEX_J_END_RESPONSE]].max().item()
    )
    return max_story_drift_x, max_story_drift_y, period_ratio, end_response


def _mean_or_zero(values: Sequence[float]) -> float:
    if len(values) == 0:
        return 0.0
    return float(sum(float(value) for value in values) / float(len(values)))


def _top_k_mean_or_zero(values: Sequence[float], k: int = 2) -> float:
    if len(values) == 0:
        return 0.0
    count = max(int(k), 1)
    top_values = sorted((float(value) for value in values), reverse=True)[:count]
    return _mean_or_zero(top_values)


def summarize_prediction(prediction: SurrogatePrediction) -> Dict[str, object]:
    y = torch.abs(prediction.y)
    if y.numel() == 0:
        return {
            "layer_num": int(prediction.layer_num),
            "period_ratio_torsion_to_max_trans": 0.0,
            "max_story_drift": [0.0, 0.0],
            "max_end_response": 0.0,
        }
    return {
        "layer_num": int(prediction.layer_num),
        "period_ratio_torsion_to_max_trans": float(torch.mean(y[:, EDGE_Y_INDEX_PERIOD_RATIO]).item()),
        "max_story_drift": [
            float(torch.max(y[:, [EDGE_Y_INDEX_I_STORY_DRIFT_X, EDGE_Y_INDEX_J_STORY_DRIFT_X]]).item()),
            float(torch.max(y[:, [EDGE_Y_INDEX_I_STORY_DRIFT_Y, EDGE_Y_INDEX_J_STORY_DRIFT_Y]]).item()),
        ],
        "max_end_response": float(
            torch.max(y[:, [EDGE_Y_INDEX_I_END_RESPONSE, EDGE_Y_INDEX_J_END_RESPONSE]]).item()
        ),
    }


class StructGNNSizeOptimizationEnv:
    def __init__(
        self,
        surrogate: StructGNNSurrogate | None = None,
        case_id: int = 0,
        max_steps: int = 5,
        reward_config: RewardConfig | None = None,
        reference_concrete_volume: float | None = None,
        initial_sizing_mode: str = "random_feasible",
        reference_initial_sizing: Dict[str, Dict[str, int]] | None = None,
    ) -> None:
        self.surrogate = surrogate or StructGNNSurrogate()
        self.case_id = int(case_id)
        self.max_steps = int(max_steps)
        self.reward_config = reward_config or RewardConfig()
        self.initial_sizing_mode = str(initial_sizing_mode).strip().lower()
        if self.initial_sizing_mode not in {"reference", "random_feasible"}:
            raise ValueError("initial_sizing_mode must be one of {'reference', 'random_feasible'}.")

        self.template_graph = self.surrogate.load_case_graph(self.case_id)
        self.template_x = self.template_graph.x.clone()
        self.template_edge_attr = self.template_graph.edge_attr.clone()
        metadata = _parse_graph_topology(self.template_graph)
        self.physical_mask = metadata["physical_mask"]
        self.max_i = int(metadata["max_i"])
        self.max_j = int(metadata["max_j"])
        self.max_k = int(metadata["max_k"])
        self.floor_node_indices = metadata["floor_node_indices"]
        self.pseudo_indices = metadata["pseudo_indices"]
        self.members = metadata["members"]
        self.member_groups = _build_member_groups(self.members)
        self.node_face_lookup = _build_node_face_lookup(self.template_graph, self.members)
        self.reference_initial_sizing = (
            coerce_sizing_dict(reference_initial_sizing, require_positive=True)
            if reference_initial_sizing is not None
            else _extract_initial_sizing(self.template_graph, self.members)
        )
        self.initial_sizing = copy.deepcopy(self.reference_initial_sizing)
        self.initial_action_indices: tuple[int, ...] | None = None
        initial_volume = _concrete_volume(self.members, self.reference_initial_sizing)
        self.reference_concrete_volume = (
            float(reference_concrete_volume) if reference_concrete_volume is not None else initial_volume
        )
        if self.reference_concrete_volume <= 0.0:
            raise ValueError("reference_concrete_volume must be > 0.")
        self.reference_weighted_concrete_volume = _weighted_concrete_volume(
            self.members,
            self.reference_initial_sizing,
            self.reward_config,
        )
        if self.reference_weighted_concrete_volume <= 0.0:
            raise ValueError("reference_weighted_concrete_volume must be > 0.")

        self.current_graph = Data(
            x=self.template_x.clone(),
            edge_index=self.template_graph.edge_index,
            edge_attr=self.template_edge_attr.clone(),
        )
        self.current_sizing = copy.deepcopy(self.initial_sizing)
        self.initial_performance: DesignPerformance | None = None
        self.last_prediction: SurrogatePrediction | None = None
        self.last_performance: DesignPerformance | None = None
        self.step_count = 0
        self.rng = np.random.default_rng()

    def sample_random_action(self) -> np.ndarray:
        return self.rng.uniform(-1.0, 1.0, size=(ACTION_DIM,)).astype(np.float32)

    def _resolve_initial_sizing_for_reset(self) -> tuple[Dict[str, Dict[str, int]], tuple[int, ...] | None]:
        if self.initial_sizing_mode == "reference":
            return copy.deepcopy(self.reference_initial_sizing), None
        sizing, action_indices = sample_random_discrete_sizing(self.rng, respect_constraints=True)
        return sizing, action_indices

    def _evaluate_performance(
        self,
        sizing: Dict[str, Dict[str, int]],
        prediction: SurrogatePrediction,
    ) -> DesignPerformance:
        y = prediction.y
        concrete_volume = _concrete_volume(self.members, sizing)
        normalized_volume = _safe_divide(concrete_volume, self.reference_concrete_volume)
        weighted_normalized_volume = _safe_divide(
            _weighted_concrete_volume(self.members, sizing, self.reward_config),
            self.reference_weighted_concrete_volume,
        )
        torsion_ratio_values: list[float] = []
        story_drift_permille_values: list[float] = []
        torsion_ratio = 0.0
        max_story_drift_permille = 0.0
        max_column_axial_ratio = 0.0
        max_beam_reinf_ratio = 0.0
        grouped_member_response_stats: Dict[str, Dict[str, object]] = {}
        drift_group_utilization_map: Dict[str, float] = {}
        column_group_utilization_values: Dict[str, list[float]] = {}
        beam_group_utilization_values: Dict[str, list[float]] = {}
        column_group_utilization_map: Dict[str, float] = {}
        beam_group_utilization_map: Dict[str, float] = {}
        member_group_weight_map = _volume_group_weight_map(self.reward_config)

        for member in self.members:
            member_group_key = _member_group_key(member.kind, member.group_id, member.position)
            member_drift_x, member_drift_y, member_period_ratio, member_end_response = _member_prediction_summary(y, member)
            member_story_drift = max(member_drift_x, member_drift_y)
            group_bucket = grouped_member_response_stats.setdefault(
                member_group_key,
                {
                    "member": member,
                    "story_drifts": [],
                },
            )
            story_drifts = group_bucket.setdefault("story_drifts", [])
            if isinstance(story_drifts, list):
                story_drifts.append(float(member_story_drift))

            torsion_ratio_values.append(float(member_period_ratio))
            story_drift_permille_values.append(float(member_story_drift))

            if member.kind == "column":
                member_column_ratio = _column_axial_compression_ratio(
                    member_end_response,
                    member,
                    self.current_graph,
                )
                max_column_axial_ratio = max(max_column_axial_ratio, member_column_ratio)
                column_group_utilization_values.setdefault(member_group_key, []).append(
                    _safe_divide(member_column_ratio, COLUMN_AXIAL_COMPRESSION_LIMIT)
                )
                continue

            member_beam_ratio = _beam_flexural_reinforcement_ratio(
                member_end_response,
                member,
                self.current_graph,
                self.reward_config,
            )
            max_beam_reinf_ratio = max(max_beam_reinf_ratio, member_beam_ratio)
            beam_group_utilization_values.setdefault(member_group_key, []).append(
                _safe_divide(member_beam_ratio, BEAM_REINFORCEMENT_LIMIT)
            )

        for member_group_key, group_bucket in grouped_member_response_stats.items():
            representative_member = group_bucket.get("member")
            if representative_member is None:
                continue
            average_story_drift = _mean_or_zero(group_bucket.get("story_drifts", ()))
            drift_group_utilization_map[member_group_key] = _safe_divide(average_story_drift, DRIFT_LIMIT_PERMILLE)

        # Column and beam group utilization use the mean of the two worst member
        # utilizations so one noisy edge does not define the whole group.
        column_group_utilization_map = {
            str(key): _top_k_mean_or_zero(values, k=2) for key, values in column_group_utilization_values.items()
        }
        beam_group_utilization_map = {
            str(key): _top_k_mean_or_zero(values, k=2) for key, values in beam_group_utilization_values.items()
        }

        # The edge surrogate emits torsion as a graph-level target repeated on edges.
        # Use mean member-level aggregation for torsion and drift utilization so
        # isolated edge prediction noise does not dominate the scalar feasibility signal.
        torsion_ratio = _mean_or_zero(torsion_ratio_values)
        max_story_drift_permille = _mean_or_zero(story_drift_permille_values)

        utor = _safe_divide(torsion_ratio, TORSION_RATIO_LIMIT)
        udrift = _safe_divide(max_story_drift_permille, DRIFT_LIMIT_PERMILLE)
        ucol = float(max(column_group_utilization_map.values(), default=0.0))
        ubeam = float(max(beam_group_utilization_map.values(), default=0.0))
        drift_group_entries = _sorted_group_entries(drift_group_utilization_map)
        column_group_entries = _sorted_group_entries(column_group_utilization_map)
        beam_group_entries = _sorted_group_entries(beam_group_utilization_map)
        limit_scale = float(self.reward_config.constraint_limit_scale)
        beam_position_limit_scales = _beam_position_shaping_limit_map(self.reward_config)
        reward_utor = _safe_divide(float(utor), limit_scale)
        reward_udrift = _safe_divide(float(udrift), limit_scale)
        reward_ucol = _safe_divide(float(ucol), limit_scale)
        reward_ubeam = _safe_divide(float(ubeam), limit_scale)
        reward_drift_group_entries = tuple((str(key), float(value) / limit_scale) for key, value in drift_group_entries)
        reward_column_group_entries = tuple((str(key), float(value) / limit_scale) for key, value in column_group_entries)
        reward_beam_group_entries = tuple(
            (
                str(key),
                float(value)
                / float(beam_position_limit_scales.get(str(key).rsplit(":", 1)[-1], limit_scale)),
            )
            for key, value in beam_group_entries
        )
        initial_utilization = (
            self.initial_performance.utilization_vector()
            if self.initial_performance is not None
            else (float(utor), float(udrift), float(ucol), float(ubeam))
        )
        reward_initial_utilization = tuple(float(value) / limit_scale for value in initial_utilization)
        initial_drift_group_entries = (
            self.initial_performance.drift_group_utilization
            if self.initial_performance is not None
            else drift_group_entries
        )
        reward_initial_drift_group_entries = tuple(
            (str(key), float(value) / limit_scale) for key, value in initial_drift_group_entries
        )
        initial_column_group_entries = (
            self.initial_performance.column_group_utilization
            if self.initial_performance is not None
            else column_group_entries
        )
        reward_initial_column_group_entries = tuple(
            (str(key), float(value) / limit_scale) for key, value in initial_column_group_entries
        )
        initial_beam_group_entries = (
            self.initial_performance.beam_group_utilization
            if self.initial_performance is not None
            else beam_group_entries
        )
        reward_initial_beam_group_entries = tuple(
            (
                str(key),
                float(value)
                / float(beam_position_limit_scales.get(str(key).rsplit(":", 1)[-1], limit_scale)),
            )
            for key, value in initial_beam_group_entries
        )
        grouped_utilizations = (
            None,
            _group_entry_values(reward_drift_group_entries),
            _group_entry_values(reward_column_group_entries),
            _group_entry_values(reward_beam_group_entries),
        )
        grouped_utilization_weights = (
            None,
            _group_entry_weights(drift_group_entries, member_group_weight_map),
            _group_entry_weights(column_group_entries, member_group_weight_map),
            _group_entry_weights(beam_group_entries, member_group_weight_map),
        )
        grouped_initial_utilizations = (
            None,
            _group_entry_values(reward_initial_drift_group_entries),
            _group_entry_values(reward_initial_column_group_entries),
            _group_entry_values(reward_initial_beam_group_entries),
        )
        boundary_score = _boundary_score(
            reward_utor,
            reward_udrift,
            reward_ucol,
            reward_ubeam,
            self.reward_config,
            initial_utilization=reward_initial_utilization,
            grouped_utilizations=grouped_utilizations,
            grouped_initial_utilizations=grouped_initial_utilizations,
            grouped_weights=grouped_utilization_weights,
        )
        violation_severity = _violation_severity(
            reward_utor,
            reward_udrift,
            reward_ucol,
            reward_ubeam,
            self.reward_config,
            grouped_utilizations=grouped_utilizations,
            grouped_weights=grouped_utilization_weights,
        )
        column_violation_severity = _column_violation_severity(
            reward_ucol,
            self.reward_config,
            grouped_utilizations=grouped_utilizations[2],
            grouped_weights=grouped_utilization_weights[2],
        )
        beam_violation_severity = _beam_violation_severity(
            reward_ubeam,
            self.reward_config,
            grouped_utilizations=grouped_utilizations[3],
            grouped_weights=grouped_utilization_weights[3],
        )
        corridor_penalty = _corridor_penalty(
            reward_utor,
            reward_udrift,
            reward_ucol,
            reward_ubeam,
            self.reward_config,
            initial_utilization=reward_initial_utilization,
            grouped_utilizations=grouped_utilizations,
            grouped_initial_utilizations=grouped_initial_utilizations,
            grouped_weights=grouped_utilization_weights,
        )
        return DesignPerformance(
            concrete_volume=float(concrete_volume),
            normalized_volume=float(normalized_volume),
            weighted_normalized_volume=float(weighted_normalized_volume),
            torsion_ratio=float(torsion_ratio),
            max_story_drift_permille=float(max_story_drift_permille),
            max_column_axial_ratio=float(max_column_axial_ratio),
            max_beam_reinf_ratio=float(max_beam_reinf_ratio),
            utor=float(utor),
            udrift=float(udrift),
            ucol=float(ucol),
            ubeam=float(ubeam),
            boundary_score=float(boundary_score),
            violation_severity=float(violation_severity),
            column_violation_severity=float(column_violation_severity),
            beam_violation_severity=float(beam_violation_severity),
            corridor_penalty=float(corridor_penalty),
            drift_group_utilization=drift_group_entries,
            column_group_utilization=column_group_entries,
            beam_group_utilization=beam_group_entries,
        )

    def _period_ratio_shaping_terms(self, previous: DesignPerformance, current: DesignPerformance) -> Dict[str, float]:
        target = float(self.reward_config.period_ratio_target)
        previous_excess = _period_ratio_excess(previous.torsion_ratio, target)
        current_excess = _period_ratio_excess(current.torsion_ratio, target)
        delta_reward = float(self.reward_config.shaping_period_ratio_weight) * (previous_excess - current_excess)
        excess_penalty = float(self.reward_config.shaping_period_ratio_excess_weight) * current_excess
        in_band_bonus = (
            float(self.reward_config.shaping_period_ratio_bonus_weight)
            * _period_ratio_in_band_score(current.torsion_ratio, target)
        )
        return {
            "period_ratio_target": target,
            "previous_period_ratio_excess": float(previous_excess),
            "current_period_ratio_excess": float(current_excess),
            "period_ratio_delta_reward": float(delta_reward),
            "period_ratio_excess_penalty": float(excess_penalty),
            "period_ratio_in_band_bonus": float(in_band_bonus),
        }

    def _shaping_reward(self, previous: DesignPerformance, current: DesignPerformance) -> float:
        period_terms = self._period_ratio_shaping_terms(previous, current)
        return float(
            float(self.reward_config.shaping_volume_weight)
            * (previous.weighted_normalized_volume - current.weighted_normalized_volume)
            + float(self.reward_config.shaping_boundary_weight) * (current.boundary_score - previous.boundary_score)
            + float(self.reward_config.shaping_violation_weight)
            * (previous.violation_severity - current.violation_severity)
            - float(self.reward_config.shaping_absolute_violation_weight) * current.violation_severity
            + float(self.reward_config.shaping_column_violation_weight)
            * (previous.column_violation_severity - current.column_violation_severity)
            + float(self.reward_config.shaping_beam_violation_weight)
            * (previous.beam_violation_severity - current.beam_violation_severity)
            + period_terms["period_ratio_delta_reward"]
            - period_terms["period_ratio_excess_penalty"]
            + period_terms["period_ratio_in_band_bonus"]
        )

    def _terminal_reward(self, performance: DesignPerformance) -> float:
        terminal_excess = max(0.0, _terminal_max_constraint_utilization(performance, self.reward_config) - 1.0)
        if performance.feasible:
            return float(
                self.reward_config.terminal_bonus_mu * (1.0 - performance.normalized_volume)
                - self.reward_config.terminal_corridor_penalty_weight * terminal_excess
            )
        return float(
            -self.reward_config.terminal_penalty_nu * (1.0 + terminal_excess)
            - self.reward_config.terminal_violation_penalty_weight * performance.violation_severity
            - self.reward_config.terminal_column_violation_penalty_weight
            * performance.column_violation_severity
            - self.reward_config.terminal_beam_violation_penalty_weight * performance.beam_violation_severity
        )

    def _engineering_indicator_tensor(self) -> torch.Tensor:
        if self.last_performance is None:
            raise RuntimeError("Engineering indicators are not available before reset().")
        return torch.tensor(
            self.last_performance.engineering_indicator_vector(),
            dtype=self.current_graph.x.dtype,
        )

    def build_graph_with_features(self) -> Data:
        if self.last_prediction is None or self.last_performance is None:
            raise RuntimeError("Observation graph is not available before reset().")

        observation = copy.deepcopy(self.current_graph)
        indicator_tensor = self._engineering_indicator_tensor()
        repeated_indicators = indicator_tensor.view(1, -1).repeat(observation.x.shape[0], 1)
        observation.rl_x = torch.cat([observation.x, repeated_indicators], dim=1)
        observation.engineering_indicators = indicator_tensor.clone()
        observation.reward_utilization = torch.tensor(
            self.last_performance.utilization_vector(),
            dtype=observation.x.dtype,
        )
        observation.reward_boundary_score = torch.tensor(
            [self.last_performance.boundary_score],
            dtype=observation.x.dtype,
        )
        observation.reward_violation_severity = torch.tensor(
            [self.last_performance.violation_severity],
            dtype=observation.x.dtype,
        )
        observation.pred_y = self.last_prediction.y.clone()
        observation.pred_y_normalized = self.last_prediction.y_normalized.clone()
        return observation

    def _make_observation(self) -> Data:
        return self.build_graph_with_features()

    def reset(self, seed: int | None = None) -> Tuple[Data, Dict[str, object]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.step_count = 0
        self.initial_sizing, self.initial_action_indices = self._resolve_initial_sizing_for_reset()
        self.current_sizing = copy.deepcopy(self.initial_sizing)
        self.current_graph = _apply_sizing_to_graph(
            template_graph=self.template_graph,
            template_x=self.template_x,
            template_edge_attr=self.template_edge_attr,
            physical_mask=self.physical_mask,
            floor_node_indices=self.floor_node_indices,
            pseudo_indices=self.pseudo_indices,
            member_groups=self.member_groups,
            sizing=self.current_sizing,
        )
        self.last_prediction = self.surrogate.predict(self.current_graph)
        self.last_performance = self._evaluate_performance(self.current_sizing, self.last_prediction)
        self.initial_performance = self.last_performance
        observation = self._make_observation()
        return observation, {
            "case_id": self.case_id,
            "sizing": copy.deepcopy(self.current_sizing),
            "prediction_summary": summarize_prediction(self.last_prediction),
            "performance": self.last_performance.as_dict(),
            "reward_config": self.reward_config.as_dict(),
            "initial_sizing_mode": self.initial_sizing_mode,
            "initial_action_indices": (
                [int(action_index) for action_index in self.initial_action_indices]
                if self.initial_action_indices is not None
                else None
            ),
            "graph_feature_dim": int(observation.rl_x.shape[1]),
        }

    def step(self, action: Sequence[float]) -> Tuple[Data, float, bool, bool, Dict[str, object]]:
        if len(action) != ACTION_DIM:
            raise ValueError(f"Expected action dimension {ACTION_DIM}, got {len(action)}.")
        if self.last_prediction is None or self.last_performance is None:
            raise RuntimeError("reset() must be called before step().")

        previous_performance = self.last_performance
        self.step_count += 1
        self.current_sizing = sizing_from_continuous_action(action)
        self.current_graph = _apply_sizing_to_graph(
            template_graph=self.template_graph,
            template_x=self.template_x,
            template_edge_attr=self.template_edge_attr,
            physical_mask=self.physical_mask,
            floor_node_indices=self.floor_node_indices,
            pseudo_indices=self.pseudo_indices,
            member_groups=self.member_groups,
            sizing=self.current_sizing,
        )
        self.last_prediction = self.surrogate.predict(self.current_graph)
        self.last_performance = self._evaluate_performance(self.current_sizing, self.last_prediction)

        shaping_reward = self._shaping_reward(previous_performance, self.last_performance)
        period_ratio_terms = self._period_ratio_shaping_terms(previous_performance, self.last_performance)
        terminated = self.step_count >= self.max_steps
        terminal_reward = self._terminal_reward(self.last_performance) if terminated else 0.0
        absolute_violation_penalty = (
            float(self.reward_config.shaping_absolute_violation_weight) * self.last_performance.violation_severity
        )
        terminal_violation_penalty = (
            float(self.reward_config.terminal_violation_penalty_weight) * self.last_performance.violation_severity
            if terminated and not self.last_performance.feasible
            else 0.0
        )
        beam_violation_delta_reward = float(self.reward_config.shaping_beam_violation_weight) * (
            previous_performance.beam_violation_severity - self.last_performance.beam_violation_severity
        )
        column_violation_delta_reward = float(self.reward_config.shaping_column_violation_weight) * (
            previous_performance.column_violation_severity - self.last_performance.column_violation_severity
        )
        terminal_column_violation_penalty = (
            float(self.reward_config.terminal_column_violation_penalty_weight)
            * self.last_performance.column_violation_severity
            if terminated and not self.last_performance.feasible
            else 0.0
        )
        terminal_beam_violation_penalty = (
            float(self.reward_config.terminal_beam_violation_penalty_weight)
            * self.last_performance.beam_violation_severity
            if terminated and not self.last_performance.feasible
            else 0.0
        )
        terminal_constraint_utilization = _terminal_constraint_utilization_map(self.last_performance, self.reward_config)
        reward = float(shaping_reward + terminal_reward)
        observation = self._make_observation()
        info = {
            "case_id": self.case_id,
            "step_count": self.step_count,
            "sizing": copy.deepcopy(self.current_sizing),
            "prediction_summary": summarize_prediction(self.last_prediction),
            "performance": self.last_performance.as_dict(),
            "reward": {
                "shaping_reward": float(shaping_reward),
                "absolute_violation_penalty": float(absolute_violation_penalty),
                "column_violation_delta_reward": float(column_violation_delta_reward),
                "beam_violation_delta_reward": float(beam_violation_delta_reward),
                "terminal_reward": float(terminal_reward),
                "terminal_violation_penalty": float(terminal_violation_penalty),
                "terminal_column_violation_penalty": float(terminal_column_violation_penalty),
                "terminal_beam_violation_penalty": float(terminal_beam_violation_penalty),
                "terminal_constraint_utilization": {
                    str(key): float(value) for key, value in terminal_constraint_utilization.items()
                },
                "terminal_max_constraint_utilization": float(max(terminal_constraint_utilization.values(), default=0.0)),
                "period_ratio_target": float(period_ratio_terms["period_ratio_target"]),
                "previous_period_ratio_excess": float(period_ratio_terms["previous_period_ratio_excess"]),
                "current_period_ratio_excess": float(period_ratio_terms["current_period_ratio_excess"]),
                "period_ratio_delta_reward": float(period_ratio_terms["period_ratio_delta_reward"]),
                "period_ratio_excess_penalty": float(period_ratio_terms["period_ratio_excess_penalty"]),
                "period_ratio_in_band_bonus": float(period_ratio_terms["period_ratio_in_band_bonus"]),
                "total_reward": float(reward),
            },
            "graph_feature_dim": int(observation.rl_x.shape[1]),
        }
        return observation, reward, terminated, False, info
