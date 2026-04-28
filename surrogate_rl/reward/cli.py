from __future__ import annotations

import argparse

from .config import RewardConfig


def add_reward_config_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    default_reward_config = RewardConfig()
    parser.add_argument(
        "--terminal-bonus-mu",
        type=float,
        default=default_reward_config.terminal_bonus_mu,
        help="Feasible terminal bonus coefficient for lighter final designs; lower values weaken the pull toward smaller volume.",
    )
    parser.add_argument(
        "--terminal-penalty-nu",
        type=float,
        default=default_reward_config.terminal_penalty_nu,
        help="Infeasible terminal penalty coefficient.",
    )
    parser.add_argument(
        "--constraint-weight-torsion",
        type=float,
        default=default_reward_config.constraint_weight_torsion,
        help="Raw coefficient for the global torsion metric in shaping and terminal aggregation.",
    )
    parser.add_argument(
        "--constraint-weight-drift",
        type=float,
        default=default_reward_config.constraint_weight_drift,
        help="Raw coefficient for the global drift metric and its grouped node-pool refinements.",
    )
    parser.add_argument(
        "--constraint-weight-column",
        type=float,
        default=default_reward_config.constraint_weight_column,
        help="Raw coefficient for grouped column responses.",
    )
    parser.add_argument(
        "--constraint-weight-beam",
        type=float,
        default=default_reward_config.constraint_weight_beam,
        help="Raw coefficient for grouped beam responses.",
    )
    parser.add_argument(
        "--shaping-volume-weight",
        type=float,
        default=default_reward_config.shaping_volume_weight,
        help="Weight on the telescoping weighted-volume reduction term; lower values weaken the per-step reward for shrinking volume.",
    )
    parser.add_argument(
        "--shaping-boundary-weight",
        type=float,
        default=default_reward_config.shaping_boundary_weight,
        help="Weight on the conservative grouped utilization corridor shaping term, including global values and group-adaptive lower-bound pressure.",
    )
    parser.add_argument(
        "--shaping-violation-weight",
        type=float,
        default=default_reward_config.shaping_violation_weight,
        help="Weight on the conservative grouped violation-severity reduction term.",
    )
    parser.add_argument(
        "--shaping-absolute-violation-weight",
        type=float,
        default=default_reward_config.shaping_absolute_violation_weight,
        help="Optional per-step penalty on the current absolute violation severity.",
    )
    parser.add_argument(
        "--shaping-column-violation-weight",
        type=float,
        default=default_reward_config.shaping_column_violation_weight,
        help="Extra column-only dense reward for reducing grouped ucol violation severity.",
    )
    parser.add_argument(
        "--shaping-beam-violation-weight",
        type=float,
        default=default_reward_config.shaping_beam_violation_weight,
        help="Extra beam-only dense reward for reducing grouped ubeam violation severity.",
    )
    parser.add_argument(
        "--period-ratio-target",
        type=float,
        default=default_reward_config.period_ratio_target,
        help="Independent period-ratio shaping target. Values above this upper bound receive dense one-sided shaping pressure.",
    )
    parser.add_argument(
        "--shaping-period-ratio-weight",
        type=float,
        default=default_reward_config.shaping_period_ratio_weight,
        help="Weight on the dense reward for reducing period-ratio excess relative to --period-ratio-target.",
    )
    parser.add_argument(
        "--shaping-period-ratio-excess-weight",
        type=float,
        default=default_reward_config.shaping_period_ratio_excess_weight,
        help="Per-step penalty on current period-ratio excess relative to --period-ratio-target.",
    )
    parser.add_argument(
        "--shaping-period-ratio-bonus-weight",
        type=float,
        default=default_reward_config.shaping_period_ratio_bonus_weight,
        help="Optional per-step bonus when the current period ratio is at or below --period-ratio-target.",
    )
    parser.add_argument(
        "--adaptive-lower-bound-eta",
        type=float,
        default=default_reward_config.adaptive_lower_bound_eta,
        help="Amplify lower-corridor pressure using each grouped node-pool's initial utilization slack.",
    )
    parser.add_argument(
        "--violation-linear-weight",
        type=float,
        default=default_reward_config.violation_linear_weight,
        help="Linear coefficient for grouped u>1 violation severity.",
    )
    parser.add_argument(
        "--violation-quadratic-weight",
        type=float,
        default=default_reward_config.violation_quadratic_weight,
        help="Quadratic coefficient for grouped u>1 violation severity.",
    )
    parser.add_argument(
        "--terminal-corridor-penalty-weight",
        type=float,
        default=default_reward_config.terminal_corridor_penalty_weight,
        help="Terminal penalty weight on the worst-case constraint ratio beyond the scaled hard limit.",
    )
    parser.add_argument(
        "--terminal-violation-penalty-weight",
        type=float,
        default=default_reward_config.terminal_violation_penalty_weight,
        help="Optional extra infeasible-terminal penalty on absolute violation severity.",
    )
    parser.add_argument(
        "--terminal-column-violation-penalty-weight",
        type=float,
        default=default_reward_config.terminal_column_violation_penalty_weight,
        help="Extra infeasible-terminal penalty on grouped ucol violation severity.",
    )
    parser.add_argument(
        "--terminal-beam-violation-penalty-weight",
        type=float,
        default=default_reward_config.terminal_beam_violation_penalty_weight,
        help="Extra infeasible-terminal penalty on grouped ubeam violation severity.",
    )
    parser.add_argument(
        "--constraint-limit-scale",
        "--terminal-constraint-limit-scale",
        dest="terminal_constraint_limit_scale",
        type=float,
        default=default_reward_config.terminal_constraint_limit_scale,
        help=(
            "Constraint limit scale applied during training to both hard feasibility and terminal normalization. "
            f"The training default {default_reward_config.terminal_constraint_limit_scale:g} penalizes near-limit "
            "designs conservatively; evaluation typically uses 1.0."
        ),
    )
    parser.add_argument(
        "--volume-group-vertical-weights",
        type=float,
        nargs=3,
        metavar=("G1", "G2", "G3"),
        default=default_reward_config.volume_group_vertical_weights,
        help="Relative vertical weights for the 15 action-aligned volume groups. Use G1 < G2 < G3 to reward shrinking upper groups more than lower groups.",
    )
    parser.add_argument(
        "--volume-column-position-weights",
        type=float,
        nargs=3,
        metavar=("CORNER", "EDGE", "INTERIOR"),
        default=default_reward_config.volume_column_position_weights,
        help="Relative column-position weights for volume shaping. Intended ordering: Interior < Edge < Corner.",
    )
    parser.add_argument(
        "--volume-beam-position-weights",
        type=float,
        nargs=2,
        metavar=("EDGE", "INTERIOR"),
        default=default_reward_config.volume_beam_position_weights,
        help=(
            "Beam-position weights for volume shaping. Lowering both entries reduces the volume reward for "
            "shrinking beams relative to columns; intended ordering: Interior < Edge."
        ),
    )
    parser.add_argument(
        "--beam-position-shaping-limit-scales",
        type=float,
        nargs=2,
        metavar=("EDGE", "INTERIOR"),
        default=default_reward_config.beam_position_shaping_limit_scales,
        help=(
            "Beam-position constraint scales used only for shaping and grouped violation pressure. "
            "The neutral baseline is 1.0 / 1.0; smaller values are for explicit beam-limit experiments, "
            "with intended ordering: Interior <= Edge <= 1.0."
        ),
    )
    parser.add_argument(
        "--utilization-node-vertical-weights",
        type=float,
        nargs=4,
        metavar=("BASE", "G1", "G2", "G3"),
        default=default_reward_config.utilization_node_vertical_weights,
        help="Relative vertical weights for the 12 state-encoder node-pool groups. Lower groups should usually be larger.",
    )
    parser.add_argument(
        "--utilization-node-position-weights",
        type=float,
        nargs=3,
        metavar=("CORNER", "EDGE", "INTERIOR"),
        default=default_reward_config.utilization_node_position_weights,
        help="Relative node-position weights for grouped utilization shaping. Intended ordering: Interior > Edge > Corner.",
    )
    parser.add_argument(
        "--overall-violation-penalty-scale",
        type=float,
        default=default_reward_config.overall_violation_penalty_scale,
        help="Global multiplier applied to grouped violation severity.",
    )
    parser.add_argument("--torsion-corridor-lower", type=float, default=default_reward_config.torsion_corridor_lower)
    parser.add_argument("--torsion-corridor-upper", type=float, default=default_reward_config.torsion_corridor_upper)
    parser.add_argument("--drift-corridor-lower", type=float, default=default_reward_config.drift_corridor_lower)
    parser.add_argument("--drift-corridor-upper", type=float, default=default_reward_config.drift_corridor_upper)
    parser.add_argument("--column-corridor-lower", type=float, default=default_reward_config.column_corridor_lower)
    parser.add_argument("--column-corridor-upper", type=float, default=default_reward_config.column_corridor_upper)
    parser.add_argument("--beam-corridor-lower", type=float, default=default_reward_config.beam_corridor_lower)
    parser.add_argument("--beam-corridor-upper", type=float, default=default_reward_config.beam_corridor_upper)
    return parser


def build_reward_config_from_args(args: argparse.Namespace) -> RewardConfig:
    return RewardConfig(
        terminal_bonus_mu=float(args.terminal_bonus_mu),
        terminal_penalty_nu=float(args.terminal_penalty_nu),
        constraint_weight_torsion=float(args.constraint_weight_torsion),
        constraint_weight_drift=float(args.constraint_weight_drift),
        constraint_weight_column=float(args.constraint_weight_column),
        constraint_weight_beam=float(args.constraint_weight_beam),
        shaping_volume_weight=float(args.shaping_volume_weight),
        shaping_boundary_weight=float(args.shaping_boundary_weight),
        shaping_violation_weight=float(args.shaping_violation_weight),
        shaping_absolute_violation_weight=float(args.shaping_absolute_violation_weight),
        shaping_column_violation_weight=float(args.shaping_column_violation_weight),
        shaping_beam_violation_weight=float(args.shaping_beam_violation_weight),
        period_ratio_target=float(args.period_ratio_target),
        shaping_period_ratio_weight=float(args.shaping_period_ratio_weight),
        shaping_period_ratio_excess_weight=float(args.shaping_period_ratio_excess_weight),
        shaping_period_ratio_bonus_weight=float(args.shaping_period_ratio_bonus_weight),
        adaptive_lower_bound_eta=float(args.adaptive_lower_bound_eta),
        violation_linear_weight=float(args.violation_linear_weight),
        violation_quadratic_weight=float(args.violation_quadratic_weight),
        terminal_corridor_penalty_weight=float(args.terminal_corridor_penalty_weight),
        terminal_violation_penalty_weight=float(args.terminal_violation_penalty_weight),
        terminal_column_violation_penalty_weight=float(args.terminal_column_violation_penalty_weight),
        terminal_beam_violation_penalty_weight=float(args.terminal_beam_violation_penalty_weight),
        terminal_constraint_limit_scale=float(args.terminal_constraint_limit_scale),
        volume_group_vertical_weights=tuple(float(value) for value in args.volume_group_vertical_weights),
        volume_column_position_weights=tuple(float(value) for value in args.volume_column_position_weights),
        volume_beam_position_weights=tuple(float(value) for value in args.volume_beam_position_weights),
        beam_position_shaping_limit_scales=tuple(float(value) for value in args.beam_position_shaping_limit_scales),
        utilization_node_vertical_weights=tuple(float(value) for value in args.utilization_node_vertical_weights),
        utilization_node_position_weights=tuple(float(value) for value in args.utilization_node_position_weights),
        overall_violation_penalty_scale=float(args.overall_violation_penalty_scale),
        torsion_corridor_lower=float(args.torsion_corridor_lower),
        torsion_corridor_upper=float(args.torsion_corridor_upper),
        drift_corridor_lower=float(args.drift_corridor_lower),
        drift_corridor_upper=float(args.drift_corridor_upper),
        column_corridor_lower=float(args.column_corridor_lower),
        column_corridor_upper=float(args.column_corridor_upper),
        beam_corridor_lower=float(args.beam_corridor_lower),
        beam_corridor_upper=float(args.beam_corridor_upper),
    )
