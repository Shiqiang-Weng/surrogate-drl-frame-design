from __future__ import annotations

import argparse
import json
from typing import Sequence

from surrogate_rl.action.design_space import ACTION_DIM
from surrogate_rl.environment.size_optimization_env import StructGNNSizeOptimizationEnv

COMMAND_NAME = "random-size-smoke-test"
COMMAND_HELP = "Run a short single-case random action smoke test."


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=COMMAND_HELP)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    parse_args(argv)
    env = StructGNNSizeOptimizationEnv(case_id=0, max_steps=3)
    observation, info = env.reset(seed=20260412)
    print("Initial prediction summary:")
    print(json.dumps(info["prediction_summary"], indent=2, ensure_ascii=False))
    print("Initial performance:")
    print(json.dumps(info["performance"], indent=2, ensure_ascii=False))
    print("Initial sizing:")
    print(json.dumps(info["sizing"], indent=2, ensure_ascii=False))
    print(
        "Observation graph: "
        f"x={tuple(observation.x.shape)}, edge_attr={tuple(observation.edge_attr.shape)}, rl_x={tuple(observation.rl_x.shape)}"
    )
    print(f"Action dim: {ACTION_DIM}")
    print(f"Reward gamma: {info['reward_config']['discount_factor']}")

    for step_index in range(1, 4):
        action = env.sample_random_action()
        observation, reward, terminated, truncated, step_info = env.step(action)
        print(f"\nStep {step_index}: reward={reward}, terminated={terminated}, truncated={truncated}")
        print("Mapped sizing:")
        print(json.dumps(step_info["sizing"], indent=2, ensure_ascii=False))
        print("Prediction summary:")
        print(json.dumps(step_info["prediction_summary"], indent=2, ensure_ascii=False))
        print("Performance:")
        print(json.dumps(step_info["performance"], indent=2, ensure_ascii=False))
        print("Reward terms:")
        print(json.dumps(step_info["reward"], indent=2, ensure_ascii=False))
        print(f"pred_y shape={tuple(observation.pred_y.shape)}, rl_x shape={tuple(observation.rl_x.shape)}")
        if terminated or truncated:
            break
    return 0
