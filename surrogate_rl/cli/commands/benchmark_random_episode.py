from __future__ import annotations

import argparse
import json
import time
from typing import Sequence

import numpy as np

from surrogate_rl.action.design_space import ACTION_DIM

COMMAND_NAME = "benchmark-random-episode"
COMMAND_HELP = "Benchmark one random sizing episode."


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=COMMAND_HELP)
    parser.add_argument("--case-id", type=int, default=0)
    parser.add_argument("--steps", type=int, default=ACTION_DIM)
    parser.add_argument("--seed", type=int, default=20260412)
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--torch-num-threads", type=int, default=None)
    parser.add_argument("--torch-num-interop-threads", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    import torch

    from surrogate_rl.environment.size_optimization_env import StructGNNSizeOptimizationEnv
    from surrogate_rl.surrogate.structgnn import StructGNNSurrogate

    if args.torch_num_threads is not None:
        torch.set_num_threads(int(args.torch_num_threads))
    if args.torch_num_interop_threads is not None:
        torch.set_num_interop_threads(int(args.torch_num_interop_threads))

    surrogate = StructGNNSurrogate(device=args.device)
    env = StructGNNSizeOptimizationEnv(surrogate=surrogate, case_id=args.case_id, max_steps=args.steps)
    rng = np.random.default_rng(args.seed)

    reset_t0 = time.perf_counter()
    _, _ = env.reset(seed=args.seed)
    reset_s = time.perf_counter() - reset_t0

    step_times = []
    episode_t0 = time.perf_counter()
    terminated = False
    truncated = False
    while not (terminated or truncated):
        action = rng.uniform(-1.0, 1.0, size=(ACTION_DIM,)).astype(np.float32)
        step_t0 = time.perf_counter()
        _, _, terminated, truncated, _ = env.step(action)
        step_times.append(time.perf_counter() - step_t0)

    summary = {
        "device": str(surrogate.device),
        "case_id": args.case_id,
        "steps": len(step_times),
        "reset_s": reset_s,
        "episode_s": time.perf_counter() - episode_t0,
        "step_mean_ms": 1000.0 * sum(step_times) / len(step_times),
        "step_min_ms": 1000.0 * min(step_times),
        "step_max_ms": 1000.0 * max(step_times),
        "step_times_ms": [1000.0 * value for value in step_times],
    }
    print(json.dumps(summary, indent=2))
    return 0
