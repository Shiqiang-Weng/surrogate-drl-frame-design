from __future__ import annotations

from typing import Final


COMMAND_SPECS: Final[dict[str, dict[str, str]]] = {
    "train-case-pool": {
        "module": "surrogate_rl.cli.commands.train_case_pool",
        "help": "Train the shared masked PPO policy across the StructGNN case pool.",
    },
    "evaluate-case-pool": {
        "module": "surrogate_rl.cli.commands.evaluate_case_pool",
        "help": "Evaluate a shared masked PPO case-pool checkpoint.",
    },
    "summarize-case-signatures": {
        "module": "surrogate_rl.cli.commands.summarize_case_signatures",
        "help": "Group case ids by graph signature for compatible subset analysis.",
    },
    "extract-structgnn-assets": {
        "module": "surrogate_rl.cli.commands.extract_structgnn_assets",
        "help": "Optional legacy utility: import StructGNN.zip assets into the repo-local cache.",
    },
    "export-case-pool-manifest": {
        "module": "surrogate_rl.cli.commands.export_case_pool_manifest",
        "help": "Export a deduplicated max-sizing case-pool manifest for direct project loading.",
    },
    "materialize-case-pool-assets": {
        "module": "surrogate_rl.cli.commands.materialize_case_pool_assets",
        "help": "Materialize a compact repo-local RL case cache from a case-pool manifest.",
    },
    "benchmark-random-episode": {
        "module": "surrogate_rl.cli.commands.benchmark_random_episode",
        "help": "Benchmark one random sizing episode.",
    },
    "case-pool-smoke-test": {
        "module": "surrogate_rl.cli.commands.case_pool_smoke_test",
        "help": "Smoke-test the shared case-pool environment and dynamic graph extractor.",
    },
    "random-size-smoke-test": {
        "module": "surrogate_rl.cli.commands.random_size_smoke_test",
        "help": "Run a short single-case random action smoke test.",
    },
}

COMMAND_ALIASES: Final[dict[str, str]] = {
    "train": "train-case-pool",
    "eval": "evaluate-case-pool",
    "analyze": "summarize-case-signatures",
    "extract": "extract-structgnn-assets",
    "export-manifest": "export-case-pool-manifest",
    "materialize-cases": "materialize-case-pool-assets",
    "bench": "benchmark-random-episode",
    "smoke": "case-pool-smoke-test",
    "random-smoke": "random-size-smoke-test",
}


def resolve_command_name(name: str) -> str | None:
    if name in COMMAND_SPECS:
        return name
    return COMMAND_ALIASES.get(name)


__all__ = ["COMMAND_ALIASES", "COMMAND_SPECS", "resolve_command_name"]
