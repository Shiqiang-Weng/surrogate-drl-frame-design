from __future__ import annotations

import importlib
import sys

COMMAND_SPECS: dict[str, dict[str, str]] = {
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

COMMAND_ALIASES: dict[str, str] = {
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


def _print_help() -> None:
    print("Usage:")
    print("  python main.py <command> [args]")
    print()
    print("Commands:")
    for name, spec in COMMAND_SPECS.items():
        print(f"  {name:<28} {spec['help']}")
    print()
    print("Aliases:")
    for alias, target in COMMAND_ALIASES.items():
        print(f"  {alias:<28} -> {target}")


def _command_wants_help(args: list[str]) -> bool:
    return bool(args) and args[0] in {"-h", "--help", "help"}


def _print_command_import_help(command_name: str, exc: Exception) -> None:
    spec = COMMAND_SPECS[command_name]
    print("Usage:")
    print(f"  python main.py {command_name} [args]")
    print()
    print(spec["help"])
    print()
    print("Detailed options could not be loaded because a command dependency failed to import:")
    print(f"  {type(exc).__name__}: {exc}")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help", "help"}:
        _print_help()
        return 0

    command_name = resolve_command_name(args[0])
    if command_name is None:
        print(f"Unknown command: {args[0]}", file=sys.stderr)
        print(file=sys.stderr)
        _print_help()
        return 2

    module_path = COMMAND_SPECS[command_name]["module"]
    try:
        command_module = importlib.import_module(module_path)
    except Exception as exc:
        if _command_wants_help(args[1:]):
            _print_command_import_help(command_name, exc)
            return 0
        raise
    exit_code = command_module.main(args[1:])
    return int(exit_code or 0)


if __name__ == "__main__":
    raise SystemExit(main())
