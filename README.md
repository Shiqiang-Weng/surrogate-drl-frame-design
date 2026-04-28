# surrogate-drl-frame-design

Surrogate-RL workflow for frame design using a repo-local StructGNN surrogate and shared masked PPO training/evaluation utilities.

## Layout

- `main.py`: single CLI entrypoint
- `surrogate_rl/`: core package
- `docs/`: package and CLI layout notes
- `reference/`: legacy/reference material; large source archives are ignored
- `outputs/`: generated run outputs

## CLI

Run commands through:

```bash
python main.py <command> [args]
```

Common commands:

- `train-case-pool`
- `evaluate-case-pool`
- `summarize-case-signatures`
- `export-case-pool-manifest`
- `materialize-case-pool-assets`
- `case-pool-smoke-test`
- `random-size-smoke-test`

Show command help with:

```bash
python main.py --help
```

## Notes

- StructGNN runtime code lives in `surrogate_rl/structgnn/`.
- Repo-local StructGNN assets live in `surrogate_rl/assets/structgnn/`.
- The legacy outer `StructGNN.zip` is not required for normal training or evaluation once the repo-local assets are populated.
- Legacy compatibility re-exports remain under `surrogate_rl/surrogate/`.
