# CLI Layout

The project exposes a single external entrypoint:

```bash
python main.py <command> [args]
```

Internal command implementations live in `surrogate_rl/cli/commands/`:

- `train_case_pool.py`
- `evaluate_case_pool.py`
- `summarize_case_signatures.py`
- `extract_structgnn_assets.py` (legacy import helper; not required for repo-local model loading)
- `export_case_pool_manifest.py`
- `materialize_case_pool_assets.py`
- `benchmark_random_episode.py`
- `case_pool_smoke_test.py`
- `random_size_smoke_test.py`

These modules are not intended to be treated as standalone project entrypoints.
