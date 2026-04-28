# StructGNN Assets

This directory stores the repo-local StructGNN runtime assets that are read directly from the filesystem.
The project now treats these files as the default surrogate-model source.

Current packaged files:

- `GNN/`: compatibility re-export shims for legacy import paths; the canonical runtime implementation now lives in `surrogate_rl/structgnn/gnn.py`
- `configs/train_edge_full.json`: model configuration
- `checkpoints/best.pt`: inference checkpoint
- `norm/train_edge_full_refitnorm_norm.json`: normalization metadata extracted from the training log
- `checkpoints/structgnn_max_sizing_deduped_manifest.json`: deduplicated RL case-pool manifest with repo-relative dataset pointers
- `cases/case_pool_compact/`: preferred compact repo-local case-graph cache for RL runs, stored as zip shards plus `cases/case_pool_bundle.json`

Important separation:

- Surrogate model loading reads config/checkpoint/norm assets from this repo-local directory directly.
- Core StructGNN Python implementation is kept under `surrogate_rl/structgnn/` so code and packaged assets no longer overlap.
- RL case graphs are a separate dataset source from surrogate-model checkpoints.
- When `cases/case_pool_compact/` exists, packaged manifests and runtime defaults prefer it automatically.
- The compact cache can be rebuilt as compressed representative-case shards with `python main.py materialize-case-pool-assets`.
- The runtime no longer depends on the old full-dataset `Y_edge_targets_zip_batches` archive layout.
- The manifest only stores case ids, duplicate-group metadata, and reference sizing.
- The runtime no longer requires the legacy outer `StructGNN.zip` archive once this folder is populated.

If you need to rebuild these assets from a legacy outer zip, keep that archive as an
ignored local file or pass its path explicitly:

```powershell
python main.py extract-structgnn-assets --source "D:\path\to\StructGNN.zip" --include-dataset-archives
```

If you already have a case-pool manifest and want a compact RL-only case cache
with just the representative case graphs, run:

```powershell
python main.py materialize-case-pool-assets
```
