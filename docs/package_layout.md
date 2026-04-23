# `surrogate_rl` Package Layout

- `action/`: discrete design space, action ordering, and sizing conversion helpers.
- `reward/`: reward configuration objects and CLI argument wiring.
- `environment/`: single-case sizing environment and masked shared case-pool environment.
- `state_encoder/`: graph state encoder, SB3 feature extractor, and PPO policy kwargs builder.
- `structgnn/`: StructGNN runtime package for repo-local asset resolution, case-graph access, normalization, and inference.
- `surrogate/`: compatibility re-exports for older imports that still point at the legacy package path.
- `evaluation/`: shared-policy evaluation and model-selection utilities.
- `cases/`: case-graph signature and bucket analysis helpers.
- `cli/commands/`: internal command modules invoked only through the repo-root `main.py`.

The package root is intentionally kept thin. Business logic lives under the responsibility-based subpackages above.
