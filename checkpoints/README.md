# Trained physics checkpoints

The current model is `memory_v3_seed101.pt`, with its independent `memory_v3_manifest.json`. It stores float64 weights and local normalized-error engrams, including 1,207 usable support records from the designated seed-101 run. Load with `MemoryJEPA.load` or use `simulate`, which detects the version. The manifest records the exact training budget, retained support count, hash, schema, and environment.

Version 3 improves held-out one-step accuracy against one RK4 step and the no-memory baselines, while two half RK4 steps remain better on aggregate and the learned model has higher wall-clock cost. The measured report, including projectile rollout regressions, is in `docs/MEMORY_V3_RESULTS.md`.

## Preserved version 2

`cooperative_seed7.pt` contains the trained three-agent Engram-JEPA network and its fixed, observed support memory for all five physical families. It is small enough to ship with the repository. Load with `CooperativeJEPA.load`, which checks schema metadata and uses `torch.load(weights_only=True)`.

`manifest.json` records the file hash, byte count, seed, architecture, training settings, and environment. Seed 7 was designated for distribution before evaluating the benchmark; it is not the best test seed selected after training.

The checkpoint predicts normalized, masked state proposals internally; `predict_context` converts them to physical units and applies physics-based selection. The original numerical proposals remain available as fallbacks. No external model download or API key is required.

See `docs/COOPERATIVE_RESULTS.md` for measured performance and limitations. Training ablation checkpoints and the other seeds are stored locally under `runs/cooperative/` and can be regenerated with the documented command.
