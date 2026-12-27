# Trained cooperative checkpoint

`cooperative_seed7.pt` contains the trained three-agent Engram-JEPA network and its fixed, observed support memory for all five physical families. It is small enough to ship with the repository. Load with `CooperativeJEPA.load`, which checks schema metadata and uses `torch.load(weights_only=True)`.

`manifest.json` records the file hash, byte count, seed, architecture, training settings, and environment. Seed 7 was designated for distribution before evaluating the benchmark; it is not the best test seed selected after training.

The checkpoint predicts normalized, masked state proposals internally; `predict_context` converts them to physical units and applies physics-based selection. The original numerical proposals remain available as fallbacks. No external model download or API key is required.

See `docs/COOPERATIVE_RESULTS.md` for measured performance and limitations. Training ablation checkpoints and the other seeds are stored locally under `runs/cooperative/` and can be regenerated with the documented command.
