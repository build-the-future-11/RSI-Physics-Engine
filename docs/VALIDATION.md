# Local validation — 2026-12-27

This records one local implementation check and one synthetic training run. It is not independent replication or real-world physics validation.

## Environment and checks

- macOS 26.5.2, Apple ARM64; Python 3.12.14.
- NumPy 2.5.5; PyTorch 2.16.0; pytest 9.2.0; Ruff 0.17.8.
- `python -m pytest -q`: **20 passed in 12.58 seconds**.
- `ruff check src tests`: passed.
- `ruff format --check src tests`: all 16 Python files formatted.
- `git diff --check`: passed before the implementation commit.
- The first sandboxed test attempt aborted while importing PyTorch. The complete suite passed when run outside that sandbox. The NumPy-only subset also passed inside the sandbox (17 tests).
- The HTML report was generated and its payload was checked by a CLI integration test. Visual browser verification was blocked by the browser's local-file URL policy; no visual verification is claimed.
- GitHub Actions is configured. Local checks do not establish hosted CI status; consult the repository's Actions runs after publication. Terminal HTTPS authentication and SSH failed, so publication uses the connected GitHub app.

Tests cover closed-form dynamics against independently stepped RK4 across zero, under-, critical, and overdamping; energy conservation; input validation; validator independence from the exact solution; bounded correction; failing/invalid agents; read-only snapshots; memory persistence/capacity/retrieval; target-encoder stop-gradient and EMA; checkpoint round trips; memory influence; train/support split boundaries; and demo output.

## Closed-loop numerical demo

Command:

```bash
rsi-physics demo --steps 200 --dt 0.05 --output runs/demo
```

System: ω=1.2, damping=0, force=0, initial state `[1, 0]`. Each method feeds back its own predicted state. RMSE averages position and velocity squared errors over the 200 predicted steps; the initial state is excluded.

| Method | Rollout RMSE |
| --- | ---: |
| Euler | 0.1891802613 |
| RK4 | 5.806878983e-7 |
| Correction network | 5.803014604e-7 |

All 200 network steps met the validator tolerance. The network and RK4 are almost identical in this case. This does not show a meaningful learned advantage over RK4.

The same demo was also run successfully with `--checkpoint runs/jepa/model.pt --memory-path runs/jepa/memory.npz`, verifying trained checkpoint loading and memory integration. Its aggregate trajectory metrics were identical to the numerical demo above.

## Engram-JEPA training

Command:

```bash
rsi-physics train --epochs 40 --samples 2048 --seed 7 --output runs/jepa
```

CPU, two PyTorch threads, batch size 128, 40 epochs. Training seed 7 yields 512 support episodes used only for memory and 1,536 separate query episodes used for optimization. Validation has 256 samples from seed 8; test has 512 samples from seed 9. The exact oscillator transition generates targets. No validation/test observations are stored in memory or used for optimization. The final epoch is used without checkpoint selection.

| Method | Validation one-step RMSE | Test one-step RMSE |
| --- | ---: | ---: |
| Euler | 0.03197497 | 0.03438940 |
| Midpoint | 0.00425906 | 0.00505561 |
| RK4 | 0.00003122 | 0.00004075 |
| Engram memory | 0.01507848 | 0.01669952 |
| Engram-JEPA | 0.01116322 | 0.01200743 |
| Same JEPA weights, memory disabled | 0.02428455 | 0.02560574 |
| Complete correction network | 0.00003122 | 0.00004075 |

The network selected RK4 for all 256 validation and all 512 test samples. Test validator acceptance was 99.21875% (508/512); all samples, including the four that failed the tolerance, are included in RMSE. JEPA improved over Euler and the standalone memory baseline in this run, but underperformed both midpoint and RK4. Disabling memory at inference degraded the trained model; this ablation does not isolate the benefit of memory compared with an independently trained memory-free model.

Training loss decreased from 0.09478803 in epoch 1 to 0.04717719 in epoch 40. Mean test latent standard deviation was 0.70283848; this is a diagnostic, not proof that all representation dimensions are informative or collapse-free.

Machine-readable training history, configuration, metrics, and limitations are preserved in `benchmark.json`. The locally trained weights, memory, and full simulation traces are in ignored `runs/` directories and are not published as pretrained artifacts.

## Remaining limits

Only one training seed and one synthetic ODE family have been evaluated. There are no uncertainty intervals, independently trained memory/JEPA ablations, out-of-distribution tests, or real sensor data. The learned model has a supervised state loss as well as latent prediction; the reported improvements cannot be attributed specifically to the JEPA term. The numerical agents know the dynamics. A lower consistency score is not a true-error guarantee. Large time steps may fail the configured tolerance; production callers need a policy for those failures.
