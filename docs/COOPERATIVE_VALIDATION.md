# Version 2 implementation validation

Local checks completed on 2026-12-27 with Python 3.12.14, NumPy 2.5.5, PyTorch 2.16.0, and SciPy 1.18.1 on macOS ARM64.

- Full test suite: **37 passed in 8.73 seconds**.
- Ruff lint and formatting: passed for source, tests, and packaging scripts (23 Python files).
- `git diff --check`: passed.
- Nine training jobs completed: three seeds × full, no-communication, and no-memory variants; 40 epochs each.
- Training uses 640 memory support records and 1,920 separate gradient queries per job. Held-out and larger-step evaluation each have 640 transitions per seed, spanning all five systems.
- Each of the 90 benchmark closed-loop trajectories (three seeds × five systems × six methods) completed 50 steps without a recorded divergence. Accuracy and acceptance counts remain separate from completion.
- The distributed 297,411-byte seed-7 checkpoint passed SHA-256 verification, schema validation, round-trip loading, and inference on all five families.

Tests verify independent reference integration, projectile ballistics, circular-orbit angular momentum and energy, nonlinear pendulum energy, heat eigenmode decay, dimension validation, cross-agent influence, cross-agent gradients, disabled-message isolation, family-restricted memory retrieval, masked padding, EMA/stop-gradient behavior, memory/support split separation, matched ablation execution, checkpoint integrity, and the original oscillator API.

## Trained-checkpoint demonstrations

After packaging, each system was simulated for 100 steps using `checkpoints/cooperative_seed7.pt`. All 500 network steps met the configured validator tolerance. The validator selected a trajectory with the same aggregate error as RK4 in these demonstrations. This does not establish a learned advantage over the numerical solver.

| System | Euler normalized rollout RMSE | RK4 and network normalized rollout RMSE |
| --- | ---: | ---: |
| Oscillator | 0.0441668647 | 1.457712986e-7 |
| Pendulum | 0.5524791974 | 4.019666057e-6 |
| Projectile | 0.0238001742 | 4.566547602e-9 |
| Orbit | 0.1842311271 | 1.902984839e-7 |
| Heat | 0.0007612918 | 6.089431162e-12 |

The demo outputs are in local ignored directories `runs/v2-demo-oscillator`, `runs/v2-demo-pendulum`, `runs/v2-demo-projectile`, `runs/v2-demo-orbit`, and `runs/v2-demo-heat`. Each contains numerical trajectories, peer-message traces, and a standalone HTML report. HTML payload generation is tested; browser visual inspection was not repeated because the earlier browser local-file URL policy blocked that route.

The GitHub workflow checks Python 3.11 and 3.12, installs CPU PyTorch, runs lint/format/tests, and exercises both the heat solver and the published cooperative checkpoint. Hosted results must be read from the actual workflow run rather than inferred from these local checks.

See [measured cooperative results](COOPERATIVE_RESULTS.md) for the memory regression, learned-agent comparisons, longer-step behavior, and predominantly RK4 final selection. These engineering checks do not constitute independent research replication or physical validation.
