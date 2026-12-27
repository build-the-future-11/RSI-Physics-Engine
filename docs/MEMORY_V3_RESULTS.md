# Error-operator engram memory: measured v3 results

The v3 experiment uses fresh test seeds after all models are frozen. Historical v2 regressions are retained in the previous report; the development diagnosis is saved separately.

Training seeds: 101, 211, 307. Four variants per seed, 40 epochs each. Every job has 1280 support observations and 2560 gradient-query observations available in the full dataset. Full-memory and matched no-memory training use the same queries; the equal-data no-memory baseline can train on all observations with the same number of optimizer updates.

## Does memory improve the trained network?

Values are mean ± sample standard deviation of seed-level normalized RMSE, aggregating the five equally sampled systems. These are descriptive comparisons, not a significance claim.

| Method | Final held-out RMSE | Larger-step RMSE |
| --- | ---: | ---: |
| RK4, one step (4 RHS) | 3.3115e-05 ± 2.65e-06 | 0.00191143 ± 0.000203 |
| RK4, two half steps (8 RHS) | 2.05068e-06 ± 1.36e-07 | 0.00011024 ± 8.31e-06 |
| RK4 Richardson (12 RHS) | 2.5234e-07 ± 2.74e-08 | 3.73728e-05 ± 6.39e-06 |
| Fixed defect ×1, guarded | 6.4024e-06 ± 3.87e-07 | 0.000522697 ± 3.27e-05 |
| Fixed defect ×1.2, guarded | 4.62256e-06 ± 4.94e-07 | 0.000628734 ± 3.73e-05 |
| Operator memory only, guarded | 2.39123e-06 ± 2.98e-07 | 0.000450348 ± 3.41e-05 |
| Full learned v3 network (8 RHS) | 2.44179e-06 ± 2.82e-07 | 0.000538148 ± 0.000196 |
| Trained without memory, matched queries | 4.68863e-06 ± 1.37e-06 | 0.000660317 ± 0.000182 |
| Trained without memory, equal data/updates | 4.62039e-06 ± 9.85e-07 | 0.00057938 ± 0.000118 |
| Trained without communication | 2.4073e-06 ± 2.97e-07 | 0.000436941 ± 4.62e-05 |
| Previously distributed v2 checkpoint | 3.23739e-05 ± 2.61e-06 | 0.00143881 ± 0.000103 |
| Full weights, memory disabled | 2.66926e-05 ± 4.22e-06 | 0.00176549 ± 0.00032 |
| Full weights, messages disabled | 3.28022e-06 ± 1.52e-06 | 0.000604075 ± 0.000321 |

Aggregate held-out RMSE change: full versus one-step RK4 **-92.63%**; versus matched no-memory **-47.92%**; versus equal-data no-memory **-47.15%**; versus two half RK4 steps **+19.07%**. Negative means lower error.

The no-memory comparisons use separately trained weights. Disabling memory at inference is a different intervention. The v2 checkpoint used a different data budget and training design and is a historical comparator, not a matched ablation.

## Per-system held-out accuracy

| System | One-step RK4 | Two half RK4 steps | Full network | No-memory equal-data | Full cases beating RK4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| oscillator | 2.35478e-05 | 1.41835e-06 | 2.36696e-06 | 3.07916e-06 | 97.8% |
| pendulum | 6.97693e-05 | 4.33874e-06 | 3.71652e-06 | 9.23845e-06 | 99.9% |
| projectile | 2.79705e-06 | 2.05515e-07 | 2.7843e-06 | 2.7827e-06 | 13.9% |
| orbit | 2.19251e-07 | 1.36188e-08 | 1.89359e-07 | 1.22691e-07 | 74.5% |
| heat | 6.43509e-06 | 3.30515e-07 | 8.80898e-07 | 1.35684e-06 | 96.0% |

## Did the receiving agents improve?

| Trained variant | Euler receiver RMSE | Midpoint receiver RMSE | Learned mean RMSE |
| --- | ---: | ---: | ---: |
| full | 2.41753e-06 ± 3.08e-07 | 2.40201e-06 ± 2.9e-07 | 2.40368e-06 ± 2.92e-07 |
| no_memory | 8.03043e-06 ± 4.05e-06 | 4.91285e-06 ± 1.16e-06 | 5.56787e-06 ± 8.76e-07 |
| no_memory_equal_data | 4.90101e-06 ± 6.56e-07 | 4.69452e-06 ± 8.9e-07 | 4.70205e-06 ± 8.74e-07 |
| no_communication | 0.0119385 ± 0.00103 | 0.0018509 ± 0.000132 | 0.00403883 ± 0.000388 |

The precision specialist uses peer latent messages to predict an error correction. The other agents learn state routing toward corrected peers. The final guarded prediction is the precision specialist, not a raw average of unequal-order solvers.

## Closed-loop trajectories

Each seed has 2 independent initial conditions per family and 100 steps. Every method feeds back its own state. Any failed trajectory causes its displayed aggregate to be marked incomplete; no failed case is silently removed.

| System | RK4 | Two half steps | Full | No memory, equal data | Recorded failures (all methods) |
| --- | ---: | ---: | ---: | ---: | ---: |
| oscillator | 0.000371151 | 2.31449e-05 | 3.15011e-05 | 5.16298e-05 | 0 |
| pendulum | 0.000585592 | 4.60857e-05 | 0.000155885 | 0.000171539 | 0 |
| projectile | 1.84035e-06 | 9.87009e-08 | 2.39093e-06 | 1.50206e-06 | 0 |
| orbit | 0.000392165 | 1.42087e-05 | 0.000281747 | 0.000165924 | 0 |
| heat | 8.11553e-07 | 4.32404e-08 | 6.50554e-08 | 3.1477e-07 | 0 |

## Cost and limitations

Median CPU wall-clock seconds per step across seeds: RK4 4.64791e-05; two half RK4 steps 9.56333e-05; learned network 0.00228687. The learned network is 49.2× the measured one-step RK4 runtime. RHS counts omit common input validation but include the two candidate-guard evaluations. Memory retrieval and neural inference are additional work; equal RHS counts do not imply equal wall-clock cost.

Tests are synthetic and share known equation families with training. Larger-step tests change only step size. Reference tolerances, all paired error summaries, gate/graph diagnostics, per-seed loss histories, and failures are retained in [memory_v3_benchmark.json](memory_v3_benchmark.json). Raw predictions remain in the local run directory as compressed NumPy arrays. Benefits cannot be attributed specifically to JEPA because supervised error and routing losses are also used. Physics-defect acceptance is not a true-error guarantee.

Distributed checkpoint: seed 101; 731,081 bytes; SHA-256 `1686e33c7cde5c24fc45f2d18c3dc562f6d376d654d5c557cabb1d009a6973f6`. The designated seed is not chosen by final test ranking.
