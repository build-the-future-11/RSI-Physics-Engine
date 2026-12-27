# Cooperative Engram-JEPA results

These are measured local synthetic results from the frozen v2 protocol, not independent or physical validation.

Training seeds: 7, 17, 27. Each variant ran 40 epochs with 512 training transitions per system; one quarter were memory support only.

## Held-out one-step prediction

Entries are mean normalized RMSE across training seeds. State components are scaled by the fixed per-system scales; per-sample errors average only active components. Numerical baselines use float64; learned inference uses float32. All test samples are retained.

| System | Raw Euler | Raw RK4 | Full agent: Euler | No-communication agent: Euler | Full learned mean | Full validated network |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| oscillator | 0.0186363 | 2.33171e-05 | 0.0021754 | 0.00718058 | 0.000725314 | 2.32e-05 |
| pendulum | 0.0156768 | 5.71677e-05 | 0.00210636 | 0.00974468 | 0.000884561 | 5.31564e-05 |
| projectile | 0.00871163 | 4.38233e-06 | 0.00188727 | 0.00243687 | 0.000474222 | 4.38233e-06 |
| orbit | 0.00217947 | 1.97505e-07 | 0.00109889 | 0.00152153 | 0.000356991 | 1.97505e-07 |
| heat | 0.00530079 | 5.68168e-06 | 0.00163423 | 0.00313107 | 0.000441287 | 5.68168e-06 |

## Matched training and inference interventions

The table aggregates all five equally sampled systems within each seed, then reports the mean and sample standard deviation of seed-level RMSE. Inference interventions use full-model weights; separately trained ablations have their own weights, with identical initialization and minibatch ordering.

| Variant | Learned Euler agent | Learned midpoint agent | Learned RK4 agent | Learned mean | Validated network |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untrained | 0.00842896 ± 0.000922 | 0.00179133 ± 0.000394 | 0.00119826 ± 0.000145 | 0.00364955 ± 0.000459 | 2.79533e-05 ± 5.32e-06 |
| Full | 0.00185609 ± 3.8e-05 | 0.000852444 ± 0.000144 | 0.000212007 ± 3.1e-05 | 0.000618198 ± 4.88e-05 | 2.6323e-05 ± 5e-06 |
| Trained without communication | 0.00574923 ± 0.000666 | 0.00110239 ± 0.00016 | 2.23556e-05 ± 4.19e-06 | 0.0019768 ± 0.000301 | 1.6943e-05 ± 4.33e-06 |
| Trained without memory | 0.00014649 ± 3.2e-05 | 8.15405e-05 ± 1.02e-05 | 6.76699e-05 ± 7.01e-06 | 8.13408e-05 ± 1.95e-05 | 2.10902e-05 ± 1.15e-06 |
| Full, messages disabled | 0.0106804 ± 0.00176 | 0.00166473 ± 0.00023 | 0.000277824 ± 2.5e-05 | 0.00351093 ± 0.000652 | 2.74526e-05 ± 4.88e-06 |
| Full, memory disabled | 0.000844863 ± 0.000209 | 0.000430705 ± 2.11e-05 | 0.000334303 ± 4.4e-05 | 0.000372702 ± 7.68e-05 | 2.79308e-05 ± 5.29e-06 |

## Larger-step and closed-loop tests

OOD changes step size only (1.5–2 times the training maximum). Closed-loop runs use a separate initial-condition seed and feed back each method's own selected state. A failed trajectory receives null aggregate RMSE and an explicit error; it is not averaged into successful trajectories.

| System | Larger-step RK4 RMSE | Larger-step full network RMSE | Closed-loop RK4 RMSE | Closed-loop full network RMSE | Failures across all rollout methods |
| --- | ---: | ---: | ---: | ---: | ---: |
| oscillator | 0.00127822 | 0.00101258 | 1.81071e-06 | 1.81071e-06 | 0 |
| pendulum | 0.00320075 | 0.00218281 | 4.57122e-05 | 4.57122e-05 | 0 |
| projectile | 0.000115456 | 0.000115456 | 1.47269e-06 | 1.47269e-06 | 0 |
| orbit | 2.88981e-05 | 2.88981e-05 | 0.00150542 | 0.00150542 | 0 |
| heat | 0.000330746 | 0.000334223 | 8.89873e-07 | 8.89873e-07 | 0 |

Full-network held-out validator acceptance: 1893/1920. Selection counts: `{"consensus": 2, "learned_rk4": 2, "rk4": 1916}`.

The complete machine-readable benchmark includes every seed, loss history, per-system result, graph/gate averages, ablation, acceptance count, reference-tolerance audit, and rollout failure. It is stored in [cooperative_benchmark.json](cooperative_benchmark.json).

## Scope of the evidence

Numerical agents know the equations. The supervised state and gate losses accompany the JEPA term; these results cannot attribute any benefit specifically to JEPA. Any regression relative to RK4 or a no-memory baseline remains part of the result. Three seeds are descriptive evidence, not a significance claim. No real-world or unseen-mechanism generalization has been tested.

Distributed checkpoint: seed 7, 297,411 bytes, SHA-256 `affc99bd472d02acb88fed305b2d32eeab1ef5f226ac062455edd9d7ea148631`. The seed was designated before evaluation. Other trained variants remain under the local run directory.

## Interpretation

Communication changes the learned Euler agent's mean test RMSE by -67.72% relative to matched training without communication (negative means improvement).

The full learned mean has RMSE 0.000618198, versus 8.13408e-05 for separately trained no-memory cooperation. Memory did not improve this aggregate result; the memory-free model was better.

The full validator predominantly chooses the raw RK4 specialist. Improving weaker agents through messages is distinct from improving the final selected physics prediction. The learned RK4 agent can itself be worse than raw RK4; both results are reported above. Larger-step heat diffusion also shows that a lower physics-defect score can accompany higher true error.
