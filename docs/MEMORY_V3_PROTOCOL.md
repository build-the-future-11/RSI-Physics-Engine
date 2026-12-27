# Error-operator memory protocol, version 3

This successor preserves the full v2 implementation and its negative memory results. Development is restricted to support seed 101 and validation seed 110101. The development diagnosis is retained separately; no final v3 test seed is used for architecture selection.

## Changes and rationale

Version 2 averages absolute residual vectors across episodes and adds independent peer and memory deltas. Version 3 stores a local **error operator**: each observed RK4 residual is normalized by the magnitude of that episode's Hermite-Simpson defect. A query fits a small, ridge-regularized local map from nearby normalized defect directions to observed normalized corrections. It applies that map to the query's own defect direction and scale. Family filtering, a signal floor, bounded output, effective-neighbor diagnostics, and local fit quality control retrieval. Fit quality is not a calibrated probability.

The network blends a neural normalized-error prediction with the retrieved response through one learned convex gate. A precision specialist receives the other agents' latent messages; the weaker specialists learn to route to corrected peer states. The precision specialist is not averaged with lower-order states. EMA target encoders and the temporal latent prediction objective are retained. Computation uses float64 so small RK4 corrections survive addition to the state.

Numerical stages are shared: four derivatives yield Euler, midpoint, and RK4 proposals; two additional derivatives provide the defect; two more guard the candidate. Thus prediction uses eight RHS evaluations, excluding common context validation. The benchmark includes ordinary four-evaluation RK4, two half RK4 steps (eight evaluations), and Richardson extrapolation of coarse/fine RK4 (twelve evaluations). It also includes fixed defect multipliers 1 and 1.2 and memory without a trained neural component. These comparators separate learned-memory effects from extra numerical work. Wall-clock timing is reported separately.

## Frozen final experiment

- Training seeds: 101, 211, 307. 768 transitions per family; first 256 per family are support memory only, remaining 512 supply gradient queries.
- Train for 40 epochs, batch size 128, AdamW learning rate 0.002, final epoch retained. No test-driven checkpoint selection.
- Variants: full memory; no-memory with the same gradient queries; no-memory with all training observations and the same number of minibatch updates; no communication with the same memory/query split. Matched initial seeds and minibatch generators are used. The equal-data baseline can train on support observations but never stores a memory.
- Validation seed = training seed + 110000; final test seed = seed + 900000; larger-step test seed = seed + 910000; rollout seed = seed + 920000. Validation has 128 transitions per family; each final test has 256 per family.
- No validation/test/rollout observations enter support memory or gradient updates. All model fitting completes before final tests are evaluated. Inference-time memory/message interventions are distinguished from independently trained variants.
- 100-step rollouts from two independent initial conditions per family and training seed. Failures are retained with null whole-trajectory error rather than excluded.
- Report normalized RMSE by system, paired per-transition error changes/win fractions, seed-level variation, mini-agent correction, ablations, acceptance, and compute/timing comparisons. Improvement over one RK4 step alone is not an equal-compute claim.
- Distribute the designated seed-101 full checkpoint regardless of test ranking. Preserve development results, unsuccessful comparisons, and all final benchmark evidence.

The learned gate and state losses use observed futures during training only. References remain exact linear evolution or high-accuracy DOP853. Synthetic known-equation results do not establish physical deployment, unknown-system generalization, or a benefit attributable specifically to the JEPA loss.
