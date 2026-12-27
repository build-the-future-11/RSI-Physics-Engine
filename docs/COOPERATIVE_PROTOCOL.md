# Cooperative training protocol v2

Frozen design before the first benchmark run. These experiments extend the original oscillator prototype and preserve it as a backward-compatible API.

## Systems and evidence boundaries

The benchmark includes a damped/driven oscillator, nonlinear pendulum, projectile with quadratic drag, planar central gravity, and an eight-node heat equation with zero-temperature boundaries. States have 2, 4, or 8 components. Each state is scaled by fixed physical scales and padded to eight components with an explicit mask. The model sees family identity, normalized physical parameters, and time step; it is not asked to discover unknown laws.

References are the exact oscillator transition, a spectral matrix exponential for the discretized heat equation, and [SciPy DOP853](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html) for the nonlinear systems (rtol=1e-11, atol=1e-13). These teachers are used for training and evaluation, never by the deployed validator. Heat accuracy is relative to the fixed spatial discretization, not the continuum PDE.

## Learned cooperation

Three separately parameterized mini agents start from Euler, midpoint, and RK4 proposals. Over two synchronous rounds they encode their own proposal, exchange latent messages and proposed states over a learned directed graph, and apply learned peer, memory, and residual corrections. Every agent receives its own supervised correction loss plus a temporal latent-prediction loss against its EMA target encoder. Stop-gradient target features contain future states only during training. A variance penalty and covariance penalty discourage collapse.

Peer attention and mixing gates are supervised by correction quality on training observations. Thus the graph learns which peer improves a receiver's proposal. Targets used to train a gate are unavailable at inference. Numerical candidates remain available to a physics-defect validator, so harmful learned proposals can be rejected. The validator is a heuristic, not a true-error guarantee.

Engram memory holds normalized residuals for each agent, using only a dedicated support partition. Retrieval is restricted to the same physical family. Query-training, validation, test, and OOD observations are never written into this memory. Checkpoints contain model weights, fixed normalizers, memory, and architecture metadata.

## Planned evaluation

Default training: 512 transitions per family, one quarter reserved for memory support, 40 epochs, batch size 128, CPU. Seeds 7, 17, and 27; each run's validation/test/OOD seed is respectively seed+1000/+2000/+3000. Validation has 64 transitions per family, test and larger-step OOD each have 128. OOD uses step sizes 1.5–2 times each family's training maximum. No validation-based checkpoint selection or test-driven hyperparameter tuning is performed.

Train three matched variants from the same initialization and minibatch order: full cooperation, no communication, and no memory. Evaluate the untrained model, numerical baselines, each trained mini agent, the learned mean, and the physics-selected complete network. Also disable messages/memory at inference as paired diagnostics; distinguish these from separately trained ablations. Report per-system normalized RMSE, per-agent correction, attention/gates, validator acceptance, and seed-level variation. Run 50-step closed-loop trajectories from independent initial conditions and retain failures instead of omitting them. Long-horizon results apply only to these test initial conditions.

Use a designated seed-7 checkpoint for distribution, regardless of which seed scores best. Train/test datasets are synthetic; no claim of physical deployment, universal correction, or recursive self-improvement follows from these checks.
