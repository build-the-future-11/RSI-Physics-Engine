# RSI-Physics-Engine

A network of small physics specialists that learn to correct one another through an **engram-conditioned temporal JEPA-style model**. Version 3 uses local error-operator memory, a learned convex blend, and float64 corrections. It supports five physical systems, matched and equal-data ablations, and explicit numerical-compute comparisons.

| System | State | Governing dynamics |
| --- | --- | --- |
| Oscillator | Position, velocity | Damped/driven harmonic motion |
| Nonlinear pendulum | Angle, angular velocity | Sine restoring force and damping |
| Projectile | Two positions, two velocities | Gravity and quadratic drag |
| Planar orbit | Two positions, two velocities | Central inverse-square gravity |
| Heat diffusion | Eight interior temperatures | Finite-difference heat equation, zero boundaries |

This is a synthetic research prototype with known equations. Projectiles have no ground contact; orbits exclude near-collision radii; heat uses a fixed spatial grid. It is not a general collision, fluid, or multi-body engine.

## Install and run

Python 3.11+; Python 3.12 is recommended for the tested local environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[train,dev]'

# Run the designated seed-101 error-memory model.
rsi-physics simulate --system projectile --steps 100 \
  --checkpoint checkpoints/memory_v3_seed101.pt --output runs/projectile

# Other systems: oscillator, pendulum, orbit, heat.
rsi-physics simulate --system heat --steps 100 \
  --checkpoint checkpoints/memory_v3_seed101.pt --output runs/heat

# Retrain the full model and three matched/equal-data ablations per seed.
rsi-physics train-memory --epochs 40 --samples-per-system 768 \
  --seeds 101 211 307 --output runs/memory-v3

python -m pytest -q
ruff check src tests scripts
```

Each simulation writes `demo.json` and a self-contained `report.html` with component selection, error plots, and per-step communication/validation traces. Open the HTML file in a browser. The trained checkpoint includes its support memory; no external model service or API key is needed. Omit `--checkpoint` to run only numerical specialists. Training outputs separate checkpoints and metrics for every seed and ablation.

The original oscillator commands (`demo`, `train`) and version-2 training (`train-cooperative`) remain available. `EngramJEPA` loads version 1, `CooperativeJEPA` loads version 2, and `MemoryJEPA` loads version 3. The `simulate` command detects versions 2 and 3. Old code, checkpoints, and negative results are retained. Basic numerical APIs need only NumPy; training and nonlinear references use the `train` extra.

## How agents learn to correct each other

```mermaid
flowchart LR
    C[Current state, parameters, step size] --> N[Euler / midpoint / RK4 proposals]
    N --> E[Three separate agent encoders]
    M[Observed support episodes] --> R[Same-system local error operators]
    R --> G
    E --> G[Convex memory blend and learned peer routing]
    G --> P[Precision correction and per-agent latent prediction]
    P --> G
    P --> V[Physics validator]
    N --> V
    V --> O[Selected state, acceptance flag, trace]
    T[Future observations: training only] --> L[Per-agent state, gate, and JEPA losses]
    P --> L
```

Each mini agent has a separate encoder, predictor, and EMA target encoder. Shared numerical stages produce Euler, midpoint, and RK4 proposals. The precision specialist uses its own encoding, the other agents' latent messages, and the current physics defect to predict a small correction. The two lower-order specialists learn to route to corrected peer states over two synchronous rounds. The precision state is preserved rather than averaged with lower-order states.

Training combines normalized integration-error supervision, observation-based routing labels, learned memory gating, and temporal latent prediction against stop-gradient EMA targets. Variance/covariance regularization is retained. Observed futures are absent from inference. This is a hybrid supervised JEPA-style model; improvements cannot be attributed specifically to the JEPA term.

## Why memory changed

Version 2 averaged raw residual vectors from episodes with different states and step sizes, then independently added memory and peer corrections. That memory hurt the measured aggregate result. The historical evidence remains in [v2 results](docs/COOPERATIVE_RESULTS.md).

Version 3 stores **error operators**, using only a dedicated support partition. Each episode records a normalized physics-defect direction and the observed RK4 correction normalized by that episode's defect magnitude. Retrieval fits a small local ridge map within the same physical family, transports the query's direction through it, and rescales the response to the query's own error magnitude. It does not copy an old absolute state correction into a new problem.

A single learned convex gate blends this memory response with a neural error prediction. Local fit quality, effective-neighbor count, a distance cutoff, a numerical signal floor, and bounded responses prevent unrestricted retrieval. Fit quality is a heuristic, not a calibrated probability. Float64 inference preserves corrections smaller than float32 state rounding. Support records are separate from gradient queries; evaluation records never enter memory or gradient updates. Inference does not update memory or weights.

The validator checks a Hermite-Simpson ODE defect without reference solutions. A candidate that does not improve that score falls back to RK4. `accepted` means the returned state is below the configured defect tolerance; it is not a guarantee of lower true error. A nonaccepted result still contains the best available state. Demos continue from it and report acceptance; applications need their own stop or step-reduction policy.

## Accuracy and compute budgets

The version-3 network shares four derivative evaluations among all numerical proposals, uses two more to measure the defect, and two to guard its candidate: **eight RHS evaluations per step**, excluding common input validation. One RK4 step uses four; two half RK4 steps use eight. The benchmark includes both, a twelve-evaluation Richardson baseline, fixed defect corrections, memory-only prediction, and separately trained no-memory baselines.

Equal derivative counts are not equal runtime: retrieval, neural inference, and matrix solves add cost. See [v3 results](docs/MEMORY_V3_RESULTS.md) for actual accuracy, runtime, per-system regressions, and whether the network beats the equal-RHS comparator. The system remains synchronous in one process.

## Use the trained network from Python

```python
from rsi_physics import DynamicalSystem, DynamicsContext
from rsi_physics.memory_jepa import MemoryJEPA, predict_memory_context

system = DynamicalSystem("projectile", (9.81, 0.03))
context = DynamicsContext(system, [0.0, 0.0, 3.0, 5.0], dt=0.04)
model = MemoryJEPA.load("checkpoints/memory_v3_seed101.pt")
result, communication_trace = predict_memory_context(model, context)
print(result.state, result.accepted, result.selected)
```

Additional local models or platform clients can be connected through `CallableAgent` and `Proposal`, using `CorrectionNetwork(..., validator=dynamics_score)` for a `DynamicsContext`. Return a physical state with the same dimension, or `None` to abstain. Each client must handle its own timeout. Numerical solvers work with the context's derivative interface; the trained feature schema currently recognizes the five listed families and eight maximum state components.

## Evaluation and limits

The [v3 protocol](docs/MEMORY_V3_PROTOCOL.md) freezes the training design and fresh test seeds. [V3 results](docs/MEMORY_V3_RESULTS.md) include all three seeds, the no-memory equal-data baseline, communication interventions, larger time steps, and closed-loop failures. The [v3 validation record](docs/MEMORY_V3_VALIDATION.md) documents engineering checks and checkpoint demonstrations.

The [v2 results](docs/COOPERATIVE_RESULTS.md), [v2 validation](docs/COOPERATIVE_VALIDATION.md), and original [oscillator validation](docs/VALIDATION.md) remain historical evidence. The [development diagnosis](docs/memory_v3_development.json) includes the projectile regression observed before adding the learned blend. Final test seeds are evaluated only after all models are fitted.

Teachers are exact oscillator evolution, a spectral matrix exponential for the discretized heat equation, and high-accuracy SciPy DOP853 for nonlinear systems. All methods know their governing equations. A learned specialist's improvement over its own starting solver does not imply that the complete network beats RK4, or that the JEPA loss itself caused the improvement. The benchmark reports those comparisons separately.

Longer-step tests do not demonstrate new-system generalization. These runs use synthetic observations and a small number of seeds; there is no real sensor validation or physical deployment. See the checkpoint manifest for exact training settings, dependency versions, and file hashes.

## Source layout

| Module | Responsibility |
| --- | --- |
| `systems.py` | Five dynamics families, state encoding, independent references |
| `operator_memory.py` | Local error operators and retrieval diagnostics |
| `error_geometry.py` | Shared numerical stages, error basis, eight-RHS guard |
| `memory_jepa.py` | Version-3 precision model, peer routing, convex gate, checkpoints |
| `memory_training.py` | Fresh tests, equal-data ablations, numerical baselines, timing |
| `cooperative.py`, `cooperative_training.py` | Preserved version-2 model and experiments |
| `simulation.py` | Multi-system closed-loop demo and communication traces |
| `network.py` | Proposal validation, consensus, selection and failure isolation |
| `agents.py` | Numerical specialists and external model adapters |
| `jepa.py`, `training.py` | Backward-compatible original oscillator model |
| `report.py` | Interactive, self-contained HTML reports |

Conceptual references: [Meta's JEPA explanation](https://ai.meta.com/blog/yann-lecun-ai-model-i-jepa/), [official I-JEPA code](https://github.com/facebookresearch/ijepa), [SciPy reference integration](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html). This repository implements its own compact state-vector architecture and does not download pretrained foundation models.
