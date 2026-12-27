# RSI-Physics-Engine

A network of small physics specialists that learn to correct one another through an **engram-conditioned temporal JEPA-style model**. The engine now supports five physical systems, dimension-aware validation, learned peer messages, matched ablation training, and closed-loop evaluation.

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

# Run the distributed seed-7 trained model.
rsi-physics simulate --system projectile --steps 100 \
  --checkpoint checkpoints/cooperative_seed7.pt --output runs/projectile

# Other systems: oscillator, pendulum, orbit, heat.
rsi-physics simulate --system heat --steps 100 \
  --checkpoint checkpoints/cooperative_seed7.pt --output runs/heat

# Train three seeds and matched no-communication / no-memory baselines.
rsi-physics train-cooperative --epochs 40 --samples-per-system 512 \
  --seeds 7 17 27 --output runs/cooperative

python -m pytest -q
ruff check src tests
```

Each simulation writes `demo.json` and a self-contained `report.html` with component selection, error plots, and per-step communication/validation traces. Open the HTML file in a browser. The trained checkpoint includes its support memory; no external model service or API key is needed. Omit `--checkpoint` to run only numerical specialists. Training outputs separate checkpoints and metrics for every seed and ablation.

The original oscillator CLI and checkpoint format remain supported through `rsi-physics demo` and `rsi-physics train`. The original `EngramJEPA` class loads version-1 checkpoints; `CooperativeJEPA` loads version 2. The two formats are intentionally distinguished. Basic numerical APIs need only NumPy; training and nonlinear reference trajectories use the `train` extra.

## How agents learn to correct each other

```mermaid
flowchart LR
    C[Current state, parameters, step size] --> N[Euler / midpoint / RK4 proposals]
    N --> E[Three separate agent encoders]
    M[Observed support episodes] --> R[Same-system engram retrieval]
    R --> G
    E --> G[Learned directed messages and correction gates]
    G --> P[Per-agent latent predictor and state repair]
    P --> G
    P --> V[Physics validator]
    N --> V
    V --> O[Selected state, acceptance flag, trace]
    T[Future observations: training only] --> L[Per-agent state, gate, and JEPA losses]
    P --> L
```

Each mini agent has its own encoder, predictor, peer gate, memory gate, residual head, and EMA target encoder. Euler, midpoint, and RK4 provide initial proposals. During two synchronous rounds, each receiver attends to the other two agents, combines their latent messages and state proposals, retrieves observed residuals, and repairs its prediction. All agents in a round read the same preceding-round proposals.

Every agent is trained against observed future states. Training also teaches the directed attention graph and mixing gates which peer corrections reduce that receiver's error. A latent future-prediction loss uses a stop-gradient EMA target encoder, with variance/covariance regularization. Future observations and gate targets are absent from inference.

This is a **hybrid supervised temporal JEPA-style model**, not a pure self-supervised I-JEPA reproduction. A shared final prediction is not the only training target: each specialist receives its own correction loss. The benchmark compares full cooperation with separately trained agents that cannot communicate, plus an independently trained no-memory variant. It also measures an untrained model and inference-time message/memory interventions.

## Engram memory and validation

Here, engrams are bounded observed episodes, not a biological model. Keys contain scaled state, state mask, family identity, parameters, and step size. Values are observed residuals for all three initial proposals. Retrieval is restricted to the same physical family. Support records are separate from gradient-query records, and validation/test/longer-step observations never enter memory. Inference does not update weights or memory.

States are normalized with fixed physical scales, padded to eight components, and masked throughout learning. The physics validator evaluates a dimension-scaled Hermite-Simpson ODE defect without consulting the reference solution. Raw numerical proposals remain available as fallback candidates. A learned candidate is retained only if it improves the validator score; `accepted` means the selected candidate meets a defect tolerance. This is a consistency heuristic, not a bound on true error.

A nonaccepted result still contains the best available prediction. Demos continue from that result and report acceptance counts. Applications must define their own step reduction or stop policy. The cooperation layer is synchronous and runs in one process; it is not a distributed service mesh.

## Use the trained network from Python

```python
from rsi_physics import DynamicalSystem, DynamicsContext
from rsi_physics.cooperative import CooperativeJEPA, predict_context

system = DynamicalSystem("projectile", (9.81, 0.03))
context = DynamicsContext(system, [0.0, 0.0, 3.0, 5.0], dt=0.04)
model = CooperativeJEPA.load("checkpoints/cooperative_seed7.pt")
result, communication_trace = predict_context(model, context)
print(result.state, result.accepted, result.selected)
```

Additional local models or platform clients can be connected through `CallableAgent` and `Proposal`, using `CorrectionNetwork(..., validator=dynamics_score)` for a `DynamicsContext`. Return a physical state with the same dimension, or `None` to abstain. Each client must handle its own timeout. Numerical solvers work with the context's derivative interface; the trained feature schema currently recognizes the five listed families and eight maximum state components.

## Evaluation and limits

The frozen [training protocol](docs/COOPERATIVE_PROTOCOL.md) defines data splits, matched seeds, ablations, longer-step evaluation, and closed-loop checks. [Cooperative results](docs/COOPERATIVE_RESULTS.md) records actual results, including regressions and failures. The original [oscillator validation](docs/VALIDATION.md) and [benchmark](docs/benchmark.json) are retained as historical version-1 evidence.

The [version-2 validation record](docs/COOPERATIVE_VALIDATION.md) documents the 37 passing local tests, checkpoint checks, and five trained-model demonstrations.

Teachers are exact oscillator evolution, a spectral matrix exponential for the discretized heat equation, and high-accuracy SciPy DOP853 for nonlinear systems. All methods know their governing equations. A learned specialist's improvement over its own starting solver does not imply that the complete network beats RK4, or that the JEPA loss itself caused the improvement. The benchmark reports those comparisons separately.

Longer-step tests do not demonstrate new-system generalization. These runs use synthetic observations and a small number of seeds; there is no real sensor validation or physical deployment. See the checkpoint manifest for exact training settings, dependency versions, and file hashes.

## Source layout

| Module | Responsibility |
| --- | --- |
| `systems.py` | Five dynamics families, state encoding, independent references |
| `cooperative.py` | Learned peer graph, engram retrieval, per-agent JEPA, checkpoint loading |
| `cooperative_training.py` | Matched training, held-out evaluation, ablations and rollouts |
| `simulation.py` | Multi-system closed-loop demo and communication traces |
| `network.py` | Proposal validation, consensus, selection and failure isolation |
| `agents.py` | Numerical specialists and external model adapters |
| `jepa.py`, `training.py` | Backward-compatible original oscillator model |
| `report.py` | Interactive, self-contained HTML reports |

Conceptual references: [Meta's JEPA explanation](https://ai.meta.com/blog/yann-lecun-ai-model-i-jepa/), [official I-JEPA code](https://github.com/facebookresearch/ijepa), [SciPy reference integration](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html). This repository implements its own compact state-vector architecture and does not download pretrained foundation models.
