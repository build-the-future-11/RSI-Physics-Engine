# RSI-Physics-Engine

A runnable network of small physics specialists that propose, cross-check, and refine a shared prediction. It includes bounded episodic **engram memory** and an original **temporal JEPA-style model** with a physics state readout.

The first domain is a unit-mass driven, damped harmonic oscillator:

```text
dx/dt = v
dv/dt = -ω²x - γv + force
```

This is a working research prototype for one known ODE family. It is not a general-purpose physics engine, a pretrained foundation model, or evidence of recursive self-improvement.

## Run it

Python 3.11 or newer is required. Use a Python version supported by PyTorch for training (tested environment is recorded in `docs/VALIDATION.md`).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[train,dev]'

# Run independent exact, Euler, RK4, and corrected trajectories.
rsi-physics demo --steps 200 --dt 0.05 --output runs/demo

# Train the small Engram-JEPA model on CPU.
rsi-physics train --epochs 40 --samples 2048 --seed 7 --output runs/jepa

# Connect the trained predictor and its observed memory to the network.
rsi-physics demo --checkpoint runs/jepa/model.pt \
  --memory-path runs/jepa/memory.npz --output runs/learned-demo

python -m pytest -q
ruff check src tests
```

Open `runs/demo/report.html` in a browser for interactive position, velocity, phase, and error plots plus the per-step correction trace. The report is self-contained and makes no network requests. Machine-readable trajectories and traces are saved in `demo.json`. Training saves `model.pt`, `memory.npz`, and `metrics.json`.

For the numerical engine alone, install with `python -m pip install -e .`; PyTorch is optional. `python -m rsi_physics` provides the same CLI as `rsi-physics`.

## How the specialists connect

```mermaid
flowchart LR
    X[Current state + system parameters] --> B[Euler prediction]
    X --> N[Numerical specialists: Euler / midpoint / RK4]
    X --> M[Observed residual memory]
    X --> J[Engram-JEPA predictor]
    B --> C[Shared correction state]
    C --> E[Energy projection specialist]
    N --> V[Physics validator]
    M --> V
    J --> V
    E --> V
    V --> A[Score candidates and weighted consensus]
    A --> G[Retain only score improvements]
    G --> C
    G --> O[Prediction + acceptance flag + trace]
```

All agents see the same state snapshot in each round. Their proposals are checked for valid shape, finite values, and confidence. The coordinator scores each proposal and a weighted consensus, retaining a candidate only if it improves the validator score. There are at most three rounds by default. Failing agents are recorded and skipped. If no agent helps, the original prediction is retained.

`accepted` means the returned state is below a configured physics-defect tolerance. A nonaccepted result still contains the best available state; callers must decide whether to reduce the step size, seek another solver, or stop. The demo continues with that state and reports the number of accepted steps. Agreement between agents and a small defect are not proofs of correctness.

The validator uses a Hermite-Simpson differential-equation defect and a work/energy balance. The closed-form exact solution is used only for synthetic data and evaluation. Energy projection is enabled only when damping and forcing are both zero. Numerical solver agents know the equations; learned agents do not establish a benefit over those solvers merely by being included in the network.

## Engram memory and JEPA

Here, **engram** means a bounded collection of observed episodes, not a biological model or a reproduction of another named Engram architecture. Each episode stores a context key `[x, v, ω, γ, force, dt]` and an observed residual relative to Euler. Similar episodes are retrieved with normalized Euclidean distance. Distant queries abstain; old entries are overwritten when capacity is reached. Persistence uses NumPy arrays without object pickles. The caller is responsible for the provenance of supplied observations.

The PyTorch model contains:

- A context encoder and latent future predictor.
- A frozen target encoder updated by exponential moving average (EMA).
- A stop-gradient target computed from the future state during training only.
- Engram retrieval that conditions latent prediction and the state readout.
- Variance and covariance regularization to discourage representation collapse.
- A supervised residual readout that turns latent predictions into `[x, v]`.

The loss is `latent MSE + 10 × state MSE + 0.1 × variance penalty + 0.01 × covariance penalty`. This is a **hybrid temporal JEPA-style prototype**, not pure self-supervised I-JEPA or V-JEPA. Raw, scaled context keys are used for retrieval so an evolving encoder does not invalidate stored keys. The neural model also gates retrieved residuals by distance; the standalone memory specialist exposes distance confidence to the coordinator.

Training splits data into memory-support records and separate gradient-query records. Validation and test use independent RNG seeds and never enter memory or gradient updates. The final epoch is evaluated without checkpoint selection. The supplied test report includes numerical solvers, memory-only correction, the learned model, its inference-time memory-disabled ablation, and the complete network. The memory-disabled result uses the same trained weights; it is not a separately trained baseline. Independent seed draws are reproducible synthetic splits, not an out-of-distribution or real-world test.

Conceptual references: [Meta's I-JEPA explanation](https://ai.meta.com/blog/yann-lecun-ai-model-i-jepa/), [official I-JEPA repository](https://github.com/facebookresearch/ijepa), and [PyTorch state-dictionary serialization](https://docs.pytorch.org/docs/stable/notes/serialization). This repository implements its own small state-vector model; it does not download pretrained weights.

## Attach another model or platform

```python
import numpy as np
from rsi_physics import CorrectionNetwork, Oscillator, PhysicsContext
from rsi_physics.agents import CallableAgent, Proposal, solver_agents

def platform_adapter(context, current):
    # Replace with your trained model or platform client.
    # Remote clients must set their own timeouts and return physical state units.
    prediction = current + np.array([-0.001, 0.0])
    return Proposal(prediction, confidence=0.5, explanation="External model")

network = CorrectionNetwork([
    *solver_agents(), CallableAgent("external_model", platform_adapter)
])
result = network.correct(PhysicsContext(Oscillator(), [1.0, 0.0], dt=0.1))
print(result.state, result.accepted, result.selected)
```

An adapter can return `None` to abstain. External services are not contacted automatically. Execution is synchronous in one process; this is a network of cooperating components, not a distributed service mesh. An adapter must implement the state interface and have an appropriate validator. There is no claim that arbitrary models or language answers can be corrected without those domain-specific checks.

## Layout and limits

| File | Responsibility |
| --- | --- |
| `src/rsi_physics/physics.py` | Dynamics, numerical solvers, exact evaluation solution, validator |
| `src/rsi_physics/agents.py` | Specialist protocol and callable model adapters |
| `src/rsi_physics/network.py` | Shared correction loop, consensus, failure isolation, trace |
| `src/rsi_physics/memory.py` | Bounded observed-residual memory and persistence |
| `src/rsi_physics/jepa.py` | Engram-conditioned temporal latent model and checkpoint loading |
| `src/rsi_physics/training.py` | Reproducible CPU training and held-out evaluation |
| `src/rsi_physics/cli.py` | Demo and training commands |
| `src/rsi_physics/report.py` | Interactive local HTML report |

The default synthetic domain has positions/velocities in `[-2, 2]`, ω in `[0.5, 2]`, damping in `[0, 0.3]`, force in `[-0.3, 0.3]`, and time steps in `[0.03, 0.25]`. Learned extrapolation, stiff systems, changing forces within a step, collisions, fluids, and general multi-body physics are outside the demonstrated scope. Validator improvement need not imply true-error improvement. There is no automated weight update at inference, no online memory admission policy beyond caller-supplied observations, and no deployment or independent scientific validation.
