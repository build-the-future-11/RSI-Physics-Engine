"""Closed-loop multi-system demo with reference, raw solvers, and learned cooperation."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .agents import solver_agents
from .network import CorrectionNetwork
from .physics import euler_step, rk4_step
from .report import write_report
from .systems import DynamicalSystem, DynamicsContext, dynamics_score, reference_step

COMPONENTS = {
    "oscillator": ["position", "velocity"],
    "pendulum": ["angle", "angular velocity"],
    "projectile": ["x", "height", "vx", "vy"],
    "orbit": ["x", "y", "vx", "vy"],
    "heat": [f"temperature {i + 1}" for i in range(8)],
}


def initial_context(kind, dt=None):
    defaults = {
        "oscillator": ((1.2, 0.0, 0.0), [1.0, 0.0], 0.05),
        "pendulum": ((9.81, 1.0, 0.05), [1.5, 0.0], 0.04),
        "projectile": ((9.81, 0.03), [0.0, 0.0, 3.0, 5.0], 0.04),
        "orbit": ((1.0,), [1.0, 0.0, 0.0, 1.0], 0.05),
        "heat": ((0.08,), np.sin(np.pi * np.arange(1, 9) / 9), 0.01),
    }
    if kind not in defaults:
        raise ValueError(f"Unknown system {kind}")
    parameters, state, default_dt = defaults[kind]
    return DynamicsContext(
        DynamicalSystem(kind, parameters), state, default_dt if dt is None else dt
    )


def simulate(output, system="projectile", steps=100, dt=None, checkpoint=None):
    if steps < 1:
        raise ValueError("steps must be positive")
    start = initial_context(system, dt)
    model = None
    if checkpoint:
        import torch

        from .memory_jepa import load_physics_model

        torch.set_num_threads(2)
        model = load_physics_model(checkpoint)
    network = CorrectionNetwork(solver_agents(), validator=dynamics_score, max_rounds=1)
    trajectories = {name: [start.state.copy()] for name in ("reference", "euler", "rk4", "network")}
    trace = []
    for _ in range(steps):
        for name, step in [("reference", reference_step), ("euler", euler_step), ("rk4", rk4_step)]:
            context = DynamicsContext(start.system, trajectories[name][-1], start.dt)
            trajectories[name].append(step(context))
        context = DynamicsContext(start.system, trajectories["network"][-1], start.dt)
        if model is not None:
            from .cooperative import predict_context
            from .memory_jepa import MemoryJEPA, predict_memory_context

            predict = predict_memory_context if isinstance(model, MemoryJEPA) else predict_context
            result, communication = predict(model, context)
        else:
            result, communication = network.correct(context), []
        trajectories["network"].append(result.state)
        row = asdict(result)
        row["state"] = result.state.tolist()
        row["communication"] = communication
        trace.append(row)
    truth = np.asarray(trajectories["reference"])
    report = {
        "system": asdict(start.system),
        "component_labels": COMPONENTS[system],
        "steps": steps,
        "dt": start.dt,
        "agents": ["euler", "midpoint", "rk4"]
        + (["cooperative_engram_jepa"] if model is not None else []),
        "time": (np.arange(steps + 1) * start.dt).tolist(),
        "trajectories": {
            name: np.asarray(values).tolist() for name, values in trajectories.items()
        },
        "rmse": {
            name: float(
                np.sqrt(np.mean(((np.asarray(values)[1:] - truth[1:]) / start.system.scale) ** 2))
            )
            for name, values in trajectories.items()
            if name != "reference"
        },
        "metric_label": "normalized rollout RMSE",
        "accepted_steps": sum(row["accepted"] for row in trace),
        "trace": trace,
        "note": "Independent closed-loop trajectories. Reference is exact linear evolution or high-accuracy DOP853. The trace includes learned directed messages and mixing gates. Validator acceptance is not a true-error guarantee; rejected steps continue with the best available prediction.",
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "demo.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_report(report, output / "report.html")
    return report
