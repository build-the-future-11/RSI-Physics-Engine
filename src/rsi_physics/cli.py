"""Run a closed-loop physics demo or train the optional JEPA model."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .agents import EnergyAgent, MemoryAgent, solver_agents
from .data import build_memory, sample_transitions
from .memory import EngramMemory
from .network import CorrectionNetwork
from .physics import Oscillator, PhysicsContext, euler_step, rk4_step
from .report import write_report


def demo(
    output, steps=200, dt=0.05, omega=1.2, damping=0.0, force=0.0, checkpoint=None, memory_path=None
):
    if steps < 1:
        raise ValueError("steps must be positive")
    system = Oscillator(omega, damping, force)
    initial = np.array([1.0, 0.0])
    PhysicsContext(system, initial, dt)
    if memory_path:
        memory = EngramMemory.load(memory_path)
    else:
        support, targets = sample_transitions(512, seed=42)
        memory = build_memory(support, targets, capacity=512)
    agents = [*solver_agents(), EnergyAgent(), MemoryAgent(memory)]
    if checkpoint:
        from .jepa import EngramJEPA, JEPAAgent

        agents.append(JEPAAgent(EngramJEPA.load(checkpoint)))
    network = CorrectionNetwork(agents)
    trajectories = {name: [initial.copy()] for name in ["exact", "euler", "rk4", "network"]}
    traces = []
    for _ in range(steps):
        for name, step in [("euler", euler_step), ("rk4", rk4_step)]:
            context = PhysicsContext(system, trajectories[name][-1], dt)
            trajectories[name].append(step(context))
        trajectories["exact"].append(system.exact_step(trajectories["exact"][-1], dt))
        context = PhysicsContext(system, trajectories["network"][-1], dt)
        result = network.correct(context)
        trajectories["network"].append(result.state)
        trace = asdict(result)
        trace["state"] = result.state.tolist()
        traces.append(trace)
    truth = np.asarray(trajectories["exact"])
    report = {
        "system": asdict(system),
        "steps": steps,
        "dt": dt,
        "agents": [agent.name for agent in agents],
        "memory_size": memory.size,
        "time": (np.arange(steps + 1) * dt).tolist(),
        "trajectories": {
            name: np.asarray(values).tolist() for name, values in trajectories.items()
        },
        "rmse": {
            name: float(np.sqrt(np.mean((np.asarray(values)[1:] - truth[1:]) ** 2)))
            for name, values in trajectories.items()
            if name != "exact"
        },
        "accepted_steps": sum(row["accepted"] for row in traces),
        "trace": traces,
        "note": "Closed-loop rollout. Acceptance is a physics consistency heuristic, not a correctness guarantee. Memory is fixed during evaluation.",
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "demo.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_report(report, output / "report.html")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="RSI Physics Engine: connected correctors and Engram-JEPA"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    demo_parser = commands.add_parser(
        "demo", help="Compare independent closed-loop oscillator rollouts"
    )
    demo_parser.add_argument("--output", default="runs/demo")
    demo_parser.add_argument("--steps", type=int, default=200)
    demo_parser.add_argument("--dt", type=float, default=0.05)
    demo_parser.add_argument("--omega", type=float, default=1.2)
    demo_parser.add_argument("--damping", type=float, default=0.0)
    demo_parser.add_argument("--force", type=float, default=0.0)
    demo_parser.add_argument("--checkpoint", help="Optional trained model.pt")
    demo_parser.add_argument("--memory-path", help="Optional observed memory.npz")
    train_parser = commands.add_parser(
        "train", help="Train the optional PyTorch Engram-JEPA prototype on CPU"
    )
    train_parser.add_argument("--output", default="runs/jepa")
    train_parser.add_argument("--epochs", type=int, default=40)
    train_parser.add_argument("--samples", type=int, default=2048)
    train_parser.add_argument("--seed", type=int, default=7)
    train_parser.add_argument("--batch-size", type=int, default=128)
    cooperative_parser = commands.add_parser(
        "train-cooperative", help="Train and benchmark communicating agents across five systems"
    )
    cooperative_parser.add_argument("--output", default="runs/cooperative")
    cooperative_parser.add_argument("--epochs", type=int, default=40)
    cooperative_parser.add_argument("--samples-per-system", type=int, default=512)
    cooperative_parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    cooperative_parser.add_argument("--batch-size", type=int, default=128)
    cooperative_parser.add_argument("--evaluation-samples", type=int, default=128)
    cooperative_parser.add_argument("--rollout-steps", type=int, default=50)
    memory_parser = commands.add_parser(
        "train-memory", help="Train calibrated error-operator memory and compare against RK4"
    )
    memory_parser.add_argument("--output", default="runs/memory-v3")
    memory_parser.add_argument("--epochs", type=int, default=40)
    memory_parser.add_argument("--samples-per-system", type=int, default=768)
    memory_parser.add_argument("--seeds", type=int, nargs="+", default=[101, 211, 307])
    memory_parser.add_argument("--batch-size", type=int, default=128)
    memory_parser.add_argument("--evaluation-samples", type=int, default=256)
    memory_parser.add_argument("--rollout-steps", type=int, default=100)
    memory_parser.add_argument("--initial-conditions", type=int, default=2)
    simulation_parser = commands.add_parser(
        "simulate", help="Run a multi-system simulation with optional learned cooperation"
    )
    simulation_parser.add_argument("--output", default="runs/simulation")
    simulation_parser.add_argument(
        "--system",
        choices=["oscillator", "pendulum", "projectile", "orbit", "heat"],
        default="projectile",
    )
    simulation_parser.add_argument("--steps", type=int, default=100)
    simulation_parser.add_argument("--dt", type=float)
    simulation_parser.add_argument("--checkpoint")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command == "demo":
            report = demo(**args)
            print(
                json.dumps(
                    {
                        "rmse": report["rmse"],
                        "accepted_steps": report["accepted_steps"],
                        "report": str(Path(args["output"]) / "report.html"),
                    },
                    indent=2,
                )
            )
        elif command == "train":
            from .training import train

            report = train(**args)
            print(json.dumps({"test": report["test"], "output": args["output"]}, indent=2))
        elif command == "train-cooperative":
            from .cooperative_training import train_cooperative

            report = train_cooperative(**args)
            print(
                json.dumps(
                    {"seeds": [run["seed"] for run in report["runs"]], "output": args["output"]},
                    indent=2,
                )
            )
        elif command == "train-memory":
            from .memory_training import train_memory

            report = train_memory(**args)
            print(
                json.dumps(
                    {"seeds": [run["seed"] for run in report["runs"]], "output": args["output"]},
                    indent=2,
                )
            )
        else:
            from .simulation import simulate

            report = simulate(**args)
            print(
                json.dumps(
                    {
                        "system": report["system"]["kind"],
                        "normalized_rmse": report["rmse"],
                        "accepted_steps": report["accepted_steps"],
                        "output": args["output"],
                    },
                    indent=2,
                )
            )
    except ModuleNotFoundError as exc:
        if exc.name in {"torch", "scipy"}:
            parser.error(
                "Install physics reference/training dependencies with: pip install -e '.[train]'"
            )
        raise
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
