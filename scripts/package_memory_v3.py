"""Distribute the designated v3 checkpoint and all measured comparisons."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


def package(source, root=".", seed=101):
    source, root = Path(source), Path(root)
    report = json.loads((source / "benchmark.json").read_text())
    run = next((r for r in report["runs"] if r["seed"] == seed), None)
    if run is None:
        raise ValueError("Designated checkpoint seed is absent")
    directory = root / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / f"memory_v3_seed{seed}.pt"
    shutil.copyfile(source / f"seed_{seed}" / "full" / "model.pt", checkpoint)
    manifest = {
        "filename": checkpoint.name,
        "bytes": checkpoint.stat().st_size,
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "seed": seed,
        "selection": "Designated before final testing, not selected by performance",
        "format_version": 3,
        "feature_schema": "physics-five-error-v1",
        "dtype": "float64",
        "epochs": report["epochs"],
        "samples_per_system": report["samples_per_system"],
        "support_count": run["support_count"],
        "retained_engrams": run["variants"]["full"]["retained_engrams"],
        "gradient_query_count": run["gradient_query_count"],
        "dataset_fingerprint": run["dataset_fingerprint"],
        "config": run["variants"]["full"]["config"],
        "environment": report["environment"],
    }
    (directory / "memory_v3_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    docs = root / "docs"
    (docs / "memory_v3_benchmark.json").write_text(
        json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
    )
    diagnosis = root / "runs" / "memory-v3-development" / "operator_diagnosis.json"
    if diagnosis.exists():
        shutil.copyfile(diagnosis, docs / "memory_v3_development.json")

    def values(variant, metric, split="test", family=None):
        rows = [r["variants"][variant][split] for r in report["runs"]]
        if family is not None:
            rows = [row["families"][family] for row in rows]
        return [row["normalized_rmse"][metric] for row in rows]

    def display(items):
        mean = np.mean(items)
        return f"{mean:.6g} ± {np.std(items, ddof=1):.3g}" if len(items) > 1 else f"{mean:.6g}"

    rows = [
        "# Error-operator engram memory: measured v3 results",
        "",
        "The v3 experiment uses fresh test seeds after all models are frozen. Historical v2 regressions are retained in the previous report; the development diagnosis is saved separately.",
        "",
        f"Training seeds: {', '.join(str(r['seed']) for r in report['runs'])}. Four variants per seed, {report['epochs']} epochs each. Every job has {run['support_count']} support observations and {run['gradient_query_count']} gradient-query observations available in the full dataset. Full-memory and matched no-memory training use the same queries; the equal-data no-memory baseline can train on all observations with the same number of optimizer updates.",
        "",
        "## Does memory improve the trained network?",
        "",
        "Values are mean ± sample standard deviation of seed-level normalized RMSE, aggregating the five equally sampled systems. These are descriptive comparisons, not a significance claim.",
        "",
        "| Method | Final held-out RMSE | Larger-step RMSE |",
        "| --- | ---: | ---: |",
    ]
    methods = [
        ("RK4, one step (4 RHS)", "full", "rk4"),
        ("RK4, two half steps (8 RHS)", "full", "rk4_two_half_steps"),
        ("RK4 Richardson (12 RHS)", "full", "rk4_richardson"),
        ("Fixed defect ×1, guarded", "full", "fixed_defect_1"),
        ("Fixed defect ×1.2, guarded", "full", "fixed_defect_1.2"),
        ("Operator memory only, guarded", "full", "operator_memory_only"),
        ("Full learned v3 network (8 RHS)", "full", "network"),
        ("Trained without memory, matched queries", "no_memory", "network"),
        ("Trained without memory, equal data/updates", "no_memory_equal_data", "network"),
        ("Trained without communication", "no_communication", "network"),
    ]
    if "legacy_v2_checkpoint" in run["variants"]["full"]["test"]["normalized_rmse"]:
        methods.append(("Previously distributed v2 checkpoint", "full", "legacy_v2_checkpoint"))
    for label, variant, metric in methods:
        rows.append(
            f"| {label} | {display(values(variant, metric))} | {display(values(variant, metric, 'ood'))} |"
        )
    for label, split in [
        ("Full weights, memory disabled", "test_memory_disabled"),
        ("Full weights, messages disabled", "test_messages_disabled"),
    ]:
        rows.append(
            f"| {label} | {display(values('full', 'network', split))} | {display(values('full', 'network', split.replace('test', 'ood')))} |"
        )
    full = np.mean(values("full", "network"))
    base = np.mean(values("full", "rk4"))
    matched = np.mean(values("no_memory", "network"))
    equal = np.mean(values("no_memory_equal_data", "network"))
    half = np.mean(values("full", "rk4_two_half_steps"))
    rows += [
        "",
        f"Aggregate held-out RMSE change: full versus one-step RK4 **{100 * (full / base - 1):+.2f}%**; versus matched no-memory **{100 * (full / matched - 1):+.2f}%**; versus equal-data no-memory **{100 * (full / equal - 1):+.2f}%**; versus two half RK4 steps **{100 * (full / half - 1):+.2f}%**. Negative means lower error.",
        "",
        "The no-memory comparisons use separately trained weights. Disabling memory at inference is a different intervention. The v2 checkpoint used a different data budget and training design and is a historical comparator, not a matched ablation.",
        "",
        "## Per-system held-out accuracy",
        "",
        "| System | One-step RK4 | Two half RK4 steps | Full network | No-memory equal-data | Full cases beating RK4 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    families = run["variants"]["full"]["test"]["families"]
    for family in families:
        win = np.mean(
            [
                r["variants"]["full"]["test"]["families"][family]["paired"]["network"][
                    "fraction_better_than_rk4"
                ]
                for r in report["runs"]
            ]
        )
        fields = [
            np.mean(values("full", metric, family=family))
            for metric in ("rk4", "rk4_two_half_steps", "network")
        ]
        fields.append(np.mean(values("no_memory_equal_data", "network", family=family)))
        rows.append(
            f"| {family} | " + " | ".join(f"{v:.6g}" for v in fields) + f" | {100 * win:.1f}% |"
        )
    rows += [
        "",
        "## Did the receiving agents improve?",
        "",
        "| Trained variant | Euler receiver RMSE | Midpoint receiver RMSE | Learned mean RMSE |",
        "| --- | ---: | ---: | ---: |",
    ]
    for variant in ("full", "no_memory", "no_memory_equal_data", "no_communication"):
        rows.append(
            f"| {variant} | "
            + " | ".join(
                display(values(variant, metric))
                for metric in ("agent_euler", "agent_midpoint", "learned_mean")
            )
            + " |"
        )
    rows += [
        "",
        "The precision specialist uses peer latent messages to predict an error correction. The other agents learn state routing toward corrected peers. The final guarded prediction is the precision specialist, not a raw average of unequal-order solvers.",
        "",
        "## Closed-loop trajectories",
        "",
        f"Each seed has {report['initial_conditions_per_family']} independent initial conditions per family and {report['rollout_steps']} steps. Every method feeds back its own state. Any failed trajectory causes its displayed aggregate to be marked incomplete; no failed case is silently removed.",
        "",
        "| System | RK4 | Two half steps | Full | No memory, equal data | Recorded failures (all methods) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for family in families:
        trajectories = [
            trajectory
            for r in report["runs"]
            for trajectory in r["rollouts"]
            if trajectory["family"] == family
        ]
        items = []
        for method in ("rk4", "rk4_two_half_steps", "full", "no_memory_equal_data"):
            errors = [t["methods"][method]["normalized_rmse"] for t in trajectories]
            items.append(
                "incomplete" if any(v is None for v in errors) else f"{np.mean(errors):.6g}"
            )
        failures = sum(
            m["failure"] is not None for t in trajectories for m in t["methods"].values()
        )
        rows.append(f"| {family} | " + " | ".join(items) + f" | {failures} |")
    timing = {
        name: np.median(
            [r["timing"]["wall_clock"][name]["median_seconds_per_step"] for r in report["runs"]]
        )
        for name in ("rk4", "rk4_two_half_steps", "network")
    }
    rows += [
        "",
        "## Cost and limitations",
        "",
        f"Median CPU wall-clock seconds per step across seeds: RK4 {timing['rk4']:.6g}; two half RK4 steps {timing['rk4_two_half_steps']:.6g}; learned network {timing['network']:.6g}. The learned network is {timing['network'] / timing['rk4']:.1f}× the measured one-step RK4 runtime. RHS counts omit common input validation but include the two candidate-guard evaluations. Memory retrieval and neural inference are additional work; equal RHS counts do not imply equal wall-clock cost.",
        "",
        "Tests are synthetic and share known equation families with training. Larger-step tests change only step size. Reference tolerances, all paired error summaries, gate/graph diagnostics, per-seed loss histories, and failures are retained in [memory_v3_benchmark.json](memory_v3_benchmark.json). Raw predictions remain in the local run directory as compressed NumPy arrays. Benefits cannot be attributed specifically to JEPA because supervised error and routing losses are also used. Physics-defect acceptance is not a true-error guarantee.",
        "",
        f"Distributed checkpoint: seed {seed}; {manifest['bytes']:,} bytes; SHA-256 `{manifest['sha256']}`. The designated seed is not chosen by final test ranking.",
    ]
    (docs / "MEMORY_V3_RESULTS.md").write_text("\n".join(rows) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="runs/memory-v3")
    parser.add_argument("--root", default=".")
    parser.add_argument("--seed", type=int, default=101)
    print(json.dumps(package(**vars(parser.parse_args())), indent=2))
