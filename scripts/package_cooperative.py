"""Package a designated seed, complete measured results, and a readable report.

Run after the benchmark completes. The script never chooses the best test seed.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


def package(source, root, seed=7):
    source, root = Path(source), Path(root)
    report = json.loads((source / "benchmark.json").read_text())
    run = next((run for run in report["runs"] if run["seed"] == seed), None)
    if run is None:
        raise ValueError("Designated distribution seed not present in completed benchmark")
    checkpoint = root / "checkpoints" / f"cooperative_seed{seed}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / f"seed_{seed}" / "full" / "model.pt", checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    manifest = {
        "filename": checkpoint.name,
        "sha256": digest,
        "bytes": checkpoint.stat().st_size,
        "seed": seed,
        "selection": "Designated before training; not selected by test performance",
        "format_version": 2,
        "feature_schema": "physics-five-v1",
        "epochs": report["epochs"],
        "samples_per_system": report["samples_per_system"],
        "memory_support_count": run["support_count"],
        "gradient_query_count": run["gradient_count"],
        "config": run["variants"]["full"]["config"],
        "dataset_fingerprint": run["dataset_fingerprint"],
        "environment": report["environment"],
    }
    (checkpoint.parent / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    docs = root / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "cooperative_benchmark.json").write_text(
        json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
    )
    rows = [
        "# Cooperative Engram-JEPA results",
        "",
        "These are measured local synthetic results from the frozen v2 protocol, not independent or physical validation.",
        "",
        f"Training seeds: {', '.join(str(r['seed']) for r in report['runs'])}. Each variant ran {report['epochs']} epochs with {report['samples_per_system']} training transitions per system; one quarter were memory support only.",
        "",
        "## Held-out one-step prediction",
        "",
        "Entries are mean normalized RMSE across training seeds. State components are scaled by the fixed per-system scales; per-sample errors average only active components. Numerical baselines use float64; learned inference uses float32. All test samples are retained.",
        "",
        "| System | Raw Euler | Raw RK4 | Full agent: Euler | No-communication agent: Euler | Full learned mean | Full validated network |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for family, metrics in report["aggregate_test"]["full"].items():
        independent = report["aggregate_test"]["no_communication"][family]
        values = [
            metrics["raw_euler"]["mean"],
            metrics["raw_rk4"]["mean"],
            metrics["agent_euler"]["mean"],
            independent["agent_euler"]["mean"],
            metrics["learned_mean"]["mean"],
            metrics["validated_network"]["mean"],
        ]
        rows.append(f"| {family} | " + " | ".join(f"{value:.6g}" for value in values) + " |")
    rows += [
        "",
        "## Matched training and inference interventions",
        "",
        "The table aggregates all five equally sampled systems within each seed, then reports the mean and sample standard deviation of seed-level RMSE. Inference interventions use full-model weights; separately trained ablations have their own weights, with identical initialization and minibatch ordering.",
        "",
        "| Variant | Learned Euler agent | Learned midpoint agent | Learned RK4 agent | Learned mean | Validated network |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, key in [
        ("Untrained", "untrained"),
        ("Full", "full"),
        ("Trained without communication", "no_communication"),
        ("Trained without memory", "no_memory"),
        ("Full, messages disabled", "messages_disabled_at_inference"),
        ("Full, memory disabled", "memory_disabled_at_inference"),
    ]:
        metrics = []
        for r in report["runs"]:
            if key == "untrained":
                entry = r[key]
            elif key.endswith("at_inference"):
                entry = r["variants"]["full"][key]
            else:
                entry = r["variants"][key]["test"]
            metrics.append(entry["normalized_rmse"])
        formatted = []
        for name in (
            "agent_euler",
            "agent_midpoint",
            "agent_rk4",
            "learned_mean",
            "validated_network",
        ):
            values = [m[name] for m in metrics]
            std = f" ± {np.std(values, ddof=1):.3g}" if len(values) > 1 else ""
            formatted.append(f"{np.mean(values):.6g}" + std)
        rows.append(f"| {label} | " + " | ".join(formatted) + " |")
    rows += [
        "",
        "## Larger-step and closed-loop tests",
        "",
        "OOD changes step size only (1.5–2 times the training maximum). Closed-loop runs use a separate initial-condition seed and feed back each method's own selected state. A failed trajectory receives null aggregate RMSE and an explicit error; it is not averaged into successful trajectories.",
        "",
        "| System | Larger-step RK4 RMSE | Larger-step full network RMSE | Closed-loop RK4 RMSE | Closed-loop full network RMSE | Failures across all rollout methods |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for family in report["aggregate_test"]["full"]:
        ood_rk, ood_full, loop_rk, loop_full, failures = [], [], [], [], 0
        for r in report["runs"]:
            m = r["variants"]["full"]["ood"]["families"][family]["normalized_rmse"]
            ood_rk.append(m["raw_rk4"])
            ood_full.append(m["validated_network"])
            methods = r["closed_loop"][family]["methods"]
            loop_rk.append(methods["rk4"]["normalized_rmse"])
            loop_full.append(methods["full"]["normalized_rmse"])
            failures += sum(m["failure"] is not None for m in methods.values())

        def format_mean(values):
            return (
                "failure (see JSON)" if any(v is None for v in values) else f"{np.mean(values):.6g}"
            )

        rows.append(
            f"| {family} | {format_mean(ood_rk)} | {format_mean(ood_full)} | {format_mean(loop_rk)} | {format_mean(loop_full)} | {failures} |"
        )
    accepted = total = 0
    selections = {}
    for r in report["runs"]:
        for values in r["variants"]["full"]["test"]["families"].values():
            accepted += values["accepted_count"]
            total += values["count"]
            for name, count in values["selected"].items():
                selections[name] = selections.get(name, 0) + count
    rows += [
        "",
        f"Full-network held-out validator acceptance: {accepted}/{total}. Selection counts: `{json.dumps(selections, sort_keys=True)}`.",
        "",
        "The complete machine-readable benchmark includes every seed, loss history, per-system result, graph/gate averages, ablation, acceptance count, reference-tolerance audit, and rollout failure. It is stored in [cooperative_benchmark.json](cooperative_benchmark.json).",
        "",
        "## Scope of the evidence",
        "",
        "Numerical agents know the equations. The supervised state and gate losses accompany the JEPA term; these results cannot attribute any benefit specifically to JEPA. Any regression relative to RK4 or a no-memory baseline remains part of the result. Three seeds are descriptive evidence, not a significance claim. No real-world or unseen-mechanism generalization has been tested.",
        "",
        f"Distributed checkpoint: seed {seed}, {checkpoint.stat().st_size:,} bytes, SHA-256 `{digest}`. The seed was designated before evaluation. Other trained variants remain under the local run directory.",
    ]
    full_euler = np.mean(
        [r["variants"]["full"]["test"]["normalized_rmse"]["agent_euler"] for r in report["runs"]]
    )
    isolated_euler = np.mean(
        [
            r["variants"]["no_communication"]["test"]["normalized_rmse"]["agent_euler"]
            for r in report["runs"]
        ]
    )
    full_mean = np.mean(
        [r["variants"]["full"]["test"]["normalized_rmse"]["learned_mean"] for r in report["runs"]]
    )
    memory_free_mean = np.mean(
        [
            r["variants"]["no_memory"]["test"]["normalized_rmse"]["learned_mean"]
            for r in report["runs"]
        ]
    )
    rows += [
        "",
        "## Interpretation",
        "",
        f"Communication changes the learned Euler agent's mean test RMSE by {(full_euler / isolated_euler - 1) * 100:.2f}% relative to matched training without communication (negative means improvement).",
        "",
        f"The full learned mean has RMSE {full_mean:.6g}, versus {memory_free_mean:.6g} for separately trained no-memory cooperation. "
        + (
            "Memory did not improve this aggregate result; the memory-free model was better."
            if full_mean > memory_free_mean
            else "The full model was better on this aggregate comparison."
        ),
        "",
        "The full validator predominantly chooses the raw RK4 specialist. Improving weaker agents through messages is distinct from improving the final selected physics prediction. The learned RK4 agent can itself be worse than raw RK4; both results are reported above. Larger-step heat diffusion also shows that a lower physics-defect score can accompany higher true error.",
    ]
    (docs / "COOPERATIVE_RESULTS.md").write_text("\n".join(rows) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="runs/cooperative")
    parser.add_argument("--root", default=".")
    parser.add_argument("--seed", type=int, default=7)
    print(json.dumps(package(**vars(parser.parse_args())), indent=2))
