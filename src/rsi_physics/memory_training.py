"""V3 training and untouched-test evaluation of error-operator engrams."""

import hashlib
import json
import platform
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .cooperative import CooperativeJEPA, select_prediction
from .error_geometry import accept_correction, error_packet, refined_rk4
from .memory_jepa import MemoryJEPA, MemoryJEPAConfig, predict_memory_context
from .physics import rk4_step
from .systems import FAMILIES, DynamicsContext, reference_step, sample_context, sample_systems


def tensor(values):
    return torch.as_tensor(np.asarray(values), dtype=torch.float64)


def dataset(per_system, seed, ood=False):
    contexts, targets = sample_systems(per_system, seed, ood)
    packets = [error_packet(c) for c in contexts]
    return {
        "contexts": contexts,
        "packets": packets,
        "targets": targets,
        "features": np.stack([c.features() for c in contexts]),
        "proposals": np.stack([p.proposals for p in packets]),
        "basis": np.stack([p.basis for p in packets]),
    }


def build_model(data, seed, memory=True, communication=True):
    torch.manual_seed(seed)
    support = data["support"]
    args = (
        (
            data["features"][support],
            data["basis"][support],
            data["targets"][support] - data["proposals"][support, 2],
        )
        if memory
        else (None, None, None)
    )
    return MemoryJEPA(MemoryJEPAConfig(memory=memory, communication=communication), *args)


def fit(model, data, epochs, seed, batch_size=128, equal_data=False):
    ids = np.arange(len(data["features"])) if equal_data else data["query"]
    features, proposals, basis, targets = [
        tensor(data[name][ids]) for name in ("features", "proposals", "basis", "targets")
    ]
    # Cache only deterministic support retrieval, never a query's observed target.
    with torch.no_grad():
        retrieval = model.engrams.retrieve(features, basis) if model.config.memory else None
    generator = torch.Generator().manual_seed(seed + 100)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.002)
    history, updates = [], 0
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(features), generator=generator)[: len(data["query"])]
        loss_sum, count = 0.0, 0
        for batch in order.split(batch_size):
            if len(batch) < 2:
                continue
            cached = tuple(value[batch] for value in retrieval) if retrieval is not None else None
            optimizer.zero_grad(set_to_none=True)
            loss, _ = model.objective(
                features[batch], proposals[batch], basis[batch], targets[batch], cached
            )
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite v3 training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            model.update_targets()
            updates += 1
            loss_sum += float(loss.detach()) * len(batch)
            count += len(batch)
        history.append({"epoch": epoch + 1, "loss": loss_sum / count})
        if (epoch + 1) % 10 == 0:
            print(f"  epoch {epoch + 1}/{epochs}, loss={loss_sum / count:.6g}", flush=True)
    model.eval()
    return {
        "history": history,
        "optimizer_updates": updates,
        "accessible_training_examples": len(ids),
    }


def numerical_predictions(data):
    raw = data["proposals"][:, 2]
    fine = np.stack([c.normalize(refined_rk4(c)) for c in data["contexts"]])
    predictions = {
        "rk4": raw,
        "rk4_two_half_steps": fine,
        "rk4_richardson": fine + (fine - raw) / 15,
    }
    for alpha in (1.0, 1.2):
        values = []
        for c, packet in zip(data["contexts"], data["packets"], strict=True):
            candidate = c.denormalize(packet.proposals[2] + alpha * packet.basis)
            state, _, _ = accept_correction(c, candidate, packet)
            values.append(c.normalize(state))
        predictions[f"fixed_defect_{alpha:g}"] = np.stack(values)
    return predictions


def score_predictions(data, predictions):
    mask, targets = data["features"][:, 8:16], data["targets"]
    squared = {
        name: ((value - targets) ** 2 * mask).sum(-1) / mask.sum(-1)
        for name, value in predictions.items()
    }
    families = np.array([c.system.kind for c in data["contexts"]])
    report = {"count": len(targets), "normalized_rmse": {}, "families": {}}
    for label, selected in [
        ("all", np.arange(len(targets))),
        *[(name, np.flatnonzero(families == name)) for name in FAMILIES],
    ]:
        metrics = {name: float(np.sqrt(error[selected].mean())) for name, error in squared.items()}
        paired = {
            name: {
                "mean_squared_error_change_vs_rk4": float(
                    (error[selected] - squared["rk4"][selected]).mean()
                ),
                "fraction_better_than_rk4": float(
                    np.mean(error[selected] < squared["rk4"][selected] * (1 - 1e-8) - 1e-24)
                ),
            }
            for name, error in squared.items()
            if name != "rk4"
        }
        if label == "all":
            report["normalized_rmse"], report["paired"] = metrics, paired
        else:
            report["families"][label] = {
                "count": len(selected),
                "normalized_rmse": metrics,
                "paired": paired,
            }
    return report


@torch.no_grad()
def evaluate(model, data, baselines=None, memory=None, communication=None):
    features, proposals, basis = [tensor(data[name]) for name in ("features", "proposals", "basis")]
    model.eval()
    output = model(features, proposals, basis, memory=memory, communication=communication)
    raw_predictions = output["prediction"].numpy()
    selected, accepted, changed = [], [], []
    for c, packet, prediction in zip(
        data["contexts"], data["packets"], raw_predictions, strict=True
    ):
        state, score, change = accept_correction(c, c.denormalize(prediction), packet)
        selected.append(c.normalize(state))
        accepted.append(score <= 1e-4)
        changed.append(change)
    predictions = dict(numerical_predictions(data) if baselines is None else baselines)
    predictions.update(
        {
            "network": np.stack(selected),
            "unguarded_model": raw_predictions,
            "agent_euler": output["states"][:, 0].numpy(),
            "agent_midpoint": output["states"][:, 1].numpy(),
            "learned_mean": output["mean"].numpy(),
        }
    )
    report = score_predictions(data, predictions)
    families = np.array([c.system.kind for c in data["contexts"]])
    for family in FAMILIES:
        ids = np.flatnonzero(families == family)
        report["families"][family].update(
            {
                "accepted_count": int(np.sum(np.array(accepted)[ids])),
                "corrected_count": int(np.sum(np.array(changed)[ids])),
                "mean_memory_gate": float(output["memory_gate"][ids].mean()),
            }
        )
    report.update(
        {
            "mean_memory_gate": float(output["memory_gate"].mean()),
            "mean_memory_diagnostics": output["diagnostics"].mean(0).tolist(),
            "attention_by_round": [
                step["attention"].mean(0).tolist() for step in output["history"]
            ],
            "latent_std_mean": float(
                output["history"][-1]["encoded"].std(0, unbiased=False).mean()
            ),
        }
    )
    return report, predictions


@torch.no_grad()
def add_memory_only(model, data, baselines):
    response, diagnostics = model.engrams.retrieve(tensor(data["features"]), tensor(data["basis"]))
    scale = np.linalg.norm(data["basis"], axis=-1, keepdims=True)
    candidate = data["proposals"][:, 2] + scale * response.numpy() * diagnostics[:, :1].numpy()
    values = []
    for c, packet, y in zip(data["contexts"], data["packets"], candidate, strict=True):
        state, _, _ = accept_correction(c, c.denormalize(y), packet)
        values.append(c.normalize(state))
    baselines["operator_memory_only"] = np.stack(values)


@torch.no_grad()
def add_v2(data, baselines, checkpoint):
    model = CooperativeJEPA.load(checkpoint)
    output = model(tensor(data["features"]).float(), tensor(data["proposals"]).float())
    values = []
    for c, states in zip(data["contexts"], output["states"].numpy(), strict=True):
        values.append(c.normalize(select_prediction(c, states).state))
    baselines["legacy_v2_checkpoint"] = np.stack(values)


def rollouts(models, seed, steps=100, initial_conditions=2):
    rng = np.random.default_rng(seed)
    report = []
    for family in FAMILIES:
        for trajectory in range(initial_conditions):
            start = sample_context(family, rng)
            truth = [start.state]
            for _ in range(steps):
                truth.append(reference_step(DynamicsContext(start.system, truth[-1], start.dt)))
            methods = {"rk4": rk4_step, "rk4_two_half_steps": refined_rk4, **models}
            rows = {}
            for name, method in methods.items():
                state, errors, failure, accepted = start.state, [], None, 0
                for index in range(steps):
                    try:
                        c = DynamicsContext(start.system, state, start.dt)
                        if isinstance(method, MemoryJEPA):
                            result, _ = predict_memory_context(method, c)
                            state = result.state
                            accepted += result.accepted
                        else:
                            state = method(c)
                        if (
                            not np.isfinite(state).all()
                            or np.max(np.abs(state / start.system.scale)) > 1e6
                        ):
                            raise ValueError("Trajectory diverged")
                        errors.append(
                            float(np.mean(((state - truth[index + 1]) / start.system.scale) ** 2))
                        )
                    except (ValueError, RuntimeError, FloatingPointError) as exc:
                        failure = f"{type(exc).__name__}: {exc}"
                        break
                rows[name] = {
                    "valid_steps": len(errors),
                    "failure": failure,
                    "normalized_rmse": float(np.sqrt(np.mean(errors))) if failure is None else None,
                    "accepted_steps": accepted if isinstance(method, MemoryJEPA) else None,
                }
            report.append(
                {
                    "family": family,
                    "trajectory": trajectory,
                    "parameters": list(start.system.parameters),
                    "initial_state": start.state.tolist(),
                    "dt": start.dt,
                    "steps": steps,
                    "methods": rows,
                }
            )
    return report


def timing(model, contexts):
    context = contexts[0]
    for _ in range(3):
        predict_memory_context(model, context)
    methods = {
        "rk4": rk4_step,
        "rk4_two_half_steps": refined_rk4,
        "network": lambda c: predict_memory_context(model, c),
    }
    results = {}
    for name, method in methods.items():
        times = []
        for _ in range(3):
            begin = time.perf_counter()
            for context in contexts:
                method(context)
            times.append((time.perf_counter() - begin) / len(contexts))
        results[name] = {"median_seconds_per_step": float(np.median(times)), "repeats": times}
    return {
        "cases": len(contexts),
        "rhs_evaluations": {"rk4": 4, "rk4_two_half_steps": 8, "network": 8, "rk4_richardson": 12},
        "wall_clock": results,
        "note": "CPU timing includes retrieval/NN and Python overhead; no speedup inferred from RHS counts.",
    }


def train_memory(
    output,
    epochs=40,
    samples_per_system=768,
    seeds=(101, 211, 307),
    batch_size=128,
    evaluation_samples=256,
    rollout_steps=100,
    initial_conditions=2,
):
    if (
        epochs < 1
        or samples_per_system < 9
        or batch_size < 2
        or evaluation_samples < 2
        or rollout_steps < 1
        or initial_conditions < 1
    ):
        raise ValueError("Invalid v3 experiment dimensions")
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Training seeds must be distinct and nonnegative")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pending, fitted = [], {}
    # Phase one: finish every model before opening any final test split.
    for seed in seeds:
        print(f"Preparing v3 training seed {seed}", flush=True)
        data = dataset(samples_per_system, seed)
        rows = np.arange(len(data["features"])).reshape(len(FAMILIES), samples_per_system)
        data["support"] = rows[:, : samples_per_system // 3].ravel()
        data["query"] = rows[:, samples_per_system // 3 :].ravel()
        validation = dataset(max(2, evaluation_samples // 2), seed + 110000)
        baseline = numerical_predictions(validation)
        run = {
            "seed": seed,
            "split_seeds": {
                "train": seed,
                "validation": seed + 110000,
                "test": seed + 900000,
                "ood": seed + 910000,
                "rollout": seed + 920000,
            },
            "support_count": len(data["support"]),
            "gradient_query_count": len(data["query"]),
            "dataset_fingerprint": hashlib.sha256(
                data["features"].tobytes() + data["targets"].tobytes()
            ).hexdigest(),
            "variants": {},
        }
        fitted[seed] = {}
        for name, memory, communication, equal_data in [
            ("full", True, True, False),
            ("no_memory", False, True, False),
            ("no_memory_equal_data", False, True, True),
            ("no_communication", True, False, False),
        ]:
            print(f"Training v3 seed {seed}: {name}", flush=True)
            model = build_model(data, seed, memory, communication)
            training = fit(model, data, epochs, seed, batch_size, equal_data)
            path = output / f"seed_{seed}" / name
            model.save(path / "model.pt")
            val, _ = evaluate(model, validation, baseline)
            record = {
                "config": asdict(model.config),
                "retained_engrams": len(model.engrams.features),
                **training,
                "validation": val,
            }
            run["variants"][name] = record
            fitted[seed][name] = model
            (path / "training.json").write_text(
                json.dumps(record, indent=2, allow_nan=False) + "\n"
            )
            print(
                f"Validation seed {seed} {name}: network={val['normalized_rmse']['network']:.6g}, RK4={val['normalized_rmse']['rk4']:.6g}",
                flush=True,
            )
        pending.append(run)
    (output / "training_complete.json").write_text(
        json.dumps(
            {
                "seeds": list(seeds),
                "epochs": epochs,
                "status": "all models frozen before final test evaluation",
            },
            indent=2,
        )
        + "\n"
    )
    for run in pending:
        seed, models = run["seed"], fitted[run["seed"]]
        print(f"Evaluating untouched v3 test splits for seed {seed}", flush=True)
        for split, offset, ood in [("test", 900000, False), ("ood", 910000, True)]:
            data = dataset(evaluation_samples, seed + offset, ood)
            baselines = numerical_predictions(data)
            add_memory_only(models["full"], data, baselines)
            legacy = Path("checkpoints/cooperative_seed7.pt")
            if legacy.exists():
                add_v2(data, baselines, legacy)
            arrays = {"features": data["features"], "targets": data["targets"], **baselines}
            for name, model in models.items():
                result, predictions = evaluate(model, data, baselines)
                run["variants"][name][split] = result
                arrays[f"{name}_prediction"] = predictions["network"]
            for label, kwargs in [
                ("memory_disabled", {"memory": False}),
                ("messages_disabled", {"communication": False}),
            ]:
                result, _ = evaluate(models["full"], data, baselines, **kwargs)
                run["variants"]["full"][f"{split}_{label}"] = result
            np.savez_compressed(output / f"seed_{seed}" / f"{split}_predictions.npz", **arrays)
            if split == "test":
                sample = [
                    data["contexts"][i * evaluation_samples + j]
                    for i in range(len(FAMILIES))
                    for j in range(min(4, evaluation_samples))
                ]
                run["timing"] = timing(models["full"], sample)
                run["reference_tolerance_audit"] = max(
                    float(
                        np.max(
                            np.abs(reference_step(c) - reference_step(c, rtol=1e-12, atol=1e-14))
                        )
                    )
                    for c in sample
                )
            print(
                f"Seed {seed} {split}: "
                + json.dumps(
                    {
                        name: result[split]["normalized_rmse"]["network"]
                        for name, result in run["variants"].items()
                    }
                ),
                flush=True,
            )
        run["rollouts"] = rollouts(models, seed + 920000, rollout_steps, initial_conditions)
        (output / f"seed_{seed}" / "results.json").write_text(
            json.dumps(run, indent=2, allow_nan=False) + "\n"
        )
    report = {
        "format_version": 3,
        "protocol": "docs/MEMORY_V3_PROTOCOL.md",
        "epochs": epochs,
        "samples_per_system": samples_per_system,
        "evaluation_samples_per_system": evaluation_samples,
        "batch_size": batch_size,
        "rollout_steps": rollout_steps,
        "initial_conditions_per_family": initial_conditions,
        "runs": pending,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {name: version(name) for name in ("numpy", "torch", "scipy")},
        },
        "limitations": [
            "Synthetic known equations only; all models see physical parameters.",
            "The network uses twice as many RHS evaluations as one RK4 step, plus retrieval/neural overhead.",
            "JEPA is one part of a supervised error-calibration system; improvements are not attributed specifically to its latent loss.",
            "Local fit quality is a heuristic; a lower defect does not guarantee lower true error.",
        ],
    }
    (output / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
