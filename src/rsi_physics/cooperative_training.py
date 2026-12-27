"""Matched multi-seed training, communication ablations, and multi-system evaluation."""

import hashlib
import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .cooperative import (
    SPECIALISTS,
    CooperativeConfig,
    CooperativeJEPA,
    predict_context,
    proposal_array,
    select_prediction,
)
from .physics import euler_step, midpoint_step, rk4_step
from .systems import FAMILIES, DynamicsContext, reference_step, sample_context, sample_systems


def tensor(value):
    return torch.as_tensor(np.asarray(value), dtype=torch.float32)


def prepare_training(per_system, seed):
    contexts, targets = sample_systems(per_system, seed)
    features = np.stack([c.features() for c in contexts])
    proposals = proposal_array(contexts)
    ids = np.arange(len(contexts)).reshape(len(FAMILIES), per_system)
    support = ids[:, : per_system // 4].ravel()
    query = ids[:, per_system // 4 :].ravel()
    return {
        "features": features,
        "proposals": proposals,
        "targets": targets,
        "support": support,
        "query": query,
        "fingerprint": hashlib.sha256(features.tobytes() + targets.tobytes()).hexdigest(),
    }


def build_model(data, seed, communication=True, memory=True):
    torch.manual_seed(seed)
    support = data["support"]
    residuals = data["targets"][support, None] - data["proposals"][support]
    return CooperativeJEPA(
        CooperativeConfig(communication=communication, memory=memory),
        data["features"][support],
        residuals,
    )


def fit(model, data, epochs, seed, batch_size=128):
    ids = data["query"]
    features, proposals, targets = (
        tensor(data[key][ids]) for key in ("features", "proposals", "targets")
    )
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-3)
    generator = torch.Generator().manual_seed(seed + 100)
    history = []
    model.train()
    for epoch in range(epochs):
        loss_sum, count = 0.0, 0
        order = torch.randperm(len(features), generator=generator)
        for batch in order.split(batch_size):
            if len(batch) < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss, _ = model.objective(features[batch], proposals[batch], targets[batch])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite cooperative training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            model.update_targets()
            loss_sum += float(loss.detach()) * len(batch)
            count += len(batch)
        history.append({"epoch": epoch + 1, "loss": loss_sum / count})
    return history


@torch.no_grad()
def evaluate(model, contexts, targets, communication=None, memory=None):
    raw_proposals = proposal_array(contexts)
    features, proposals = (
        tensor(np.stack([c.features() for c in contexts])),
        tensor(raw_proposals),
    )
    model.eval()
    output = model(features, proposals, communication=communication, memory=memory)
    learned = output["states"].numpy()
    selected = [
        select_prediction(context, states)
        for context, states in zip(contexts, learned, strict=True)
    ]
    predictions = {f"raw_{name}": raw_proposals[:, i] for i, name in enumerate(SPECIALISTS)}
    predictions.update({f"agent_{name}": learned[:, i] for i, name in enumerate(SPECIALISTS)})
    predictions["learned_mean"] = output["mean"].numpy()
    predictions["validated_network"] = np.stack(
        [c.normalize(r.state) for c, r in zip(contexts, selected, strict=True)]
    )
    mask = features[:, 8:16].numpy()
    errors = {
        name: ((values - targets) ** 2 * mask).sum(-1) / mask.sum(-1)
        for name, values in predictions.items()
    }
    families = np.array([c.system.kind for c in contexts])
    family_report = {}
    for name in FAMILIES:
        ids = np.flatnonzero(families == name)
        if not len(ids):
            continue
        family_report[name] = {
            "count": len(ids),
            "normalized_rmse": {
                key: float(np.sqrt(value[ids].mean())) for key, value in errors.items()
            },
            "accepted_count": sum(selected[i].accepted for i in ids),
            "selected": {
                key: sum(selected[i].selected == key for i in ids)
                for key in sorted({selected[i].selected for i in ids})
            },
        }
    return {
        "count": len(contexts),
        "families": family_report,
        "normalized_rmse": {key: float(np.sqrt(value.mean())) for key, value in errors.items()},
        "attention_by_round": [step["attention"].mean(0).tolist() for step in output["history"]],
        "peer_gate_by_round": [
            step["peer_gate"].mean(0)[:, 0].tolist() for step in output["history"]
        ],
        "memory_gate_by_round": [
            step["memory_gate"].mean(0)[:, 0].tolist() for step in output["history"]
        ],
        "latent_std_mean": float(output["history"][-1]["encoded"].std(0, unbiased=False).mean()),
    }


def closed_loop(models, seed, steps=50):
    """Failures are retained with valid-step counts, never silently dropped from RMSE."""
    rng = np.random.default_rng(seed)
    report = {}
    for family in FAMILIES:
        start = sample_context(family, rng)
        truth = [start.state]
        for _ in range(steps):
            truth.append(reference_step(DynamicsContext(start.system, truth[-1], start.dt)))
        methods = {"euler": euler_step, "midpoint": midpoint_step, "rk4": rk4_step}
        methods.update({name: model for name, model in models.items()})
        rows = {}
        for name, method in methods.items():
            state, squared_errors, accepted, failure = start.state, [], 0, None
            for index in range(steps):
                try:
                    context = DynamicsContext(start.system, state, start.dt)
                    if isinstance(method, CooperativeJEPA):
                        result, _ = predict_context(method, context)
                        state = result.state
                        accepted += result.accepted
                    else:
                        state = method(context)
                    if (
                        not np.isfinite(state).all()
                        or np.max(np.abs(state / start.system.scale)) > 1e6
                    ):
                        raise ValueError("Trajectory diverged")
                    squared_errors.append(
                        float(np.mean(((state - truth[index + 1]) / start.system.scale) ** 2))
                    )
                except (ValueError, RuntimeError, FloatingPointError) as exc:
                    failure = f"{type(exc).__name__}: {exc}"
                    break
            rows[name] = {
                "valid_steps": len(squared_errors),
                "failure": failure,
                "normalized_rmse": float(np.sqrt(np.mean(squared_errors)))
                if failure is None
                else None,
                "accepted_steps": accepted if isinstance(method, CooperativeJEPA) else None,
            }
        report[family] = {
            "parameters": list(start.system.parameters),
            "initial_state": start.state.tolist(),
            "dt": start.dt,
            "steps": steps,
            "methods": rows,
        }
    return report


def train_cooperative(
    output,
    epochs=40,
    samples_per_system=512,
    seeds=(7, 17, 27),
    batch_size=128,
    evaluation_samples=128,
    rollout_steps=50,
):
    if (
        epochs < 1
        or samples_per_system < 8
        or batch_size < 2
        or evaluation_samples < 2
        or rollout_steps < 1
    ):
        raise ValueError("Invalid cooperative training dimensions")
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Provide distinct nonnegative training seeds")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    all_runs = []
    for seed in seeds:
        print(f"Preparing five-system data for seed {seed}", flush=True)
        data = prepare_training(samples_per_system, seed)
        validation = sample_systems(max(2, evaluation_samples // 2), seed + 1000)
        test = sample_systems(evaluation_samples, seed + 2000)
        ood = sample_systems(evaluation_samples, seed + 3000, ood=True)
        reference_differences = []
        for family in FAMILIES:
            context = next(c for c in test[0] if c.system.kind == family)
            reference_differences.append(
                float(
                    np.max(
                        np.abs(
                            reference_step(context)
                            - reference_step(context, rtol=1e-12, atol=1e-14)
                        )
                    )
                )
            )
        run = {
            "seed": seed,
            "split_seeds": {
                "train": seed,
                "validation": seed + 1000,
                "test": seed + 2000,
                "ood": seed + 3000,
                "rollout": seed + 4000,
            },
            "dataset_fingerprint": data["fingerprint"],
            "support_count": len(data["support"]),
            "gradient_count": len(data["query"]),
            "reference_tolerance_audit_max_difference": max(reference_differences),
            "variants": {},
        }
        run["untrained"] = evaluate(build_model(data, seed), *test)
        models = {}
        for name, communication, memory in [
            ("full", True, True),
            ("no_communication", False, True),
            ("no_memory", True, False),
        ]:
            print(f"Training seed {seed}: {name}, {epochs} epochs", flush=True)
            model = build_model(data, seed, communication, memory)
            history = fit(model, data, epochs, seed, batch_size)
            model.eval()
            models[name] = model
            directory = output / f"seed_{seed}" / name
            model.save(directory / "model.pt")
            result = {
                "config": asdict(model.config),
                "history": history,
                "validation": evaluate(model, *validation),
                "test": evaluate(model, *test),
                "ood": evaluate(model, *ood),
            }
            if name == "full":
                result["messages_disabled_at_inference"] = evaluate(
                    model, *test, communication=False
                )
                result["memory_disabled_at_inference"] = evaluate(model, *test, memory=False)
            (directory / "metrics.json").write_text(
                json.dumps(result, indent=2, allow_nan=False) + "\n"
            )
            run["variants"][name] = result
            print(f"Seed {seed} {name}: test {result['test']['normalized_rmse']}", flush=True)
        run["closed_loop"] = closed_loop(models, seed + 4000, rollout_steps)
        all_runs.append(run)
        (output / f"seed_{seed}" / "results.json").write_text(
            json.dumps(run, indent=2, allow_nan=False) + "\n"
        )
    aggregate = {}
    for variant in ("full", "no_communication", "no_memory"):
        aggregate[variant] = {}
        for family in FAMILIES:
            metrics = all_runs[0]["variants"][variant]["test"]["families"][family][
                "normalized_rmse"
            ]
            aggregate[variant][family] = {}
            for metric in metrics:
                values = [
                    run["variants"][variant]["test"]["families"][family]["normalized_rmse"][metric]
                    for run in all_runs
                ]
                aggregate[variant][family][metric] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                    "values": values,
                }
    report = {
        "format_version": 2,
        "protocol": "docs/COOPERATIVE_PROTOCOL.md",
        "epochs": epochs,
        "samples_per_system": samples_per_system,
        "evaluation_samples_per_system": evaluation_samples,
        "batch_size": batch_size,
        "rollout_steps": rollout_steps,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": {name: version(name) for name in ("numpy", "torch", "scipy")},
        },
        "runs": all_runs,
        "aggregate_test": aggregate,
        "limitations": [
            "Synthetic known equations; no real-world or unknown-system validation.",
            "Supervised states and gate labels accompany the JEPA latent loss; benefits are not attributable solely to JEPA.",
            "OOD covers longer steps only, not new physical mechanisms.",
            "No inference-time weight updates; support memory is fixed throughout evaluation.",
            "Validator acceptance measures consistency, not guaranteed accuracy.",
        ],
    }
    (output / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
