"""CPU-sized training and held-out evaluation; no automatic self-training."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .agents import EnergyAgent, MemoryAgent, solver_agents
from .data import build_memory, sample_transitions
from .jepa import EngramJEPA, JEPAAgent
from .network import CorrectionNetwork
from .physics import euler_step, midpoint_step, rk4_step


def evaluate(contexts, targets, model, memory):
    network = CorrectionNetwork(
        [*solver_agents(), EnergyAgent(), MemoryAgent(memory), JEPAAgent(model)]
    )
    features = torch.tensor(np.stack([c.features() for c in contexts]), dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        learned, _, z = model(features)
        without_memory, _, _ = model(features, use_memory=False)
    results = [network.correct(c) for c in contexts]
    memory_agent = MemoryAgent(memory)
    memory_predictions = []
    for context in contexts:
        proposal = memory_agent.propose(context, euler_step(context))
        memory_predictions.append(euler_step(context) if proposal is None else proposal.state)
    predictions = {
        "euler": np.stack([euler_step(c) for c in contexts]),
        "midpoint": np.stack([midpoint_step(c) for c in contexts]),
        "rk4": np.stack([rk4_step(c) for c in contexts]),
        "engram": np.stack(memory_predictions),
        "jepa": learned.numpy(),
        "jepa_memory_disabled": without_memory.numpy(),
        "network": np.stack([r.state for r in results]),
    }
    return {
        "count": len(contexts),
        "rmse": {
            name: float(np.sqrt(np.mean((value - targets) ** 2)))
            for name, value in predictions.items()
        },
        "validator_acceptance_rate": float(np.mean([r.accepted for r in results])),
        "latent_std_mean": float(z.std(dim=0, unbiased=False).mean()),
        "selected_agents": {
            name: sum(r.selected == name for r in results)
            for name in sorted({r.selected for r in results})
        },
        "note": "Memory-disabled is an inference ablation of the same trained weights, not an independently trained baseline.",
    }


def train(output, epochs=40, samples=2048, seed=7, batch_size=128):
    if epochs < 1 or samples < 32 or batch_size < 2:
        raise ValueError("Need epochs >= 1, samples >= 32, batch_size >= 2")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    contexts, targets = sample_transitions(samples, seed)
    # Support records supply memory only; query records supply gradient updates.
    support_count = min(512, samples // 4)
    memory = build_memory(contexts[:support_count], targets[:support_count], capacity=support_count)
    model = EngramJEPA(
        memory_keys=memory.keys[: memory.size], memory_values=memory.values[: memory.size]
    )
    features = torch.tensor(
        np.stack([c.features() for c in contexts[support_count:]]), dtype=torch.float32
    )
    future = torch.tensor(targets[support_count:], dtype=torch.float32)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-3)
    history = []
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(features))
        loss_sum, count = 0.0, 0
        for ids in order.split(batch_size):
            if len(ids) < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss, _ = model.objective(features[ids], future[ids])
            if not torch.isfinite(loss):
                raise RuntimeError("Training produced nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            model.update_target()
            loss_sum += float(loss.detach()) * len(ids)
            count += len(ids)
        history.append({"epoch": epoch + 1, "loss": loss_sum / count})
    validation_contexts, validation_targets = sample_transitions(256, seed + 1)
    test_contexts, test_targets = sample_transitions(512, seed + 2)
    report = {
        "format_version": 1,
        "seed": seed,
        "epochs": epochs,
        "training_samples": samples,
        "memory_support_samples": support_count,
        "gradient_query_samples": len(features),
        "split_seeds": {"train": seed, "validation": seed + 1, "test": seed + 2},
        "config": asdict(model.config),
        "history": history,
        "validation": evaluate(validation_contexts, validation_targets, model, memory),
        "test": evaluate(test_contexts, test_targets, model, memory),
        "limitations": [
            "Synthetic independent transitions from one known linear ODE family; no real-world validation.",
            "Physics specialists know the governing equations; this is not a fair test of ML versus unknown physics.",
            "Hybrid JEPA objective includes supervised state readout and variance/covariance regularization.",
            "Fixed final epoch; validation and test samples are never inserted into memory or used for optimization.",
            "No claim of general recursive self-improvement, universal correction, or biological fidelity.",
        ],
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model.save(output / "model.pt")
    memory.save(output / "memory.npz")
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
