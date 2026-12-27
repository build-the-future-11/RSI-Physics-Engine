"""Development-only diagnosis. Never reads final v3 test seeds or tunes on them."""

import json
from pathlib import Path

import numpy as np
import torch

from rsi_physics.cooperative import CooperativeJEPA, proposal_array
from rsi_physics.error_geometry import error_packet
from rsi_physics.operator_memory import OperatorMemory
from rsi_physics.systems import FAMILIES, sample_systems


def main():
    torch.set_num_threads(2)
    support, targets = sample_systems(128, 101)
    validation, future = sample_systems(128, 110101)
    packet = [error_packet(c) for c in support]
    queries = [error_packet(c) for c in validation]
    keys = np.stack([c.features() for c in support])
    basis = np.stack([p.basis for p in packet])
    residuals = targets - np.stack([p.proposals[2] for p in packet])
    memory = OperatorMemory(keys, basis, residuals)
    features = torch.tensor(np.stack([c.features() for c in validation]), dtype=torch.float64)
    query_basis = torch.tensor(np.stack([p.basis for p in queries]), dtype=torch.float64)
    response, diagnostics = memory.retrieve(features, query_basis)
    scale = torch.linalg.vector_norm(query_basis, dim=-1, keepdim=True)
    raw = np.stack([p.proposals[2] for p in queries])
    corrected = raw + (response * scale).numpy()
    v2 = CooperativeJEPA.load("checkpoints/cooperative_seed7.pt")
    with torch.no_grad():
        old_residual, _ = v2.retrieve(features.float())
    old_proposals = proposal_array(validation)
    rows = {}
    for i, family in enumerate(FAMILIES):
        ids = slice(i * 128, (i + 1) * 128)
        mask = features[ids, 8:16].numpy()

        def rmse(values, ids=ids, mask=mask):
            return float(
                np.sqrt((((values[ids] - future[ids]) ** 2 * mask).sum(-1) / mask.sum(-1)).mean())
            )

        old_norm = np.linalg.norm(old_residual[ids, 2].numpy(), axis=-1)
        true_norm = np.linalg.norm(future[ids] - old_proposals[ids, 2], axis=-1)
        rows[family] = {
            "rk4": rmse(raw),
            "operator_memory": rmse(corrected),
            "fixed_defect_1": rmse(raw + query_basis.numpy()),
            "fixed_defect_1_2": rmse(raw + 1.2 * query_basis.numpy()),
            "old_memory_rk4_residual_median_scale_ratio": float(
                np.median(old_norm / np.maximum(true_norm, 1e-12))
            ),
            "operator_diagnostics_mean": diagnostics[ids].mean(0).tolist(),
        }
    output = Path("runs/memory-v3-development")
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "purpose": "development only",
        "support_seed": 101,
        "validation_seed": 110101,
        "families": rows,
    }
    (output / "operator_diagnosis.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
