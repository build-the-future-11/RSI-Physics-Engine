import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rsi_physics.cooperative import (
    CooperativeConfig,
    CooperativeJEPA,
    predict_context,
    proposal_array,
)
from rsi_physics.cooperative_training import build_model, fit, prepare_training, train_cooperative
from rsi_physics.simulation import initial_context
from rsi_physics.systems import FAMILIES, sample_systems


def batch():
    contexts = [initial_context(name) for name in FAMILIES]
    return torch.tensor(
        np.stack([c.features() for c in contexts]), dtype=torch.float32
    ), torch.tensor(proposal_array(contexts), dtype=torch.float32)


def test_messages_cause_cross_agent_correction_and_ablation_isolates_agents():
    torch.manual_seed(5)
    model = CooperativeJEPA(CooperativeConfig(latent_dim=8, hidden_dim=16))
    features, proposals = batch()
    changed = proposals.clone()
    changed[:, 2, 0] += 0.1
    before = model(features, proposals)["states"][:, 0]
    after = model(features, changed)["states"][:, 0]
    assert not torch.allclose(before, after)
    torch.testing.assert_close(
        model(features, proposals, communication=False)["states"][:, 0],
        model(features, changed, communication=False)["states"][:, 0],
    )
    model(features, proposals)["states"][:, 0].sum().backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoders[2].parameters()
    )
    assert all(p.grad is None for p in model.targets.parameters())


def test_memory_cannot_cross_physics_families_and_masks_are_preserved():
    features, proposals = batch()
    values = torch.ones(1, 3, 8)
    model = CooperativeJEPA(memory_keys=features[:1], memory_values=values)
    residual, confidence = model.retrieve(features)
    torch.testing.assert_close(residual[0], torch.ones(3, 8))
    torch.testing.assert_close(confidence[1:], torch.zeros_like(confidence[1:]))
    output = model(features, proposals)
    for step in output["history"]:
        padded = step["after"] * (1 - features[:, None, 8:16])
        torch.testing.assert_close(padded, torch.zeros_like(padded))
        torch.testing.assert_close(step["attention"].diagonal(dim1=-2, dim2=-1), torch.zeros(5, 3))


def test_target_stop_gradient_ema_and_checkpoint(tmp_path):
    pytest.importorskip("scipy")
    data = prepare_training(8, seed=3)
    model = build_model(data, seed=3)
    previous = [p.detach().clone() for p in model.targets.parameters()]
    features = torch.tensor(data["features"][data["query"]], dtype=torch.float32)
    proposals = torch.tensor(data["proposals"][data["query"]], dtype=torch.float32)
    targets = torch.tensor(data["targets"][data["query"]], dtype=torch.float32)
    loss, _ = model.objective(features, proposals, targets)
    loss.backward()
    assert all(p.grad is None for p in model.targets.parameters())
    with torch.no_grad():
        for p in model.encoders.parameters():
            p.add_(0.01)
    model.update_targets()
    for before, after, online in zip(
        previous, model.targets.parameters(), model.encoders.parameters(), strict=True
    ):
        torch.testing.assert_close(after, before * 0.99 + online * 0.01)
    model.save(tmp_path / "cooperative.pt")
    loaded = CooperativeJEPA.load(tmp_path / "cooperative.pt")
    torch.testing.assert_close(
        model(features, proposals)["states"], loaded(features, proposals)["states"]
    )
    assert not set(data["support"]) & set(data["query"])
    np.testing.assert_allclose(
        loaded.memory_keys.numpy(), data["features"][data["support"]], rtol=1e-6
    )


def test_training_updates_peer_graph_without_writing_query_memory():
    pytest.importorskip("scipy")
    torch.set_num_threads(2)
    data = prepare_training(8, seed=4)
    model = build_model(data, seed=4)
    memory = model.memory_keys.clone()
    gates = model.peer_gates[0].weight.detach().clone()
    fit(model, data, epochs=2, seed=4, batch_size=8)
    assert not torch.equal(gates, model.peer_gates[0].weight)
    torch.testing.assert_close(model.memory_keys, memory)
    heldout, _ = sample_systems(2, seed=1004)
    heldout_keys = np.stack([c.features() for c in heldout])
    assert not any(
        np.array_equal(key, observed)
        for key in model.memory_keys.numpy()
        for observed in heldout_keys
    )


def test_training_workflow_includes_matched_ablations_and_rollouts(tmp_path):
    pytest.importorskip("scipy")
    report = train_cooperative(
        tmp_path,
        epochs=1,
        samples_per_system=8,
        seeds=[5],
        batch_size=8,
        evaluation_samples=2,
        rollout_steps=2,
    )
    run = report["runs"][0]
    assert run["support_count"] == 10
    assert run["gradient_count"] == 30
    assert set(run["variants"]) == {"full", "no_communication", "no_memory"}
    assert set(run["closed_loop"]) == set(FAMILIES)
    assert all(v["test"]["count"] == 10 for v in run["variants"].values())
    assert (tmp_path / "benchmark.json").exists()


def test_distributed_checkpoint_hash_schema_and_all_families():
    directory = Path(__file__).resolve().parents[1] / "checkpoints"
    manifest = json.loads((directory / "manifest.json").read_text())
    path = directory / manifest["filename"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["sha256"]
    assert path.stat().st_size == manifest["bytes"]
    model = CooperativeJEPA.load(path)
    assert len(model.memory_keys) == manifest["memory_support_count"]
    for family in FAMILIES:
        context = initial_context(family)
        result, messages = predict_context(model, context)
        assert np.isfinite(result.state).all()
        assert result.state.shape == context.state.shape
        assert len(messages) == manifest["config"]["rounds"]
