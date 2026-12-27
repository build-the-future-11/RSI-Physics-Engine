import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rsi_physics.error_geometry import accept_correction, error_packet, refined_rk4
from rsi_physics.memory_jepa import MemoryJEPA, load_physics_model, predict_memory_context
from rsi_physics.memory_training import build_model, dataset, fit, train_memory
from rsi_physics.operator_memory import OperatorMemory
from rsi_physics.physics import euler_step, midpoint_step, rk4_step
from rsi_physics.simulation import initial_context


def tiny_training():
    data = dataset(9, 104)
    ids = np.arange(45).reshape(5, 9)
    data["support"], data["query"] = ids[:, :3].ravel(), ids[:, 3:].ravel()
    return data


def test_cached_stages_match_solvers_and_cost_is_explicit():
    context = initial_context("pendulum")

    class Counter:
        def __init__(self, wrapped):
            self.wrapped, self.calls = wrapped, 0

        def __getattr__(self, name):
            return getattr(self.wrapped, name)

        def derivative(self, state):
            self.calls += 1
            return self.wrapped.derivative(state)

    wrapper = Counter(context.system)
    from rsi_physics.systems import DynamicsContext

    counted = DynamicsContext(wrapper, context.state, context.dt)
    wrapper.calls = 0
    packet = error_packet(counted)
    assert wrapper.calls == 6
    expected = np.stack(
        [context.normalize(f(context)) for f in (euler_step, midpoint_step, rk4_step)]
    )
    np.testing.assert_allclose(packet.proposals, expected, atol=1e-15)
    accept_correction(counted, counted.denormalize(packet.proposals[2] + packet.basis), packet)
    assert wrapper.calls == 8
    wrapper.calls = 0
    refined_rk4(counted)
    assert wrapper.calls == 8


def test_operator_transports_direction_and_rescales_current_error():
    features = np.repeat(initial_context("oscillator").features()[None], 8, axis=0)
    angles = np.arange(8) * 2 * np.pi / 8
    bases = np.zeros((8, 8))
    bases[:, :2] = np.stack([np.cos(angles), np.sin(angles)], -1) * 1e-4
    memory = OperatorMemory(features, bases, 1.25 * bases, neighbors=8, ridge=1e-8)
    query = torch.tensor(bases[:1] * 0.03, dtype=torch.float64)
    response, diagnostics = memory.retrieve(torch.tensor(features[:1]), query)
    torch.testing.assert_close(
        response * torch.linalg.vector_norm(query, dim=-1, keepdim=True),
        1.25 * query,
        rtol=1e-6,
        atol=1e-12,
    )
    assert diagnostics[0, 0] > 0.999
    unrelated = torch.tensor(initial_context("heat").features()[None])
    value, diagnostics = memory.retrieve(unrelated, query)
    torch.testing.assert_close(value, torch.zeros_like(value))
    assert diagnostics.sum() == 0


def test_memory_floor_bad_values_and_guard_rejection():
    features = torch.tensor(initial_context("oscillator").features()[None])
    memory = OperatorMemory(features, torch.zeros(1, 8), torch.ones(1, 8))
    assert len(memory.features) == 0
    with pytest.raises(ValueError):
        OperatorMemory(features, torch.full((1, 8), torch.nan), torch.ones(1, 8))
    with pytest.raises(ValueError):
        OperatorMemory(ridge=float("nan"))
    context = initial_context("orbit")
    packet = error_packet(context)
    state, _, changed = accept_correction(context, np.full(4, np.nan), packet)
    assert not changed
    np.testing.assert_allclose(state, rk4_step(context))


def test_model_convex_blend_stop_gradient_and_precision(tmp_path):
    data = tiny_training()
    model = build_model(data, seed=104)
    ids = data["query"]
    features, proposals, basis, future = [
        torch.tensor(data[name][ids]) for name in ("features", "proposals", "basis", "targets")
    ]
    output = model(features, proposals, basis)
    expected = (
        (1 - output["memory_gate"]) * output["neural_response"]
        + output["memory_gate"] * output["memory_response"]
    ) * features[:, 8:16]
    torch.testing.assert_close(output["response"], expected)
    assert output["prediction"].dtype == torch.float64
    loss, _ = model.objective(features, proposals, basis, future)
    loss.backward()
    assert all(p.grad is None for p in model.targets.parameters())
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoders[0].parameters()
    )
    assert all(p.dtype == torch.float64 for p in model.parameters())
    before = [p.detach().clone() for p in model.targets.parameters()]
    with torch.no_grad():
        for p in model.encoders.parameters():
            p.add_(0.01)
    model.update_targets()
    for previous, online, target in zip(
        before, model.encoders.parameters(), model.targets.parameters(), strict=True
    ):
        torch.testing.assert_close(target, previous * 0.99 + online * 0.01)
    model.save(tmp_path / "model.pt")
    restored = load_physics_model(tmp_path / "model.pt")
    assert isinstance(restored, MemoryJEPA)
    torch.testing.assert_close(
        model(features, proposals, basis)["prediction"],
        restored(features, proposals, basis)["prediction"],
    )


def test_training_preserves_support_and_equal_data_update_budget():
    torch.set_num_threads(2)
    data = tiny_training()
    model = build_model(data, 104)
    memory_before = model.engrams.features.clone()
    training = fit(model, data, epochs=1, seed=104, batch_size=8)
    torch.testing.assert_close(model.engrams.features, memory_before)
    eligible = np.linalg.norm(data["basis"][data["support"]], axis=-1) >= model.config.error_floor
    np.testing.assert_array_equal(
        memory_before.numpy(), data["features"][data["support"]][eligible]
    )
    equal = build_model(data, 104, memory=False)
    baseline = fit(equal, data, epochs=1, seed=104, batch_size=8, equal_data=True)
    assert len(equal.engrams.features) == 0
    assert baseline["optimizer_updates"] == training["optimizer_updates"]
    assert baseline["accessible_training_examples"] == 45
    result, trace = predict_memory_context(model, initial_context("oscillator"))
    assert np.isfinite(result.state).all()
    assert result.trace[0]["rhs_evaluations"] == 8
    assert len(trace) == 2


def test_v3_experiment_freezes_models_and_retains_comparators(tmp_path):
    report = train_memory(
        tmp_path,
        epochs=1,
        samples_per_system=9,
        seeds=[104],
        batch_size=8,
        evaluation_samples=2,
        rollout_steps=2,
        initial_conditions=1,
    )
    assert (tmp_path / "training_complete.json").exists()
    run = report["runs"][0]
    assert set(run["variants"]) == {"full", "no_memory", "no_memory_equal_data", "no_communication"}
    assert "rk4_two_half_steps" in run["variants"]["full"]["test"]["normalized_rmse"]
    assert "rk4_richardson" in run["variants"]["full"]["test"]["normalized_rmse"]
    assert (tmp_path / "seed_104" / "test_predictions.npz").exists()
    assert len(run["rollouts"]) == 5


def test_published_v3_checkpoint_matches_manifest_and_runs_all_families():
    from rsi_physics.systems import FAMILIES

    directory = Path(__file__).resolve().parents[1] / "checkpoints"
    manifest = json.loads((directory / "memory_v3_manifest.json").read_text())
    checkpoint = directory / manifest["filename"]
    assert checkpoint.stat().st_size == manifest["bytes"]
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == manifest["sha256"]
    model = MemoryJEPA.load(checkpoint)
    assert len(model.engrams.features) == manifest["retained_engrams"]
    for family in FAMILIES:
        result, messages = predict_memory_context(model, initial_context(family))
        assert np.isfinite(result.state).all()
        assert result.score <= result.initial_score
        assert len(messages) == 2
