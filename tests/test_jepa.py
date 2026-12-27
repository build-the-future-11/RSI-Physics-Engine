import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rsi_physics.data import sample_transitions
from rsi_physics.jepa import EngramJEPA, JEPAConfig


def test_stop_gradient_ema_and_checkpoint(tmp_path):
    torch.manual_seed(3)
    model = EngramJEPA(JEPAConfig(latent_dim=8, hidden_dim=16, ema_decay=0.9))
    contexts, targets = sample_transitions(8, seed=20)
    features = torch.tensor(np.stack([c.features() for c in contexts]), dtype=torch.float32)
    future = torch.tensor(targets, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    before = [p.clone().detach() for p in model.target_encoder.parameters()]
    loss, _ = model.objective(features, future)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in model.target_encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters())
    optimizer.step()
    for prior, current in zip(before, model.target_encoder.parameters(), strict=True):
        torch.testing.assert_close(prior, current)
    model.update_target()
    for prior, online, target in zip(
        before, model.encoder.parameters(), model.target_encoder.parameters(), strict=True
    ):
        torch.testing.assert_close(target, 0.9 * prior + 0.1 * online)
    model.save(tmp_path / "model.pt")
    loaded = EngramJEPA.load(tmp_path / "model.pt")
    torch.testing.assert_close(model(features)[0], loaded(features)[0])


def test_memory_retrieval_is_used_and_abstains_when_far():
    key = torch.tensor([[1.0, 0.0, 1.0, 0.1, 0.1, 0.1]])
    residual = torch.tensor([[0.2, -0.1]])
    model = EngramJEPA(memory_keys=key, memory_values=residual)
    torch.testing.assert_close(model.retrieve(key), residual)
    torch.testing.assert_close(model(key)[0] - model(key, use_memory=False)[0], residual)
    torch.testing.assert_close(model.retrieve(key + 100), torch.zeros(1, 2))


def test_small_training_run_preserves_split_boundary(tmp_path):
    from rsi_physics.training import train

    report = train(tmp_path, epochs=2, samples=32, batch_size=8)
    assert report["memory_support_samples"] == 8
    assert report["gradient_query_samples"] == 24
    assert len(set(report["split_seeds"].values())) == 3
    assert all(np.isfinite(v) for v in report["test"]["rmse"].values())
    loaded = EngramJEPA.load(tmp_path / "model.pt")
    contexts, _ = sample_transitions(32, seed=report["seed"])
    np.testing.assert_allclose(
        loaded.memory_keys.numpy(), np.stack([c.features() for c in contexts[:8]]), rtol=1e-6
    )
