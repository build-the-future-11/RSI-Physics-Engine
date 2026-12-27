import numpy as np
import pytest

from rsi_physics.memory import EngramMemory


def test_memory_roundtrip_capacity_and_ood(tmp_path):
    memory = EngramMemory(capacity=2, key_dim=2, value_dim=1)
    np.testing.assert_equal(memory.retrieve([0, 0])[0], [0])
    for i in range(3):
        memory.observe([i, 0], [1], [i + 2])
    assert memory.size == 2
    correction, confidence = memory.retrieve([2, 0], k=1)
    np.testing.assert_equal(correction, [3])
    assert confidence == 1
    memory.save(tmp_path / "memory.npz")
    restored = EngramMemory.load(tmp_path / "memory.npz")
    np.testing.assert_equal(restored.retrieve([2, 0], k=1)[0], correction)
    assert restored.cursor == memory.cursor
    assert restored.retrieve([100, 100])[1] == 0
    restored.observe([3, 0], [0], [10])
    assert restored.size == 2


def test_memory_rejects_invalid_observations():
    memory = EngramMemory(key_dim=2, value_dim=1)
    with pytest.raises(ValueError):
        memory.observe([0, 0], [0], [np.nan])
    with pytest.raises(ValueError):
        memory.observe([0, 0], [0], [1, 2])
    assert memory.size == 0
