"""Bounded episodic (engram) memory. Writes require externally observed targets."""

import os
import tempfile
from pathlib import Path

import numpy as np


class EngramMemory:
    def __init__(self, capacity=4096, key_dim=6, value_dim=2, scale=None):
        if min(capacity, key_dim, value_dim) < 1:
            raise ValueError("Memory dimensions and capacity must be positive")
        self.capacity, self.key_dim, self.value_dim = capacity, key_dim, value_dim
        self.scale = np.ones(key_dim) if scale is None else np.array(scale, dtype=float)
        if self.scale.shape != (key_dim,) or not np.isfinite(self.scale).all():
            raise ValueError("Invalid key scale")
        if (self.scale <= 0).any():
            raise ValueError("Key scales must be positive")
        self.keys = np.zeros((capacity, key_dim))
        self.values = np.zeros((capacity, value_dim))
        self.size = 0
        self.cursor = 0

    def observe(self, key, prediction, observed):
        """Store observed - prediction; never call on a model's own consensus."""
        key = np.asarray(key, dtype=float)
        prediction, observed = (
            np.asarray(prediction, dtype=float),
            np.asarray(observed, dtype=float),
        )
        if key.shape != (self.key_dim,) or prediction.shape != (self.value_dim,):
            raise ValueError("Memory shape mismatch")
        if observed.shape != prediction.shape:
            raise ValueError("Observation shape mismatch")
        if not all(np.isfinite(v).all() for v in (key, prediction, observed)):
            raise ValueError("Memory only accepts finite values")
        self.keys[self.cursor] = key
        self.values[self.cursor] = observed - prediction
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.capacity, self.size + 1)

    def retrieve(self, key, k=8, max_distance=1.5):
        key = np.asarray(key, dtype=float)
        if key.shape != (self.key_dim,) or not np.isfinite(key).all():
            raise ValueError("Invalid retrieval key")
        if k < 1 or not np.isfinite(max_distance) or max_distance <= 0:
            raise ValueError("Invalid retrieval settings")
        if not self.size:
            return np.zeros(self.value_dim), 0.0
        distance = np.linalg.norm((self.keys[: self.size] - key) / self.scale, axis=1)
        ids = np.argsort(distance, kind="stable")[:k]
        ids = ids[distance[ids] <= max_distance]
        if not len(ids):
            return np.zeros(self.value_dim), 0.0
        weights = np.exp(-(distance[ids] ** 2) / 0.25)
        correction = np.average(self.values[ids], axis=0, weights=weights)
        return correction, float(np.exp(-(distance[ids[0]] ** 2)))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".npz")
        try:
            with os.fdopen(fd, "wb") as handle:
                np.savez_compressed(
                    handle,
                    keys=self.keys[: self.size],
                    values=self.values[: self.size],
                    scale=self.scale,
                    capacity=self.capacity,
                    cursor=self.cursor,
                    version=1,
                )
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != 1:
                raise ValueError("Unsupported memory version")
            keys, values = data["keys"], data["values"]
            if keys.ndim != 2 or values.ndim != 2 or len(keys) != len(values):
                raise ValueError("Malformed memory arrays")
            memory = cls(int(data["capacity"]), keys.shape[1], values.shape[1], data["scale"])
            if len(keys) > memory.capacity or not all(np.isfinite(x).all() for x in (keys, values)):
                raise ValueError("Invalid memory entries")
            cursor = int(data["cursor"])
            if not 0 <= cursor < memory.capacity or (
                len(keys) < memory.capacity and cursor != len(keys)
            ):
                raise ValueError("Invalid memory cursor")
            memory.keys[: len(keys)], memory.values[: len(keys)] = keys, values
            memory.size, memory.cursor = len(keys), cursor
            return memory
