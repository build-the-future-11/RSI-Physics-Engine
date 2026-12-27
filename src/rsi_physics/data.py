"""Synthetic independent transitions, with explicit, disjoint RNG seeds per split."""

import numpy as np

from .memory import EngramMemory
from .physics import Oscillator, PhysicsContext, euler_step

FEATURE_SCALE = [2.0, 2.0, 2.0, 0.3, 0.3, 0.25]


def sample_transitions(count, seed):
    if count < 1:
        raise ValueError("count must be positive")
    rng = np.random.default_rng(seed)
    contexts, targets = [], []
    for _ in range(count):
        system = Oscillator(
            omega=rng.uniform(0.5, 2), damping=rng.uniform(0, 0.3), force=rng.uniform(-0.3, 0.3)
        )
        context = PhysicsContext(system, rng.uniform(-2, 2, size=2), rng.uniform(0.03, 0.25))
        contexts.append(context)
        targets.append(system.exact_step(context.state, context.dt))
    return contexts, np.stack(targets)


def build_memory(contexts, targets, capacity=4096):
    if len(contexts) != len(targets):
        raise ValueError("Contexts and targets must have equal lengths")
    memory = EngramMemory(capacity=capacity, scale=FEATURE_SCALE)
    for context, target in zip(contexts, targets, strict=True):
        memory.observe(context.features(), euler_step(context), target)
    return memory
