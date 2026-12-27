"""Small independent specialists connected through a shared proposal protocol."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .physics import PhysicsContext, euler_step, midpoint_step, rk4_step


@dataclass(frozen=True)
class Proposal:
    state: np.ndarray
    confidence: float = 1.0
    explanation: str = ""


class Agent(Protocol):
    name: str

    def propose(self, context: PhysicsContext, current: np.ndarray) -> Proposal | None: ...


@dataclass
class CallableAgent:
    """Adapter for a local model or a client callable with its own network timeout."""

    name: str
    function: Callable[[PhysicsContext, np.ndarray], Proposal | None]

    def propose(self, context, current):
        return self.function(context, current)


def solver_agents():
    return [
        CallableAgent("euler", lambda context, current: Proposal(euler_step(context))),
        CallableAgent("midpoint", lambda context, current: Proposal(midpoint_step(context))),
        CallableAgent("rk4", lambda context, current: Proposal(rk4_step(context))),
    ]


class EnergyAgent:
    name = "energy"

    def propose(self, context, current):
        system = context.system
        if system.force != 0 or system.damping != 0:
            return None
        target, actual = system.energy(context.state), system.energy(current)
        if actual <= 0:
            return None
        return Proposal(
            current * np.sqrt(target / actual), explanation="Conserved-energy projection"
        )


class MemoryAgent:
    name = "engram"

    def __init__(self, memory):
        self.memory = memory

    def propose(self, context, current):
        residual, confidence = self.memory.retrieve(context.features())
        if confidence == 0:
            return None
        return Proposal(euler_step(context) + residual, confidence, "Observed residual retrieval")
