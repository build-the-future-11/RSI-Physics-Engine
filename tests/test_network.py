import numpy as np
import pytest

from rsi_physics.agents import CallableAgent, EnergyAgent, MemoryAgent, Proposal, solver_agents
from rsi_physics.memory import EngramMemory
from rsi_physics.network import CorrectionNetwork
from rsi_physics.physics import Oscillator, PhysicsContext, euler_step


def test_closed_loop_correction_improves_euler():
    system = Oscillator(1.2)
    corrected = baseline = np.array([1.0, 0.0])
    network = CorrectionNetwork([*solver_agents(), EnergyAgent()])
    for _ in range(100):
        result = network.correct(PhysicsContext(system, corrected, 0.1))
        assert result.score <= result.initial_score
        assert result.rounds <= 3
        corrected = result.state
        baseline = euler_step(PhysicsContext(system, baseline, 0.1))
    exact = system.exact_step([1.0, 0.0], 10.0)
    assert np.linalg.norm(corrected - exact) < np.linalg.norm(baseline - exact) * 0.01


def test_failed_invalid_and_worse_agents_cannot_corrupt_input():
    def broken(context, current):
        raise RuntimeError("offline")

    agents = [
        CallableAgent("offline", broken),
        CallableAgent("nan", lambda c, x: Proposal(np.array([np.nan, 0.0]))),
        CallableAgent("bad_confidence", lambda c, x: Proposal(x, 2)),
        CallableAgent("worse", lambda c, x: Proposal(np.array([100.0, 100.0]))),
    ]
    context = PhysicsContext(Oscillator(), [1.0, 0.0], 0.1)
    result = CorrectionNetwork(agents).correct(context)
    np.testing.assert_equal(result.state, euler_step(context))
    assert not result.accepted
    assert len([row for row in result.trace if row["status"] == "failed"]) == 3


def test_agent_snapshot_is_readonly_and_memory_not_updated():
    memory = EngramMemory()

    def mutate(c, state):
        state[0] = 9
        return Proposal(state)

    context = PhysicsContext(Oscillator(), [1.0, 0.0], 0.1)
    result = CorrectionNetwork(
        [CallableAgent("mutator", mutate), MemoryAgent(memory), *solver_agents()]
    ).correct(context)
    assert any(row["status"] == "failed" for row in result.trace)
    assert memory.size == 0
    np.testing.assert_equal(context.state, [1.0, 0.0])


def test_duplicate_names_rejected():
    with pytest.raises(ValueError):
        CorrectionNetwork([EnergyAgent(), EnergyAgent()])
