import numpy as np
import pytest

from rsi_physics.physics import Oscillator, PhysicsContext, euler_step, physics_score, rk4_step


def test_exact_undamped_solution_and_energy():
    system = Oscillator(omega=2.0)
    state = system.exact_step([1.0, 0.0], 0.4)
    np.testing.assert_allclose(state, [np.cos(0.8), -2 * np.sin(0.8)], atol=1e-12)
    assert abs(system.energy(state) - system.energy([1.0, 0.0])) < 1e-12


@pytest.mark.parametrize("damping", [0.0, 0.3, 2.0, 4.0])
def test_exact_against_fine_rk4_and_semigroup(damping):
    system = Oscillator(omega=1.0, damping=damping, force=0.2)
    state = np.array([0.7, -0.2])
    expected = system.exact_step(state, 0.3)
    numerical = state.copy()
    for _ in range(300):
        numerical = rk4_step(PhysicsContext(system, numerical, 0.001))
    np.testing.assert_allclose(numerical, expected, atol=1e-11)
    np.testing.assert_allclose(
        system.exact_step(system.exact_step(state, 0.1), 0.2), expected, atol=1e-12
    )


def test_validator_does_not_use_exact_solution(monkeypatch):
    def forbidden(*args):
        raise AssertionError("Validator accessed evaluation oracle")

    monkeypatch.setattr(Oscillator, "exact_step", forbidden)
    context = PhysicsContext(Oscillator(), np.array([1.0, 0.2]), 0.1)
    assert physics_score(context, rk4_step(context)) < physics_score(context, euler_step(context))


@pytest.mark.parametrize(
    "state,dt", [([1.0], 0.1), ([np.nan, 0], 0.1), ([1.0, 0], 0), ([1.0, 0], -1)]
)
def test_invalid_context(state, dt):
    with pytest.raises(ValueError):
        PhysicsContext(Oscillator(), state, dt)
