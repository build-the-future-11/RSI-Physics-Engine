import numpy as np
import pytest

from rsi_physics.physics import rk4_step
from rsi_physics.simulation import initial_context, simulate
from rsi_physics.systems import (
    FAMILIES,
    DynamicalSystem,
    DynamicsContext,
    dynamics_score,
    reference_step,
)


@pytest.mark.parametrize("family", FAMILIES)
def test_dimension_aware_solvers_and_independent_reference(family):
    pytest.importorskip("scipy")
    context = initial_context(family, dt=0.04 if family != "heat" else 0.008)
    reference = reference_step(context)
    numerical = context.state.copy()
    for _ in range(100):
        numerical = rk4_step(DynamicsContext(context.system, numerical, context.dt / 100))
    np.testing.assert_allclose(numerical, reference, atol=1e-10, rtol=1e-10)
    assert context.features().shape == (26,)
    assert context.mask.sum() == context.system.dimension
    np.testing.assert_allclose(context.denormalize(context.normalize(context.state)), context.state)
    assert dynamics_score(context, reference) < 1e-4


def test_projectile_without_drag_matches_ballistics():
    pytest.importorskip("scipy")
    context = DynamicsContext(DynamicalSystem("projectile", (9.81, 0)), [1, 2, 3, 4], 0.2)
    expected = [1.6, 2 + 4 * 0.2 - 0.5 * 9.81 * 0.2**2, 3, 4 - 9.81 * 0.2]
    np.testing.assert_allclose(reference_step(context), expected, atol=1e-11)


def test_circular_gravity_orbit_and_angular_momentum():
    pytest.importorskip("scipy")
    context = initial_context("orbit", 0.3)
    y = reference_step(context)
    np.testing.assert_allclose(y, [np.cos(0.3), np.sin(0.3), -np.sin(0.3), np.cos(0.3)], atol=1e-10)
    assert abs(y[0] * y[3] - y[1] * y[2] - 1) < 1e-10
    assert abs(context.system.invariant(y) - context.system.invariant(context.state)) < 1e-10


def test_heat_eigenmode_and_decay():
    context = initial_context("heat", 0.01)
    eigenvalue = -4 * 0.08 * 81 * np.sin(np.pi / 18) ** 2
    expected = context.state * np.exp(context.dt * eigenvalue)
    result = reference_step(context)
    np.testing.assert_allclose(result, expected, atol=1e-12)
    assert context.system.invariant(result) < context.system.invariant(context.state)
    assert np.min(result) >= 0


def test_pendulum_energy_and_nonlinearity():
    pytest.importorskip("scipy")
    system = DynamicalSystem("pendulum", (9.81, 1.0, 0.0))
    context = DynamicsContext(system, [2.0, 0.5], 0.1)
    result = reference_step(context)
    assert abs(system.invariant(result) - system.invariant(context.state)) < 1e-9
    assert system.derivative([2.0, 0.0])[1] != pytest.approx(-9.81 * 2)


def test_physical_domain_validation():
    with pytest.raises(ValueError):
        DynamicsContext(DynamicalSystem("orbit", (1.0,)), [0, 0, 1, 1], 0.1)
    with pytest.raises(ValueError):
        DynamicsContext(DynamicalSystem("heat", (0.1,)), [1, 2], 0.1)
    with pytest.raises(ValueError):
        DynamicalSystem("projectile", (9.81, -0.1))


def test_heat_demo_has_all_state_components(tmp_path):
    report = simulate(tmp_path, system="heat", steps=4)
    assert len(report["component_labels"]) == 8
    assert len(report["trajectories"]["reference"][0]) == 8
    assert report["rmse"]["network"] < report["rmse"]["euler"]
    assert (tmp_path / "report.html").exists()
