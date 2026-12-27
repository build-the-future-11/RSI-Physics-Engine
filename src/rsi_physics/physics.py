"""A unit-mass driven, damped harmonic oscillator and independent exact solution."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Oscillator:
    omega: float = 1.0
    damping: float = 0.0
    force: float = 0.0

    def __post_init__(self):
        if not np.isfinite([self.omega, self.damping, self.force]).all():
            raise ValueError("Oscillator parameters must be finite")
        if self.omega <= 0 or self.damping < 0:
            raise ValueError("omega must be positive and damping nonnegative")

    def derivative(self, state):
        x, v = np.asarray(state, dtype=float)
        return np.array([v, self.force - self.omega**2 * x - self.damping * v])

    def energy(self, state):
        x, v = np.asarray(state, dtype=float)
        return float(0.5 * (v * v + (self.omega * x) ** 2))

    def exact_step(self, state, dt):
        """Closed-form solution used for data/evaluation, never by the validator."""
        PhysicsContext(self, state, dt)
        equilibrium = np.array([self.force / self.omega**2, 0.0])
        shifted = np.asarray(state, dtype=float) - equilibrium
        a = self.damping / 2
        q = a * a - self.omega**2
        b = np.array([[a, 1.0], [-(self.omega**2), -a]])
        if abs(q) < 1e-12:
            exp_a, exp_b = np.exp(-a * dt), dt * np.exp(-a * dt)
        elif q < 0:
            w = np.sqrt(-q)
            exp_a = np.exp(-a * dt) * np.cos(w * dt)
            exp_b = np.exp(-a * dt) * np.sin(w * dt) / w
        else:
            w = np.sqrt(q)
            fast = np.exp((-a - w) * dt)
            slow = np.exp((-a + w) * dt)
            exp_a, exp_b = (slow + fast) / 2, (slow - fast) / (2 * w)
        return equilibrium + exp_a * shifted + exp_b * (b @ shifted)


@dataclass(frozen=True)
class PhysicsContext:
    system: Oscillator
    state: np.ndarray
    dt: float

    def __post_init__(self):
        value = np.array(self.state, dtype=float, copy=True)
        if value.shape != (2,) or not np.isfinite(value).all():
            raise ValueError("state must be a finite [position, velocity] vector")
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be finite and positive")
        value.setflags(write=False)
        object.__setattr__(self, "state", value)

    def features(self):
        return np.array(
            [*self.state, self.system.omega, self.system.damping, self.system.force, self.dt],
            dtype=float,
        )


def euler_step(context):
    return context.state + context.dt * context.system.derivative(context.state)


def midpoint_step(context):
    f = context.system.derivative
    return context.state + context.dt * f(context.state + 0.5 * context.dt * f(context.state))


def rk4_step(context):
    y, dt, f = context.state, context.dt, context.system.derivative
    k1 = f(y)
    k2 = f(y + dt * k1 / 2)
    k3 = f(y + dt * k2 / 2)
    k4 = f(y + dt * k3)
    return y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def physics_score(context, candidate):
    """Hermite-Simpson dynamics and energy defects; a heuristic, not an error bound."""
    y = np.asarray(candidate, dtype=float)
    if y.shape != (2,) or not np.isfinite(y).all():
        return float("inf")
    x, h, system = context.state, context.dt, context.system
    f0, f1 = system.derivative(x), system.derivative(y)
    mid = (x + y) / 2 + h * (f0 - f1) / 8
    defect = y - x - h * (f0 + 4 * system.derivative(mid) + f1) / 6
    dynamics = np.linalg.norm(defect) / (1 + np.linalg.norm(x))
    velocities = np.array([x[1], mid[1], y[1]])
    power = system.force * velocities - system.damping * velocities**2
    work = h * np.dot([1, 4, 1], power) / 6
    energy = abs(system.energy(y) - system.energy(x) - work) / (1 + system.energy(x))
    return float(dynamics + 0.1 * energy)
