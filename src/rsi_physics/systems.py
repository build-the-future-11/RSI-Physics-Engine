"""Five autonomous physics systems sharing dimension-aware integration interfaces."""

from dataclasses import dataclass

import numpy as np

from .physics import Oscillator

FAMILIES = ("oscillator", "pendulum", "projectile", "orbit", "heat")
MAX_STATE = 8
FEATURE_DIM = 26
FAMILY_SLICE = slice(16, 21)
DIMENSIONS = dict(zip(FAMILIES, (2, 2, 4, 4, 8), strict=True))
STATE_SCALES = {
    "oscillator": (2.0, 2.0),
    "pendulum": (3.0, 3.0),
    "projectile": (5.0, 5.0, 5.0, 5.0),
    "orbit": (2.0, 2.0, 2.0, 2.0),
    "heat": (1.0,) * 8,
}
PARAMETER_SCALES = {
    "oscillator": (2.0, 0.3, 0.3),
    "pendulum": (10.0, 2.0, 0.3),
    "projectile": (10.0, 0.2),
    "orbit": (2.0,),
    "heat": (0.15,),
}
TIME_SCALES = dict(zip(FAMILIES, (0.25, 0.2, 0.2, 0.2, 0.012), strict=True))


@dataclass(frozen=True)
class DynamicalSystem:
    """Parameters: oscillator (ω,γ,F), pendulum (g,L,γ), projectile (g,drag),
    orbit (μ,), heat (diffusivity,). Heat has eight interior nodes and zero boundaries.
    Projectile has no ground collision; orbit excludes radii below 0.05.
    """

    kind: str
    parameters: tuple[float, ...]

    def __post_init__(self):
        if self.kind not in FAMILIES:
            raise ValueError(f"Unknown system {self.kind!r}; choose {FAMILIES}")
        p = tuple(float(v) for v in self.parameters)
        if len(p) != len(PARAMETER_SCALES[self.kind]) or not np.isfinite(p).all():
            raise ValueError("Invalid system parameters")
        if p[0] <= 0:
            raise ValueError("The leading physical parameter must be positive")
        if self.kind in {"oscillator", "projectile"} and p[1] < 0:
            raise ValueError("Damping/drag must be nonnegative")
        if self.kind == "pendulum" and (p[1] <= 0 or p[2] < 0):
            raise ValueError("Pendulum length must be positive and damping nonnegative")
        object.__setattr__(self, "parameters", p)

    @property
    def dimension(self):
        return DIMENSIONS[self.kind]

    @property
    def scale(self):
        return np.array(STATE_SCALES[self.kind])

    def derivative(self, state):
        y = np.asarray(state, dtype=float)
        if y.shape != (self.dimension,) or not np.isfinite(y).all():
            raise ValueError("Invalid physical state")
        p = self.parameters
        if self.kind == "oscillator":
            return np.array([y[1], -(p[0] ** 2) * y[0] - p[1] * y[1] + p[2]])
        if self.kind == "pendulum":
            return np.array([y[1], -p[0] / p[1] * np.sin(y[0]) - p[2] * y[1]])
        if self.kind == "projectile":
            acceleration = np.array([0.0, -p[0]]) - p[1] * np.linalg.norm(y[2:]) * y[2:]
            return np.concatenate([y[2:], acceleration])
        if self.kind == "orbit":
            radius = np.linalg.norm(y[:2])
            if radius < 0.05:
                raise ValueError("Orbit state is outside the supported radius >= 0.05 domain")
            return np.concatenate([y[2:], -p[0] * y[:2] / radius**3])
        extended = np.pad(y, 1)
        return p[0] * 81 * (extended[2:] - 2 * y + extended[:-2])

    def invariant(self, state):
        """Mechanical energy (unit mass), or thermal squared norm for heat."""
        y, p = np.asarray(state), self.parameters
        if self.kind == "oscillator":
            return 0.5 * (y[1] ** 2 + (p[0] * y[0]) ** 2) - p[2] * y[0]
        if self.kind == "pendulum":
            return 0.5 * (p[1] * y[1]) ** 2 + p[0] * p[1] * (1 - np.cos(y[0]))
        if self.kind == "projectile":
            return 0.5 * np.dot(y[2:], y[2:]) + p[0] * y[1]
        if self.kind == "orbit":
            radius = np.linalg.norm(y[:2])
            if radius < 0.05:
                raise ValueError("Orbit radius must be at least 0.05")
            return 0.5 * np.dot(y[2:], y[2:]) - p[0] / radius
        return 0.5 * np.dot(y, y)


@dataclass(frozen=True)
class DynamicsContext:
    system: DynamicalSystem
    state: np.ndarray
    dt: float

    def __post_init__(self):
        y = np.array(self.state, dtype=float, copy=True)
        if y.shape != (self.system.dimension,) or not np.isfinite(y).all():
            raise ValueError("State dimension must match the physical system")
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be finite and positive")
        self.system.derivative(y)
        y.setflags(write=False)
        object.__setattr__(self, "state", y)

    @property
    def mask(self):
        return np.arange(MAX_STATE) < self.system.dimension

    def normalize(self, state):
        state = np.asarray(state, dtype=float)
        if state.shape != self.state.shape or not np.isfinite(state).all():
            raise ValueError("Cannot normalize an invalid state")
        return np.pad(state / self.system.scale, (0, MAX_STATE - len(state)))

    def denormalize(self, padded):
        return np.asarray(padded)[: self.system.dimension] * self.system.scale

    def features(self):
        family = np.eye(len(FAMILIES))[FAMILIES.index(self.system.kind)]
        parameters = np.array(self.system.parameters) / PARAMETER_SCALES[self.system.kind]
        return np.concatenate(
            [
                self.normalize(self.state),
                self.mask.astype(float),
                family,
                np.pad(parameters, (0, 4 - len(parameters))),
                [self.dt / TIME_SCALES[self.system.kind]],
            ]
        )


def dynamics_score(context, candidate):
    """Dimension-scaled Hermite-Simpson ODE defect; does not access reference targets."""
    y = np.asarray(candidate, dtype=float)
    if y.shape != context.state.shape or not np.isfinite(y).all():
        return float("inf")
    x, h, system = context.state, context.dt, context.system
    f0, f1 = system.derivative(x), system.derivative(y)
    middle = (x + y) / 2 + h * (f0 - f1) / 8
    defect = (y - x - h * (f0 + 4 * system.derivative(middle) + f1) / 6) / system.scale
    return float(np.sqrt(np.mean(defect**2)))


def reference_step(context, rtol=1e-11, atol=1e-13):
    """Independent evaluation teacher: exact linear evolution or SciPy DOP853."""
    system, x, dt = context.system, context.state, context.dt
    if system.kind == "oscillator":
        return Oscillator(*system.parameters).exact_step(x, dt)
    if system.kind == "heat":
        matrix = (
            (np.diag(np.full(8, -2.0)) + np.diag(np.ones(7), 1) + np.diag(np.ones(7), -1))
            * system.parameters[0]
            * 81
        )
        eigenvalues, basis = np.linalg.eigh(matrix)
        return basis @ (np.exp(dt * eigenvalues) * (basis.T @ x))
    from scipy.integrate import solve_ivp

    solution = solve_ivp(
        lambda t, y: system.derivative(y),
        (0, dt),
        x,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        t_eval=[dt],
    )
    if not solution.success or solution.y.shape != (system.dimension, 1):
        raise RuntimeError(f"Reference integration failed: {solution.message}")
    return solution.y[:, -1]


def sample_context(kind, rng, ood=False):
    """IID transition context; OOD uses 1.5–2 times the training step-size range."""
    if kind == "oscillator":
        parameters = (rng.uniform(0.5, 2), rng.uniform(0, 0.3), rng.uniform(-0.3, 0.3))
        state = rng.uniform(-2, 2, 2)
        dt = rng.uniform(0.03, 0.25)
    elif kind == "pendulum":
        parameters = (9.81, rng.uniform(0.7, 2), rng.uniform(0, 0.3))
        state = np.array([rng.uniform(-2.5, 2.5), rng.uniform(-2, 2)])
        dt = rng.uniform(0.02, 0.18)
    elif kind == "projectile":
        parameters = (rng.uniform(5, 12), rng.uniform(0, 0.15))
        state = np.concatenate([rng.uniform(-2, 2, 2), rng.uniform(-4, 4, 2)])
        dt = rng.uniform(0.02, 0.2)
    elif kind == "orbit":
        mu, radius, angle = rng.uniform(0.7, 1.5), rng.uniform(0.8, 2), rng.uniform(-np.pi, np.pi)
        unit = np.array([np.cos(angle), np.sin(angle)])
        velocity = np.sqrt(mu / radius) * rng.uniform(0.8, 1.2) * np.array([-unit[1], unit[0]])
        state = np.concatenate([radius * unit, velocity])
        parameters, dt = (mu,), rng.uniform(0.02, 0.18)
    elif kind == "heat":
        parameters = (rng.uniform(0.03, 0.15),)
        state = rng.uniform(0, 1, 8)
        dt = rng.uniform(0.001, 0.012)
    else:
        raise ValueError(f"Unknown family {kind}")
    if ood:
        maximum_train_dt = {"pendulum": 0.18, "orbit": 0.18}.get(kind, TIME_SCALES[kind])
        dt = maximum_train_dt * rng.uniform(1.5, 2.0)
    return DynamicsContext(DynamicalSystem(kind, parameters), state, dt)


def sample_systems(per_system, seed, ood=False):
    if per_system < 1:
        raise ValueError("per_system must be positive")
    rng = np.random.default_rng(seed)
    contexts, targets = [], []
    for family in FAMILIES:
        for _ in range(per_system):
            context = sample_context(family, rng, ood)
            contexts.append(context)
            targets.append(context.normalize(reference_step(context)))
    return contexts, np.stack(targets)
