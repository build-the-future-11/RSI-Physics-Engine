"""Reusable numerical stages and error geometry, without reference-solution access."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ErrorPacket:
    proposals: np.ndarray
    basis: np.ndarray
    initial_derivative: np.ndarray
    raw_score: float
    rhs_evaluations: int = 6


def defect(context, candidate, initial_derivative):
    x, h, f = context.state, context.dt, context.system.derivative
    endpoint = f(candidate)
    middle = (x + candidate) / 2 + h * (initial_derivative - endpoint) / 8
    return candidate - x - h * (initial_derivative + 4 * f(middle) + endpoint) / 6


def error_packet(context):
    """Four shared RK stages produce all three proposals; two more form the defect.

    Error scale is measured from the current numerical proposal, not from a target.
    """
    x, h, f = context.state, context.dt, context.system.derivative
    k1 = f(x)
    k2 = f(x + h * k1 / 2)
    k3 = f(x + h * k2 / 2)
    k4 = f(x + h * k3)
    rk4 = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    proposals = np.stack(
        [context.normalize(x + h * k1), context.normalize(x + h * k2), context.normalize(rk4)]
    )
    residual = defect(context, rk4, k1)
    basis = context.normalize(-residual)
    score = float(np.sqrt(np.mean((residual / context.system.scale) ** 2)))
    return ErrorPacket(proposals, basis, k1, score)


def accept_correction(context, candidate, packet):
    """Two fresh derivatives guard the small candidate correction; ties retain RK4."""
    candidate = np.asarray(candidate, dtype=float)
    raw = context.denormalize(packet.proposals[2])
    if candidate.shape != raw.shape or not np.isfinite(candidate).all():
        return raw, packet.raw_score, False
    try:
        residual = defect(context, candidate, packet.initial_derivative)
        score = float(np.sqrt(np.mean((residual / context.system.scale) ** 2)))
    except (ValueError, FloatingPointError):
        return raw, packet.raw_score, False
    if np.isfinite(score) and score < packet.raw_score:
        return candidate, score, True
    return raw, packet.raw_score, False


def refined_rk4(context):
    """Equal RHS-budget comparator: two half steps, eight derivative evaluations."""
    f, h = context.system.derivative, context.dt / 2

    def step(x):
        k1 = f(x)
        k2 = f(x + h * k1 / 2)
        k3 = f(x + h * k2 / 2)
        k4 = f(x + h * k3)
        return x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6

    return step(step(context.state))
