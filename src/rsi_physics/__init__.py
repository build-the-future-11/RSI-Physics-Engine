"""RSI Physics Engine: bounded correction, explicit evidence, episodic memory."""

from .network import CorrectionNetwork, CorrectionResult
from .physics import Oscillator, PhysicsContext
from .systems import DynamicalSystem, DynamicsContext

__all__ = [
    "CorrectionNetwork",
    "CorrectionResult",
    "Oscillator",
    "PhysicsContext",
    "DynamicalSystem",
    "DynamicsContext",
]
__version__ = "0.3.0"
