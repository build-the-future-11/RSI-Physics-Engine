"""RSI Physics Engine: bounded correction, explicit evidence, episodic memory."""

from .network import CorrectionNetwork, CorrectionResult
from .physics import Oscillator, PhysicsContext

__all__ = ["CorrectionNetwork", "CorrectionResult", "Oscillator", "PhysicsContext"]
__version__ = "0.1.0"
