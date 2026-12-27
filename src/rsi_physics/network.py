"""A bounded shared-state correction network with monotone validator acceptance."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .agents import Agent
from .physics import PhysicsContext, euler_step, physics_score


@dataclass
class CorrectionResult:
    state: np.ndarray
    initial_score: float
    score: float
    accepted: bool
    selected: str
    rounds: int
    disagreement: float
    trace: list[dict] = field(default_factory=list)


class CorrectionNetwork:
    def __init__(
        self,
        agents: list[Agent],
        validator: Callable = physics_score,
        max_rounds=3,
        tolerance=1e-4,
        improvement_floor=1e-12,
    ):
        names = [a.name for a in agents]
        if not agents or len(set(names)) != len(names):
            raise ValueError("Provide agents with unique names")
        if any(name in {"input", "consensus"} or not name for name in names):
            raise ValueError("Agent name is empty or reserved")
        if max_rounds < 1 or not np.isfinite([tolerance, improvement_floor]).all():
            raise ValueError("Invalid correction limits")
        if tolerance < 0 or improvement_floor < 0:
            raise ValueError("Correction limits must be nonnegative")
        self.agents, self.validator = agents, validator
        self.max_rounds, self.tolerance = max_rounds, tolerance
        self.improvement_floor = improvement_floor

    def _score(self, context, state):
        value = float(self.validator(context, state))
        if not np.isfinite(value) or value < 0:
            raise ValueError("Validator must return a finite nonnegative score")
        return value

    def correct(self, context: PhysicsContext, initial=None):
        current = np.array(
            euler_step(context) if initial is None else initial, dtype=float, copy=True
        )
        if current.shape != context.state.shape or not np.isfinite(current).all():
            raise ValueError("Invalid initial prediction")
        score = initial_score = self._score(context, current)
        selected, trace, disagreement = "input", [], 0.0
        for round_index in range(self.max_rounds):
            candidates = []
            for agent in self.agents:
                try:
                    snapshot = current.copy()
                    snapshot.setflags(write=False)
                    proposal = agent.propose(context, snapshot)
                    if proposal is None:
                        trace.append(
                            {"round": round_index, "agent": agent.name, "status": "abstained"}
                        )
                        continue
                    value = np.asarray(proposal.state, dtype=float).copy()
                    if value.shape != current.shape or not np.isfinite(value).all():
                        raise ValueError("Invalid proposal state")
                    if not np.isfinite(proposal.confidence) or not 0 < proposal.confidence <= 1:
                        raise ValueError("Confidence must be in (0, 1]")
                    candidate_score = self._score(context, value)
                    candidates.append((agent.name, value, candidate_score, proposal.confidence))
                    trace.append(
                        {
                            "round": round_index,
                            "agent": agent.name,
                            "status": "proposed",
                            "score": candidate_score,
                            "confidence": proposal.confidence,
                        }
                    )
                except Exception as exc:  # noqa: BLE001 -- isolate third-party agent failures
                    trace.append(
                        {
                            "round": round_index,
                            "agent": agent.name,
                            "status": "failed",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
            if not candidates:
                break
            values = np.stack([c[1] for c in candidates])
            disagreement = float(np.sqrt(np.mean(np.var(values, axis=0))))
            scores = np.array([c[2] for c in candidates])
            temperature = max(float(np.median(scores)), 1e-8)
            weights = np.array([c[3] for c in candidates]) * np.exp(
                -(scores - scores.min()) / temperature
            )
            consensus = np.average(values, axis=0, weights=weights)
            consensus_score = self._score(context, consensus)
            candidates.append(("consensus", consensus, consensus_score, 1.0))
            best = min(candidates, key=lambda item: item[2])
            improved = best[2] < score - self.improvement_floor
            trace.append(
                {
                    "round": round_index,
                    "agent": best[0],
                    "status": "accepted" if improved else "stopped",
                    "score": best[2],
                    "consensus_score": consensus_score,
                    "disagreement": disagreement,
                }
            )
            if not improved:
                break
            selected, current, score, _ = best
        return CorrectionResult(
            current.copy(),
            initial_score,
            score,
            score <= self.tolerance,
            selected,
            round_index + 1,
            disagreement,
            trace,
        )
