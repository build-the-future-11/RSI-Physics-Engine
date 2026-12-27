"""Version-3 error-scale-aware memory and learned peer correction in float64."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .cooperative import SPECIALISTS, mlp
from .error_geometry import accept_correction, error_packet
from .network import CorrectionResult
from .operator_memory import OperatorMemory
from .systems import FEATURE_DIM, MAX_STATE


@dataclass(frozen=True)
class MemoryJEPAConfig:
    latent_dim: int = 24
    hidden_dim: int = 48
    rounds: int = 2
    ema_decay: float = 0.99
    communication: bool = True
    memory: bool = True
    neighbors: int = 32
    ridge: float = 1e-4
    radius: float = 2.5
    error_floor: float = 1e-10

    def __post_init__(self):
        if min(self.latent_dim, self.hidden_dim, self.rounds) < 1 or not 0 <= self.ema_decay < 1:
            raise ValueError("Invalid memory-JEPA configuration")


class MemoryJEPA(nn.Module):
    def __init__(self, config=None, features=None, basis=None, corrections=None):
        super().__init__()
        self.config = config or MemoryJEPAConfig()
        d, h = self.config.latent_dim, self.config.hidden_dim
        self.engrams = OperatorMemory(
            features,
            basis,
            corrections,
            self.config.neighbors,
            self.config.ridge,
            self.config.radius,
            self.config.error_floor,
        )
        self.encoders = nn.ModuleList(mlp(FEATURE_DIM + MAX_STATE, h, d) for _ in SPECIALISTS)
        self.targets = deepcopy(self.encoders).requires_grad_(False)
        self.predictors = nn.ModuleList(mlp(2 * d + MAX_STATE, h, d) for _ in SPECIALISTS)
        self.queries = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in SPECIALISTS)
        self.keys = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in SPECIALISTS)
        self.routes = nn.Parameter(torch.zeros(3, 3))
        self.error_head = mlp(2 * d + MAX_STATE, h, MAX_STATE)
        self.memory_gate = mlp(2 * d + 2 * MAX_STATE + 3, h, 1)
        nn.init.zeros_(self.error_head[-1].weight)
        nn.init.zeros_(self.error_head[-1].bias)
        nn.init.zeros_(self.memory_gate[-1].weight)
        nn.init.constant_(self.memory_gate[-1].bias, 2.0)
        self.double()

    def forward(self, features, proposals, basis, communication=None, memory=None, retrieval=None):
        if features.ndim != 2 or features.shape[1] != FEATURE_DIM or len(features) < 1:
            raise ValueError("Invalid memory-JEPA features")
        if proposals.shape != (len(features), 3, MAX_STATE) or basis.shape != (
            len(features),
            MAX_STATE,
        ):
            raise ValueError("Invalid memory-JEPA proposals/basis")
        if not all(torch.isfinite(v).all() for v in (features, proposals, basis)):
            raise ValueError("Inputs must be finite")
        if (
            features.dtype != torch.float64
            or proposals.dtype != features.dtype
            or basis.dtype != features.dtype
        ):
            raise ValueError("Version 3 requires float64 to preserve small integration corrections")
        communicate = self.config.communication if communication is None else communication
        remember = self.config.memory if memory is None else memory
        if (communicate and not self.config.communication) or (remember and not self.config.memory):
            raise ValueError("Cannot enable a capability absent during training")
        mask = features[:, 8:16]
        magnitude = torch.linalg.vector_norm(basis, dim=-1, keepdim=True)
        amplitude = magnitude * (magnitude >= self.config.error_floor)
        direction = basis / magnitude.clamp_min(self.config.error_floor)
        encoded = torch.stack(
            [
                encoder(torch.cat([features, proposals[:, i] - features[:, :8]], -1))
                for i, encoder in enumerate(self.encoders)
            ],
            1,
        )
        peers = (
            (encoded[:, 0] + encoded[:, 1]) / 2 if communicate else torch.zeros_like(encoded[:, 2])
        )
        neural = (
            4 * torch.tanh(self.error_head(torch.cat([encoded[:, 2], peers, direction], -1))) * mask
        )
        if remember:
            response, diagnostics = (
                self.engrams.retrieve(features, basis) if retrieval is None else retrieval
            )
            if response.shape != basis.shape or diagnostics.shape != (len(features), 3):
                raise ValueError("Invalid cached retrieval")
            gate_inputs = torch.cat([encoded[:, 2], peers, response, neural, diagnostics], -1)
            gate = torch.sigmoid(self.memory_gate(gate_inputs)) * diagnostics[:, :1]
        else:
            response, diagnostics = torch.zeros_like(basis), features.new_zeros(len(features), 3)
            gate = features.new_zeros(len(features), 1)
        # One convex blend prevents the old independent peer+memory overshoot.
        corrected_response = ((1 - gate) * neural + gate * response) * mask
        anchor = proposals[:, 2] + amplitude * corrected_response
        current = torch.cat([proposals[:, :2], anchor[:, None]], 1)
        history = []
        for _ in range(self.config.rounds):
            z = torch.stack(
                [
                    encoder(torch.cat([features, current[:, i] - features[:, :8]], -1))
                    for i, encoder in enumerate(self.encoders)
                ],
                1,
            )
            q = torch.stack([module(z[:, i]) for i, module in enumerate(self.queries)], 1)
            k = torch.stack([module(z[:, i]) for i, module in enumerate(self.keys)], 1)
            attention = (
                (q @ k.transpose(1, 2)) / np.sqrt(self.config.latent_dim) + self.routes[None]
            ).softmax(-1)
            if not communicate:
                attention = torch.eye(3, dtype=features.dtype, device=features.device)[None].expand(
                    len(features), -1, -1
                )
            # The precision expert consumes peer latents above, but is not averaged
            # with lower-order states; other receivers learn their state routing.
            anchor_row = features.new_tensor([0.0, 0.0, 1.0])[None, None].expand(
                len(features), 1, -1
            )
            attention = torch.cat([attention[:, :2], anchor_row], 1)
            message = attention @ z if communicate else torch.zeros_like(z)
            latent = torch.stack(
                [
                    z[:, i] + predictor(torch.cat([z[:, i], message[:, i], corrected_response], -1))
                    for i, predictor in enumerate(self.predictors)
                ],
                1,
            )
            updated = (attention @ current) * mask[:, None]
            history.append(
                {
                    "before": current,
                    "after": updated,
                    "latent": latent,
                    "encoded": z,
                    "attention": attention,
                    "memory_gate": gate,
                    "diagnostics": diagnostics,
                }
            )
            current = updated
        return {
            "states": current,
            "prediction": anchor,
            "mean": current.mean(1),
            "response": corrected_response,
            "neural_response": neural,
            "memory_response": response,
            "memory_gate": gate,
            "diagnostics": diagnostics,
            "history": history,
        }

    def objective(self, features, proposals, basis, future, retrieval=None):
        if len(features) < 2 or future.shape != basis.shape or not torch.isfinite(future).all():
            raise ValueError("Training requires finite padded futures and at least two examples")
        output = self(features, proposals, basis, retrieval=retrieval)
        mask = features[:, 8:16]
        scale = torch.linalg.vector_norm(basis, dim=-1, keepdim=True).clamp_min(
            self.config.error_floor
        )
        target_response = (future - proposals[:, 2]) / scale
        active = torch.linalg.vector_norm(basis, dim=-1, keepdim=True) >= self.config.error_floor
        calibration = (
            F.smooth_l1_loss(output["response"], target_response, reduction="none") * mask * active
        ).sum() / (mask * active).sum().clamp_min(1)
        with torch.no_grad():
            target_input = torch.cat([future, features[:, 8:], torch.zeros_like(future)], -1)
            latent_target = torch.stack([encoder(target_input) for encoder in self.targets], 1)
        latent_loss = regularization = routing_loss = features.new_zeros(())
        for step in output["history"]:
            latent_loss = latent_loss + F.mse_loss(step["latent"], latent_target)
            z = step["encoded"]
            variance = F.relu(0.5 - torch.sqrt(z.var(0, unbiased=False) + 1e-4)).mean()
            centered = z - z.mean(0)
            covariance = torch.einsum("bad,bae->ade", centered, centered) / (len(z) - 1)
            offdiag = covariance - torch.diag_embed(covariance.diagonal(dim1=-2, dim2=-1))
            regularization = regularization + variance + 0.1 * offdiag.square().mean()
            if self.config.communication:
                with torch.no_grad():
                    errors = ((step["before"] - future[:, None]) * mask[:, None]).square().sum(-1)
                    best = errors.argmin(-1)
                selected_probability = step["attention"][:, :2].gather(
                    2, best[:, None, None].expand(-1, 2, 1)
                )
                routing_loss = routing_loss - selected_probability.clamp_min(1e-12).log().mean()
        gate_loss = features.new_zeros(())
        if self.config.memory:
            delta = (output["memory_response"] - output["neural_response"]).detach() * mask
            remaining = (target_response - output["neural_response"]).detach() * mask
            optimal = (
                (delta * remaining).sum(-1, keepdim=True)
                / delta.square().sum(-1, keepdim=True).clamp_min(1e-10)
            ).clamp(0, 1)
            gate_loss = F.mse_loss(output["memory_gate"], optimal * output["diagnostics"][:, :1])
        loss = (
            calibration
            + 0.05 * gate_loss
            + (0.02 * latent_loss + 0.005 * regularization + 0.1 * routing_loss)
            / self.config.rounds
        )
        return loss, {
            "calibration": calibration.detach(),
            "gate": gate_loss.detach(),
            "routing": routing_loss.detach(),
        }

    @torch.no_grad()
    def update_targets(self):
        for target, online in zip(
            self.targets.parameters(), self.encoders.parameters(), strict=True
        ):
            target.lerp_(online, 1 - self.config.ema_decay)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format_version": 3,
                "feature_schema": "physics-five-error-v1",
                "config": asdict(self.config),
                "specialists": list(SPECIALISTS),
                "state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (
            checkpoint["format_version"] != 3
            or checkpoint["feature_schema"] != "physics-five-error-v1"
            or checkpoint["specialists"] != list(SPECIALISTS)
        ):
            raise ValueError("Incompatible error-memory checkpoint")
        state = checkpoint["state_dict"]
        config = MemoryJEPAConfig(**checkpoint["config"])
        features = state["engrams.features"]
        if features.ndim != 2 or features.shape[1] != FEATURE_DIM:
            raise ValueError("Malformed memory feature buffer")
        if any(
            state[f"engrams.{name}"].shape != (len(features), MAX_STATE)
            for name in ("directions", "responses")
        ):
            raise ValueError("Malformed memory operator buffers")
        if any(value.dtype != torch.float64 for value in state.values()):
            raise ValueError("Version-3 checkpoint tensors must be float64")
        # Reconstruct buffers directly; normalized directions are not rescaled or refiltered.
        model = cls(config)
        for name in ("features", "directions", "responses"):
            setattr(model.engrams, name, torch.empty_like(state[f"engrams.{name}"]))
        model.load_state_dict(state, strict=True)
        if any(not torch.isfinite(v).all() for v in model.state_dict().values()):
            raise ValueError("Nonfinite error-memory checkpoint")
        return model.eval()


@torch.no_grad()
def predict_memory_context(model, context, memory=None, communication=None):
    packet = error_packet(context)
    device = next(model.parameters()).device
    features = torch.tensor(context.features()[None], dtype=torch.float64, device=device)
    proposals = torch.tensor(packet.proposals[None], dtype=torch.float64, device=device)
    basis = torch.tensor(packet.basis[None], dtype=torch.float64, device=device)
    output = model(features, proposals, basis, memory=memory, communication=communication)
    candidate = context.denormalize(output["prediction"][0].cpu().numpy())
    state, score, changed = accept_correction(context, candidate, packet)
    selected = "memory_jepa" if changed else "rk4"
    traces = [
        {
            "round": i,
            "attention": step["attention"][0].cpu().tolist(),
            "memory_gate": float(step["memory_gate"][0, 0]),
            "memory_diagnostics": step["diagnostics"][0].cpu().tolist(),
        }
        for i, step in enumerate(output["history"])
    ]
    result = CorrectionResult(
        state,
        packet.raw_score,
        score,
        score <= 1e-4,
        selected,
        model.config.rounds,
        float(output["states"][0].std(0).mean()),
        [
            {
                "agent": selected,
                "status": "accepted" if changed else "retained",
                "score": score,
                "rhs_evaluations": 8,
            }
        ],
    )
    return result, traces


def load_physics_model(path):
    """Dispatch explicitly versioned multi-system checkpoints; retain v2 compatibility."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") == 3:
        return MemoryJEPA.load(path)
    if checkpoint.get("format_version") == 2:
        from .cooperative import CooperativeJEPA

        return CooperativeJEPA.load(path)
    raise ValueError("Use simulate with a version-2 or version-3 multi-system checkpoint")
