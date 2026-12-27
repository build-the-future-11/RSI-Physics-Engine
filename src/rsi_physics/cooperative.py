"""Engram-JEPA specialists with learned, synchronous peer-to-peer correction."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .agents import CallableAgent, Proposal, solver_agents
from .network import CorrectionNetwork
from .physics import euler_step, midpoint_step, rk4_step
from .systems import FAMILY_SLICE, FEATURE_DIM, MAX_STATE, dynamics_score

SPECIALISTS = ("euler", "midpoint", "rk4")


def proposal_array(contexts):
    return np.stack(
        [[c.normalize(step(c)) for step in (euler_step, midpoint_step, rk4_step)] for c in contexts]
    )


@dataclass(frozen=True)
class CooperativeConfig:
    latent_dim: int = 24
    hidden_dim: int = 48
    rounds: int = 2
    ema_decay: float = 0.99
    neighbors: int = 8
    memory_radius: float = 2.5
    communication: bool = True
    memory: bool = True

    def __post_init__(self):
        if min(self.latent_dim, self.hidden_dim, self.rounds, self.neighbors) < 1:
            raise ValueError("Cooperative dimensions must be positive")
        if (
            not 0 <= self.ema_decay < 1
            or not np.isfinite(self.memory_radius)
            or self.memory_radius <= 0
        ):
            raise ValueError("Invalid cooperative model configuration")


def mlp(input_dim, hidden_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, output_dim)
    )


class CooperativeJEPA(nn.Module):
    """Each specialist has its own encoder, predictor, gates, and residual head.

    Teacher states and correction-quality labels are used only by objective().
    forward() accepts only the current context and numerical proposals.
    """

    def __init__(self, config=None, memory_keys=None, memory_values=None):
        super().__init__()
        self.config = config or CooperativeConfig()
        d, h, n = self.config.latent_dim, self.config.hidden_dim, len(SPECIALISTS)
        self.encoders = nn.ModuleList(mlp(FEATURE_DIM + MAX_STATE, h, d) for _ in range(n))
        self.targets = deepcopy(self.encoders).requires_grad_(False)
        self.queries = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(n))
        self.keys = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(n))
        self.predictors = nn.ModuleList(mlp(2 * d + MAX_STATE, h, d) for _ in range(n))
        self.peer_gates = nn.ModuleList(nn.Linear(2 * d + MAX_STATE, 1) for _ in range(n))
        self.memory_gates = nn.ModuleList(nn.Linear(2 * d + MAX_STATE, 1) for _ in range(n))
        self.repairs = nn.ModuleList(mlp(d, h, MAX_STATE) for _ in range(n))
        for gate in [*self.peer_gates, *self.memory_gates]:
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, -2.0)
        for repair in self.repairs:
            nn.init.zeros_(repair[-1].weight)
            nn.init.zeros_(repair[-1].bias)
        keys = (
            torch.empty(0, FEATURE_DIM)
            if memory_keys is None
            else torch.as_tensor(memory_keys, dtype=torch.float32)
        )
        values = (
            torch.empty(0, n, MAX_STATE)
            if memory_values is None
            else torch.as_tensor(memory_values, dtype=torch.float32)
        )
        if (
            keys.ndim != 2
            or keys.shape[1] != FEATURE_DIM
            or values.shape != (len(keys), n, MAX_STATE)
        ):
            raise ValueError("Invalid cooperative memory shape")
        if not torch.isfinite(keys).all() or not torch.isfinite(values).all():
            raise ValueError("Cooperative memory must be finite")
        self.register_buffer("memory_keys", keys.detach().clone())
        self.register_buffer("memory_values", values.detach().clone())

    def retrieve(self, features):
        count = len(features)
        if not len(self.memory_keys):
            return features.new_zeros(count, 3, MAX_STATE), features.new_zeros(count, 1, 1)
        # No retrieval across physical families, even if padded numerical states coincide.
        same_family = (
            features[:, FAMILY_SLICE].argmax(-1)[:, None]
            == self.memory_keys[:, FAMILY_SLICE].argmax(-1)[None]
        )
        distances = torch.cdist(features, self.memory_keys).masked_fill(~same_family, torch.inf)
        distances, ids = distances.topk(
            min(self.config.neighbors, len(self.memory_keys)), largest=False
        )
        weights = torch.exp(-distances.square()) * (distances <= self.config.memory_radius)
        residual = (self.memory_values[ids] * weights[:, :, None, None]).sum(1)
        residual = residual / weights.sum(1)[:, None, None].clamp_min(1e-12)
        confidence = torch.exp(-distances[:, 0].square())[:, None, None]
        confidence = confidence * (distances[:, :1, None] <= self.config.memory_radius)
        return residual, confidence

    def forward(self, features, proposals, communication=None, memory=None):
        if features.ndim != 2 or features.shape[1] != FEATURE_DIM or len(features) < 1:
            raise ValueError("Invalid cooperative context shape")
        if proposals.shape != (len(features), 3, MAX_STATE):
            raise ValueError("Expected [batch, 3 specialists, 8 state components]")
        if not torch.isfinite(features).all() or not torch.isfinite(proposals).all():
            raise ValueError("Cooperative inputs must be finite")
        communicate = self.config.communication if communication is None else communication
        remember = self.config.memory if memory is None else memory
        if communicate and not self.config.communication:
            raise ValueError("Checkpoint was trained without communication")
        if remember and not self.config.memory:
            raise ValueError("Checkpoint was trained without memory")
        mask = features[:, 8:16][:, None]
        current = proposals * mask
        residual, confidence = (
            self.retrieve(features)
            if remember
            else (
                features.new_zeros(len(features), 3, MAX_STATE),
                features.new_zeros(len(features), 1, 1),
            )
        )
        remembered_states = proposals + residual
        history = []
        for _ in range(self.config.rounds):
            z = torch.stack(
                [
                    encoder(torch.cat([features, current[:, i] - features[:, :8]], -1))
                    for i, encoder in enumerate(self.encoders)
                ],
                1,
            )
            queries = torch.stack([module(z[:, i]) for i, module in enumerate(self.queries)], 1)
            keys = torch.stack([module(z[:, i]) for i, module in enumerate(self.keys)], 1)
            logits = (queries @ keys.transpose(1, 2)) / np.sqrt(self.config.latent_dim)
            logits = logits.masked_fill(
                torch.eye(3, device=features.device, dtype=torch.bool)[None], -1e9
            )
            attention = logits.softmax(-1) if communicate else torch.zeros_like(logits)
            message = attention @ z
            peer_states = attention @ current if communicate else current
            memory_delta = (remembered_states - current) * confidence * mask
            predicted, peer_gates, memory_gates, repairs = [], [], [], []
            for i in range(3):
                inputs = torch.cat([z[:, i], message[:, i], memory_delta[:, i]], -1)
                latent = z[:, i] + self.predictors[i](inputs)
                predicted.append(latent)
                peer_gates.append(
                    torch.sigmoid(self.peer_gates[i](inputs))
                    if communicate
                    else torch.zeros_like(inputs[:, :1])
                )
                memory_gates.append(
                    torch.sigmoid(self.memory_gates[i](inputs))
                    if remember
                    else torch.zeros_like(inputs[:, :1])
                )
                repairs.append(
                    0.1 * features[:, -1:].square() * torch.tanh(self.repairs[i](latent))
                )
            pg, mg = torch.stack(peer_gates, 1), torch.stack(memory_gates, 1)
            peer_delta = (peer_states - current) * mask
            updated = (
                current + pg * peer_delta + mg * memory_delta + torch.stack(repairs, 1)
            ) * mask
            history.append(
                {
                    "before": current,
                    "after": updated,
                    "latent": torch.stack(predicted, 1),
                    "encoded": z,
                    "attention": attention,
                    "peer_gate": pg,
                    "memory_gate": mg,
                    "peer_delta": peer_delta,
                    "memory_delta": memory_delta,
                }
            )
            current = updated
        return {"states": current, "mean": current.mean(1), "history": history}

    def objective(self, features, proposals, future):
        if (
            len(features) < 2
            or future.shape != (len(features), MAX_STATE)
            or not torch.isfinite(future).all()
        ):
            raise ValueError("Expected at least two samples and finite padded future states")
        output = self(features, proposals)
        mask = features[:, 8:16][:, None]
        denominator = mask.sum(-1).clamp_min(1)
        with torch.no_grad():
            target_features = torch.cat([future, features[:, 8:]], -1)
            target_input = torch.cat([target_features, torch.zeros_like(future)], -1)
            target = torch.stack([encoder(target_input) for encoder in self.targets], 1)
        state_loss = latent_loss = regularization = teaching = features.new_zeros(())
        for step in output["history"]:
            error = (step["after"] - future[:, None]) * mask
            state_loss = state_loss + (error.square().sum(-1) / denominator).mean()
            latent_loss = latent_loss + F.mse_loss(step["latent"], target)
            z = step["encoded"]
            variance = F.relu(0.5 - torch.sqrt(z.var(0, unbiased=False) + 1e-4)).mean()
            centered = z - z.mean(0)
            covariance = torch.einsum("bad,bae->ade", centered, centered) / (len(z) - 1)
            offdiag = covariance - torch.diag_embed(covariance.diagonal(dim1=-2, dim2=-1))
            regularization = regularization + variance + 0.1 * offdiag.square().mean()
            remaining = (future[:, None] - step["before"]).detach() * mask
            if self.config.communication:
                delta = step["peer_delta"].detach()
                optimal = (
                    (remaining * delta).sum(-1, keepdim=True)
                    / delta.square().sum(-1, keepdim=True).clamp_min(1e-10)
                ).clamp(0, 1)
                teaching = teaching + F.mse_loss(step["peer_gate"], optimal)
                errors = (remaining.square().sum(-1) / denominator).detach()
                peer_errors = errors[:, None].expand(-1, 3, -1)
                scale = errors.mean(-1)[:, None, None].clamp_min(1e-8)
                labels = (
                    (-peer_errors / (0.1 * scale))
                    .masked_fill(torch.eye(3, device=features.device, dtype=torch.bool)[None], -1e9)
                    .softmax(-1)
                )
                teaching = (
                    teaching - (labels * step["attention"].clamp_min(1e-8).log()).sum(-1).mean()
                )
            if self.config.memory:
                delta = step["memory_delta"].detach()
                optimal = (
                    (remaining * delta).sum(-1, keepdim=True)
                    / delta.square().sum(-1, keepdim=True).clamp_min(1e-10)
                ).clamp(0, 1)
                teaching = teaching + F.mse_loss(step["memory_gate"], optimal)
        loss = (
            100 * state_loss + 0.05 * latent_loss + 0.01 * regularization + 0.01 * teaching
        ) / self.config.rounds
        return loss, {
            "state": state_loss.detach(),
            "latent": latent_loss.detach(),
            "teaching": teaching.detach(),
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
                "format_version": 2,
                "feature_schema": "physics-five-v1",
                "specialists": list(SPECIALISTS),
                "config": asdict(self.config),
                "state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (
            checkpoint["format_version"] != 2
            or checkpoint["feature_schema"] != "physics-five-v1"
            or checkpoint["specialists"] != list(SPECIALISTS)
        ):
            raise ValueError("Incompatible cooperative checkpoint")
        state = checkpoint["state_dict"]
        model = cls(
            CooperativeConfig(**checkpoint["config"]), state["memory_keys"], state["memory_values"]
        )
        model.load_state_dict(state, strict=True)
        if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
            raise ValueError("Nonfinite checkpoint tensors")
        return model.eval()


def select_prediction(context, learned_states):
    """Keep raw numerical specialists available as fallbacks to learned messages."""
    agents = solver_agents()
    for name, state in zip(SPECIALISTS, learned_states, strict=True):
        value = context.denormalize(state)
        agents.append(
            CallableAgent(f"learned_{name}", lambda c, current, value=value: Proposal(value))
        )
    mean = context.denormalize(np.mean(learned_states, axis=0))
    agents.append(CallableAgent("learned_mean", lambda c, current: Proposal(mean)))
    return CorrectionNetwork(agents, validator=dynamics_score, max_rounds=1).correct(context)


@torch.no_grad()
def predict_context(model, context, communication=None, memory=None):
    device = next(model.parameters()).device
    features = torch.tensor(context.features()[None], dtype=torch.float32, device=device)
    proposals = torch.tensor(proposal_array([context]), dtype=torch.float32, device=device)
    result = model(features, proposals, communication=communication, memory=memory)
    states = result["states"][0].cpu().numpy()
    trace = [
        {
            "round": i,
            "attention": step["attention"][0].cpu().tolist(),
            "peer_gates": step["peer_gate"][0, :, 0].cpu().tolist(),
            "memory_gates": step["memory_gate"][0, :, 0].cpu().tolist(),
        }
        for i, step in enumerate(result["history"])
    ]
    return select_prediction(context, states), trace
