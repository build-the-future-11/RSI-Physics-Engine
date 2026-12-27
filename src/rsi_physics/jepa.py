"""Small temporal JEPA-style model with engram retrieval and a supervised readout.

This is an original oscillator prototype, not a reproduction of I-JEPA/V-JEPA.
The target encoder is updated by EMA; future states never enter inference.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .agents import Proposal


@dataclass(frozen=True)
class JEPAConfig:
    latent_dim: int = 32
    hidden_dim: int = 64
    ema_decay: float = 0.99
    neighbors: int = 8
    memory_radius: float = 1.5

    def __post_init__(self):
        if min(self.latent_dim, self.hidden_dim, self.neighbors) < 1:
            raise ValueError("Model dimensions must be positive")
        if (
            not 0 <= self.ema_decay < 1
            or not np.isfinite(self.memory_radius)
            or self.memory_radius <= 0
        ):
            raise ValueError("Invalid model configuration")


class EngramJEPA(nn.Module):
    def __init__(self, config=None, memory_keys=None, memory_values=None):
        super().__init__()
        self.config = config or JEPAConfig()
        d, h = self.config.latent_dim, self.config.hidden_dim
        self.encoder = nn.Sequential(nn.Linear(6, h), nn.SiLU(), nn.Linear(h, d))
        self.target_encoder = deepcopy(self.encoder).requires_grad_(False)
        self.predictor = nn.Sequential(nn.Linear(d + 2, h), nn.SiLU(), nn.Linear(h, d))
        self.readout = nn.Sequential(nn.Linear(d + 2, h), nn.SiLU(), nn.Linear(h, 2))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        keys = (
            torch.empty(0, 6)
            if memory_keys is None
            else torch.as_tensor(memory_keys, dtype=torch.float32)
        )
        values = (
            torch.empty(0, 2)
            if memory_values is None
            else torch.as_tensor(memory_values, dtype=torch.float32)
        )
        if keys.ndim != 2 or keys.shape[1] != 6 or values.shape != (len(keys), 2):
            raise ValueError("Memory must have keys [N, 6] and residuals [N, 2]")
        if not torch.isfinite(keys).all() or not torch.isfinite(values).all():
            raise ValueError("Memory must be finite")
        self.register_buffer("memory_keys", keys.detach().clone())
        self.register_buffer("memory_values", values.detach().clone())
        self.register_buffer("feature_scale", torch.tensor([2.0, 2.0, 2.0, 0.3, 0.3, 0.25]))

    def retrieve(self, features):
        if not len(self.memory_keys):
            return features.new_zeros((len(features), 2))
        distances = torch.cdist(
            features / self.feature_scale, self.memory_keys / self.feature_scale
        )
        distances, ids = distances.topk(
            min(self.config.neighbors, len(self.memory_keys)), largest=False
        )
        weights = torch.exp(-distances.square() / 0.25) * (distances <= self.config.memory_radius)
        residual = (self.memory_values[ids] * weights.unsqueeze(-1)).sum(dim=1)
        residual = residual / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        return residual * torch.exp(-distances[:, :1].square())

    @staticmethod
    def euler(features):
        x, v, omega, damping, force, dt = features.unbind(dim=-1)
        return torch.stack(
            [x + dt * v, v + dt * (force - omega.square() * x - damping * v)], dim=-1
        )

    def forward(self, features, use_memory=True):
        if features.ndim != 2 or features.shape[1] != 6 or not torch.isfinite(features).all():
            raise ValueError("Expected finite [batch, 6] features")
        z = self.encoder(features / self.feature_scale)
        memory = self.retrieve(features) if use_memory else features.new_zeros((len(features), 2))
        prediction = z + self.predictor(torch.cat([z, memory], dim=-1))
        state = (
            self.euler(features) + memory + self.readout(torch.cat([prediction, memory], dim=-1))
        )
        return state, prediction, z

    def objective(self, features, future, use_memory=True):
        if (
            len(features) < 2
            or future.shape != (len(features), 2)
            or not torch.isfinite(future).all()
        ):
            raise ValueError("Training requires at least two samples and finite [batch, 2] futures")
        state, predicted_latent, z = self(features, use_memory=use_memory)
        with torch.no_grad():
            target_features = torch.cat([future, features[:, 2:]], dim=-1)
            target_latent = self.target_encoder(target_features / self.feature_scale)
        latent = F.mse_loss(predicted_latent, target_latent)
        state_loss = F.mse_loss(state, future)
        variance = F.relu(1 - torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)).mean()
        centered = z - z.mean(dim=0)
        covariance = centered.T @ centered / (len(z) - 1)
        off_diagonal = covariance - torch.diag_embed(covariance.diagonal())
        covariance_loss = off_diagonal.square().sum() / z.shape[1]
        loss = latent + 10 * state_loss + 0.1 * variance + 0.01 * covariance_loss
        return loss, {
            "latent": latent.detach(),
            "state": state_loss.detach(),
            "variance": variance.detach(),
            "covariance": covariance_loss.detach(),
        }

    @torch.no_grad()
    def update_target(self):
        for target, online in zip(
            self.target_encoder.parameters(), self.encoder.parameters(), strict=True
        ):
            target.lerp_(online, 1 - self.config.ema_decay)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"format_version": 1, "config": asdict(self.config), "state_dict": self.state_dict()},
            path,
        )

    @classmethod
    def load(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["format_version"] != 1:
            raise ValueError("Unsupported checkpoint version")
        state = checkpoint["state_dict"]
        model = cls(
            JEPAConfig(**checkpoint["config"]), state["memory_keys"], state["memory_values"]
        )
        model.load_state_dict(state, strict=True)
        if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
            raise ValueError("Nonfinite checkpoint tensors")
        return model.eval()


class JEPAAgent:
    name = "jepa"

    def __init__(self, model):
        self.model = model.eval()

    def propose(self, context, current):
        device = next(self.model.parameters()).device
        features = torch.as_tensor(context.features(), dtype=torch.float32, device=device)[None]
        with torch.no_grad():
            state, _, _ = self.model(features)
        return Proposal(state[0].cpu().numpy(), explanation="Engram-conditioned latent prediction")
