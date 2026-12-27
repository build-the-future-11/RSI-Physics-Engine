"""Local error-operator engrams; residuals are transported instead of averaged."""

import math

import torch
from torch import nn

from .systems import FAMILY_SLICE, FEATURE_DIM, MAX_STATE


class OperatorMemory(nn.Module):
    def __init__(
        self,
        features=None,
        basis=None,
        corrections=None,
        neighbors=32,
        ridge=1e-4,
        radius=2.5,
        floor=1e-10,
    ):
        super().__init__()
        if (
            neighbors < 2
            or not all(math.isfinite(v) for v in (ridge, radius, floor))
            or ridge <= 0
            or radius <= 0
            or floor <= 0
        ):
            raise ValueError("Invalid operator memory settings")
        features = (
            torch.empty(0, FEATURE_DIM, dtype=torch.float64)
            if features is None
            else torch.as_tensor(features, dtype=torch.float64)
        )
        basis = (
            torch.empty(0, MAX_STATE, dtype=torch.float64)
            if basis is None
            else torch.as_tensor(basis, dtype=torch.float64)
        )
        corrections = (
            torch.empty(0, MAX_STATE, dtype=torch.float64)
            if corrections is None
            else torch.as_tensor(corrections, dtype=torch.float64)
        )
        if (
            features.ndim != 2
            or features.shape[1] != FEATURE_DIM
            or basis.shape != (len(features), MAX_STATE)
            or corrections.shape != basis.shape
        ):
            raise ValueError("Invalid operator memory shapes")
        if not all(torch.isfinite(value).all() for value in (features, basis, corrections)):
            raise ValueError("Operator memory must be finite")
        self.neighbors, self.ridge, self.radius, self.floor = neighbors, ridge, radius, floor
        scales = torch.linalg.vector_norm(basis, dim=-1, keepdim=True)
        valid = scales[:, 0] >= floor
        # Records below the numeric signal floor are excluded, not amplified.
        self.register_buffer("features", features[valid].detach().clone())
        self.register_buffer("directions", (basis[valid] / scales[valid]).detach().clone())
        self.register_buffer("responses", (corrections[valid] / scales[valid]).detach().clone())

    def retrieve(self, features, basis):
        if (
            features.ndim != 2
            or features.shape[1] != FEATURE_DIM
            or basis.shape != (len(features), MAX_STATE)
        ):
            raise ValueError("Invalid operator query shapes")
        if not torch.isfinite(features).all() or not torch.isfinite(basis).all():
            raise ValueError("Operator queries must be finite")
        count = len(features)
        scales = torch.linalg.vector_norm(basis, dim=-1, keepdim=True)
        direction = basis / scales.clamp_min(self.floor)
        if not len(self.features):
            return torch.zeros_like(basis), features.new_zeros(count, 3)
        same = (
            features[:, FAMILY_SLICE].argmax(-1)[:, None]
            == self.features[:, FAMILY_SLICE].argmax(-1)[None]
        )
        distances = torch.cdist(features, self.features).masked_fill(~same, torch.inf)
        distances, ids = distances.topk(min(self.neighbors, len(self.features)), largest=False)
        # Query-relative weights do not attenuate a useful operator simply because
        # all nearby episodes have modest, nonzero absolute distance.
        weights = torch.exp(-distances.square()) * (distances <= self.radius)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-20)
        x, y = self.directions[ids], self.responses[ids]
        gram = x.transpose(1, 2) @ (weights[:, :, None] * x)
        rhs = x.transpose(1, 2) @ (weights[:, :, None] * y)
        identity = torch.eye(MAX_STATE, dtype=features.dtype, device=features.device)[None]
        operator = torch.linalg.solve(gram + self.ridge * identity, rhs)
        response = (direction[:, None] @ operator)[:, 0] * features[:, 8:16]
        prediction = x @ operator
        mismatch = (weights * (prediction - y).square().sum(-1)).sum(-1)
        energy = (weights * y.square().sum(-1)).sum(-1).clamp_min(1e-12)
        fit_quality = (1 - mismatch / energy).clamp(0, 1)
        effective_neighbors = 1 / weights.square().sum(-1).clamp_min(1e-20)
        available = (
            (weights.sum(-1) > 0) & (effective_neighbors >= 2) & (scales[:, 0] >= self.floor)
        )
        # The model receives diagnostics; fit quality is not a calibrated confidence interval.
        diagnostics = (
            torch.stack(
                [
                    fit_quality,
                    (effective_neighbors / self.neighbors).clamp(0, 1),
                    torch.exp(-distances[:, 0].square()),
                ],
                -1,
            )
            * available[:, None]
        )
        response = response * available[:, None]
        response = response * (
            4 / torch.linalg.vector_norm(response, dim=-1, keepdim=True).clamp_min(4)
        )
        return response, diagnostics
