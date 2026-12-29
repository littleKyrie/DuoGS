# Shared tensor contracts for frozen joints, skin seeds, and frame evaluation.

from dataclasses import dataclass, fields
from typing import Dict

import torch
from torch import Tensor


@dataclass
class JointFrame:
    xyz: Tensor
    rotations: Tensor  # normalized wxyz
    log_scales: Tensor
    opacity_logits: Tensor
    features: Tensor  # N, SH coefficients, RGB
    ids: Tensor

    def validate(self):
        n = len(self.xyz)
        shapes = {
            "xyz": (n, 3),
            "rotations": (n, 4),
            "log_scales": (n, 3),
            "opacity_logits": (n, 1),
            "ids": (n,)
        }
        if n == 0:
            raise ValueError("Joint frame is empty")
        for name, shape in shapes.items():
            if tuple(getattr(self, name).shape) != shape:
                raise ValueError("Invalid joint tensor shape: " + name)

        # Check SH layout separately from position and attribute shapes.
        if self.features.ndim != 3 or self.features.shape[0] != n or self.features.shape[2] != 3:
            raise ValueError("Joint features must have shape [N,K,3]")
        degree = round(self.features.shape[1] ** 0.5) - 1
        if degree < 0 or (degree + 1) ** 2 != self.features.shape[1]:
            raise ValueError("Invalid spherical harmonic coefficient count")

        # Archive tensors must be finite, frozen, and stored on the CPU.
        for field in fields(self):
            value = getattr(self, field.name)
            if value.device.type != "cpu" or value.requires_grad or not torch.isfinite(value).all():
                raise ValueError("Joint archive tensors must be finite, frozen CPU tensors")

        # Persistent IDs and unit rotations define the cross-frame contract.
        if len(torch.unique(self.ids)) != n:
            raise ValueError("Joint IDs must be unique")
        if not torch.allclose(self.rotations.norm(dim=-1), torch.ones(n), atol=1e-4):
            raise ValueError("Joint rotations must be unit quaternions")
        return self

    def state(self):
        return {f.name: getattr(self, f.name).detach().cpu() for f in fields(self)}


@dataclass
class SkinSeeds:
    xyz: Tensor
    rotations: Tensor
    log_scales: Tensor
    opacity_logits: Tensor
    features: Tensor
    times: Tensor
    spacing: Tensor
    context: Dict[str, Tensor]  # interpreted only by the selected position strategy

    def state(self):
        return {
            f.name: (
                {k: v.detach().cpu() for k, v in self.context.items()}
                if f.name == "context" else getattr(self, f.name).detach().cpu()
            )
            for f in fields(self)
        }


@dataclass
class SpatialState:
    xyz: Tensor
    rotations: Tensor
    scales: Tensor
    baseline_xyz: Tensor
    local_residual: Tensor
    frame: int | None = None
