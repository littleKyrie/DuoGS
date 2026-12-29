# Learn bounded spatial corrections on top of joint-driven skin motion.

import math

import torch
from torch import nn

from DualRep_Dual.core.types import SpatialState
from DualRep_Dual.skins.positions.base import PositionStrategy
from DualRep_Dual.utils.geometry import quaternion_product, rotation_vector_quaternion
from DualRep_Dual.v3.basis import bounded, upper_bounded, local_code, make_basis
from .losses import local_regularizers
from .mapping import LocalMapping
from .config import LocalAnchorConfig


class LocalAnchor(PositionStrategy):
    strategy_id = "local_anchor"

    def __init__(self, sequence, seeds, config, memory):
        super().__init__()
        config = LocalAnchorConfig.from_options(config.position)
        self.sequence, self.seeds, self.config = sequence, seeds, config
        n = len(seeds.xyz)
        if n < 1 or seeds.xyz.shape != (n, 3) or seeds.rotations.shape != (n, 4) or seeds.spacing.shape != (n, 1):
            raise ValueError("Invalid spatial seeds")
        for value in seeds.state().values():
            tensors = value.values() if isinstance(value, dict) else [value]
            if any(v.requires_grad or v.device.type != "cpu" or not torch.isfinite(v).all() for v in tensors):
                raise ValueError("Seed construction state must be finite, frozen CPU tensors")

        # Validate strategy context against seed counts and persistent joint IDs.
        owners, refs = seeds.context.get("owners"), seeds.context.get("ref_frames")
        if owners is None or refs is None or owners.shape != (n,) or refs.shape != (n,):
            raise ValueError("local_anchor requires owners and ref_frames")
        if owners.dtype != torch.long or refs.dtype != torch.long or (owners < 0).any() or (owners >= sequence.count).any():
            raise ValueError("Invalid owner IDs")
        if any(f not in sequence.frames for f in refs.tolist()) or (seeds.spacing <= 0).any():
            raise ValueError("Invalid reference frame or spacing")

        # Only these three spatial correction groups are trainable.
        self.offset = nn.Parameter(torch.zeros((n, 3)))
        self.scale = nn.Parameter(torch.zeros((n, 3)))
        self.rotation = nn.Parameter(torch.zeros((n, 3)))
        self.register_buffer("radius", seeds.spacing.clone() * config.offset_radius)
        self.register_buffer("base_log_scales", seeds.log_scales.clone())
        # Provider/mapping/seed data are plain CPU objects, not module buffers moved by .to().
        self.basis_digest = None
        if config.temporal_offset_mode != "none":
            basis, self.basis_digest = make_basis(config.temporal_offset_mode, sequence, n, config.temporal_basis_seed)
            self.register_buffer("temporal_basis", basis, persistent=False)
            if config.temporal_offset_mode == "psd":
                self.register_buffer("temporal_owner", owners.clone(), persistent=False)
            self.temporal_coeff = nn.Parameter(torch.zeros(n, basis.shape[-1], 3))
        self.mapping = LocalMapping(sequence, seeds, config, memory)

    def evaluate(self, frame):
        mapping = self.mapping.get(frame)
        device = self.offset.device

        # Bound the local offset before transporting it into the current world frame.
        delta = self.radius / math.sqrt(3) * bounded(local_code(self, frame), self.config.position_bound_scale)
        transform = mapping.offset_transform.to(device)
        baseline = mapping.baseline.to(device)
        residual = torch.einsum("nij,nj->ni", transform, delta)
        local = torch.einsum("nji,nj->ni", mapping.owner_rotations.to(device), residual)

        # Apply rotation and scale corrections within their respective bounds.
        angle = self.rotation.tanh() * math.radians(self.config.max_rotation_degrees) / math.sqrt(3)
        q = quaternion_product(mapping.rotations.to(device), rotation_vector_quaternion(angle))
        scales = (self.base_log_scales + self.config.max_log_scale * upper_bounded(self.scale, self.config.scale_upper_bound_scale)).exp()
        return SpatialState(
            baseline + residual,
            torch.nn.functional.normalize(q, dim=-1),
            scales, baseline, local, frame
        )

    def regularizers(self, frame=None):
        terms = local_regularizers(
            bounded(local_code(self, frame), self.config.position_bound_scale) / math.sqrt(3),
            upper_bounded(self.scale, self.config.scale_upper_bound_scale),
            self.rotation.tanh() / math.sqrt(3)
        )
        return {"position/" + name: self.config.loss_weights[name] * value for name, value in terms.items()}

    @property
    def needs_neighbor(self):
        return self.config.loss_weights["temporal"] > 0

    def temporal_regularizers(self, state, neighbor):
        if neighbor is None:
            return {}

        # Compare corrections in owner-local coordinates rather than penalizing motion.
        loss = (state.local_residual - neighbor.local_residual).square().mean()
        return {"position/temporal": self.config.loss_weights["temporal"] * loss}

    def optimizer_groups(self):
        return [
            dict(params=[parameter], lr=self.config.lrs['offset' if name == 'temporal_coeff' else name], name="position." + name)
            for name, parameter in self.named_parameters() if parameter.requires_grad
        ]

    def construction_state(self):
        return {"seeds": self.seeds.state()}

    def diagnostics(self, frame):
        with torch.no_grad():
            state = self.evaluate(frame)
            mapping = self.mapping.get(frame)

            # Measure the actual offset relative to its hard bound without retaining gradients.
            relative = (state.xyz - state.baseline_xyz).norm(dim=-1) / self.radius[:, 0]
            return {
                "offset_radius_ratio_max": relative.max().item(),
                "offset_radius_ratio_mean": relative.mean().item(),
                "mapping_fallback_fraction": mapping.fallback.float().mean().item(),
                "scale_ratio_max": (self.config.max_log_scale * upper_bounded(self.scale, self.config.scale_upper_bound_scale)).exp().max().item()
            }
