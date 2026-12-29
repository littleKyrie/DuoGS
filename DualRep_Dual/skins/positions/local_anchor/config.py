# Local A/A0 settings for mapping support, bounded corrections, and regularization.

import math
from dataclasses import dataclass, field

from DualRep_Dual.utils.config import merge


@dataclass
class LocalAnchorConfig:
    offset_radius: float = 0.25
    max_log_scale: float = 0.69314718056
    max_rotation_degrees: float = 15.0
    position_bound_scale: float = 1.0
    scale_upper_bound_scale: float = 1.0
    temporal_offset_mode: str = 'none'
    temporal_basis_seed: int = 17
    background_slots: int = 0
    k: int = 8
    candidate_hops: int = 2
    candidate_limit: int = 64
    neighbor_mode: str = "dynamic"
    weight_radius: float = 1.0
    support_radius: float = 3.0
    max_blend_drift: float = 1.0
    lrs: dict = field(default_factory=lambda: dict(
        offset=0.01,
        rotation=0.001,
        scale=0.005
    ))
    loss_weights: dict = field(default_factory=lambda: dict(
        local=0.001,
        shape=0.001,
        temporal=0.001
    ))

    @classmethod
    def from_options(cls, options):
        from dataclasses import asdict
        value = cls(**merge(asdict(cls()), options))
        if type(value.background_slots) is not int or value.background_slots < 0 or (
                value.background_slots and value.temporal_offset_mode != "none"):
            raise ValueError("Invalid static budget or incompatible temporal offsets")
        if any(type(getattr(value, key)) is not int for key in ("k", "candidate_hops", "candidate_limit")):
            raise ValueError("Local graph counts must be integers")
        if value.k < 1 or value.candidate_hops < 1 or value.candidate_limit < value.k:
            raise ValueError("Candidate pool must contain at least k entries")

        # Validate the neighbor mode, spatial support, and correction bounds.
        if value.temporal_offset_mode not in ("none", "t2", "tlin", "ttie", "tstat", "tperm", "psd"):
            raise ValueError("Unknown frozen temporal basis")
        if type(value.temporal_basis_seed) is not int or not 0 <= value.temporal_basis_seed < 2**32:
            raise ValueError("Invalid private basis seed")
        if value.neighbor_mode not in ("dynamic", "fixed"):
            raise ValueError("neighbor_mode must be dynamic or fixed")
        for name in ("position_bound_scale", "scale_upper_bound_scale", "offset_radius", "weight_radius", "support_radius", "max_blend_drift"):
            item = getattr(value, name)
            if not math.isfinite(item) or item <= 0:
                raise ValueError("Invalid local anchor radius: " + name)
        if not math.isfinite(value.max_log_scale) or value.max_log_scale < 0 or not 0 <= value.max_rotation_degrees < 180:
            raise ValueError("Invalid local anchor shape bounds")

        # Learning rates and loss weights must be finite and nonnegative.
        for group in (value.lrs, value.loss_weights):
            if any(not math.isfinite(v) or v < 0 for v in group.values()):
                raise ValueError("Local learning rates and loss weights must be finite and nonnegative")
        return value
