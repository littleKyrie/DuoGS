# Configuration defaults, YAML inheritance, path resolution, and validation.

import copy
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class DataConfig:
    source_path: str = ""
    format: str = "auto"
    frame_st: int = 0
    frame_ed: int = 100
    frame_step: int = 1
    fps: float = 30.0
    resolution: int = 1
    white_background: bool = True
    eval: bool = False
    ply_path: str = ""
    allow_random_init: bool = True
    random_points: int = 100000
    random_extent: float = 1.15

    # Use an exclusive end frame and a step expressed in original frame indices.
    @property
    def frames(self):
        return list(range(self.frame_st, self.frame_ed, self.frame_step))


@dataclass
class JointConfig:
    iterations: int = 30000
    subseq_iters: int = 6000
    joint_gs_num: int = 15000
    graph_k: int = 8
    checkpoint_every: int = 1000
    extra_args: list = field(default_factory=list)


@dataclass
class SkinConfig:
    strategy: str = "local_anchor"
    budget: int = 120000
    keyframe_stride: int = 1
    sh_degree: int = 3
    active_sh_cap: int | None = None  # Absent in V1/V2; inherit storage degree.
    seed_radius: float = 0.25
    scale_factor: float = 0.5
    position: dict = field(default_factory=dict)  # opaque, validated by selected strategy
    sigma_init: float = 0.1
    min_sigma: float = 0.0001
    max_duration: float = 1.0  # use null for the exponential duration parameterization
    marginal_gating: bool = True


@dataclass
class TrainConfig:
    v3_protocol: bool = False
    device: str = "cuda"
    seed: int = 0
    iterations: int = 30000
    warmup_steps: int = 500
    checkpoint_every: int = 1000
    log_every: int = 100
    final_lr_ratio: float = 0.01
    relocation: bool = False
    lrs: dict = field(default_factory=lambda: dict(
        sh_dc=0.0025,
        sh_rest=0.000125,
        opacity=0.025,
        times=0.00016,
        durations=0.005,
        gates=0.001
    ))
    losses: dict = field(default_factory=lambda: dict(
        l1=0.8,
        ssim=0.2,
        perceptual=0.0,
        opacity=0.001,
        scale=0.001,
        gate=0.001
    ))


@dataclass
class MemoryConfig:
    joint_cache_frames: int = 2
    mapping_cache_frames: int = 1
    query_chunk: int = 4096
    image_cache_views: int = 0


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    joints: JointConfig = field(default_factory=JointConfig)
    skins: SkinConfig = field(default_factory=SkinConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)

    def state(self):
        raw=asdict(self)
        # The historic full-config signature (including V2 binding) predates these defaults.
        if not self.train.v3_protocol and self.skins.active_sh_cap is None:
            raw['train'].pop('v3_protocol');raw['skins'].pop('active_sh_cap')
        return raw

    def validate(self):
        d, j, s, t, m = self.data, self.joints, self.skins, self.train, self.memory

        # Check types and finite values before validating cross-field constraints.
        integer_fields = (
            (d, ("frame_st", "frame_ed", "frame_step", "resolution", "random_points")),
            (j, ("iterations", "subseq_iters", "joint_gs_num", "graph_k", "checkpoint_every")),
            (s, ("budget", "keyframe_stride", "sh_degree")),
            (t, ("seed", "iterations", "warmup_steps", "checkpoint_every", "log_every")),
            (m, ("joint_cache_frames", "mapping_cache_frames", "query_chunk", "image_cache_views"))
        )
        if any(type(getattr(group, key)) is not int for group, names in integer_fields for key in names):
            raise ValueError("Frame/count/schedule configuration fields must be integers")
        if not isinstance(t.seed, int) or not 0 <= t.seed < 2**32:
            raise ValueError("seed must be in [0, 2**32)")
        for name, value in self.state().items():
            for key, item in value.items():
                if isinstance(item, (int, float)) and not isinstance(item, bool) and not math.isfinite(item):
                    raise ValueError(name + "." + key + " must be finite; use null for unbounded duration")

        # Validate frame ranges, calibration formats, and initialization settings.
        if d.frame_st < 0 or d.frame_step <= 0 or d.frame_ed <= d.frame_st or d.fps <= 0:
            raise ValueError("Invalid frame range, frame step or fps")
        if d.format not in ("auto", "colmap", "transforms") or d.resolution not in (1, 2, 4, 8):
            raise ValueError("Unsupported data format or resolution factor")
        if min(d.random_points, d.random_extent, j.iterations, j.subseq_iters, j.joint_gs_num, j.graph_k, j.checkpoint_every) <= 0:
            raise ValueError("Joint/initialization counts and scales must be positive")

        # Validate the shared skin budget, seeding, and temporal widths.
        if s.budget < 1 or s.keyframe_stride < 1 or not 0 <= s.sh_degree <= 3:
            raise ValueError("Invalid skin budget, keyframe stride or SH degree")
        if s.active_sh_cap is not None and (type(s.active_sh_cap) is not int or not 0 <= s.active_sh_cap <= s.sh_degree):
            raise ValueError('active_sh_cap must be 0..sh_degree')
        if type(t.v3_protocol) is not bool or (t.v3_protocol and (s.sh_degree != 3 or s.active_sh_cap is None)):
            raise ValueError('V3 requires SH3 storage and explicit active_sh_cap')
        if not isinstance(s.position, dict):
            raise ValueError("skins.position must be a strategy-specific mapping")
        if min(s.scale_factor, s.sigma_init, s.min_sigma) <= 0 or s.seed_radius < 0:
            raise ValueError("Skin radii and temporal widths must be positive")
        if s.sigma_init < s.min_sigma:
            raise ValueError("sigma_init must not be smaller than min_sigma")
        if s.max_duration is not None and not 0 < 6 * s.min_sigma < 6 * s.sigma_init < s.max_duration:
            raise ValueError("Require 0 < 6*min_sigma < 6*sigma_init < max_duration")

        # Validate training schedules, rates, and image supervision.
        if min(t.iterations, t.checkpoint_every, t.log_every) < 1 or t.warmup_steps < 0:
            raise ValueError("Invalid training schedule")
        if not 0 < t.final_lr_ratio <= 1 or t.relocation:
            raise ValueError("v1 requires relocation=false and 0 < final_lr_ratio <= 1")
        for name, values, required in (("lrs", t.lrs, TrainConfig().lrs), ("losses", t.losses, TrainConfig().losses)):
            if set(values) != set(required) or any(not math.isfinite(v) or v < 0 for v in values.values()):
                raise ValueError("Invalid train." + name)
        if t.losses["l1"] + t.losses["ssim"] <= 0:
            raise ValueError("At least one image reconstruction loss is required")

        # Allow disabled caches; managed CLI arguments are checked by the runner.
        if min(m.joint_cache_frames, m.mapping_cache_frames, m.image_cache_views) < 0 or m.query_chunk < 1:
            raise ValueError("Invalid CPU cache/chunk limits")
        if not isinstance(j.extra_args, list) or not all(isinstance(arg, str) for arg in j.extra_args):
            raise ValueError("joints.extra_args must be a list of CLI strings")
        return self


def merge(base, update, open_tree=False):
    result = copy.deepcopy(base)

    # Merge known fields recursively, leaving strategy-specific options open.
    for key, value in update.items():
        if key not in result and not open_tree:
            raise ValueError("Unknown configuration field: " + key)
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = merge(result[key], value, open_tree or key == "position")
        else:
            result[key] = value
    return result


def load_config(path=None, overrides=None):
    import yaml

    # Resolve inheritance relative to each YAML file and reject cycles.
    def read(filename, visited):
        filename = Path(filename).resolve()
        if filename in visited:
            raise ValueError("Configuration inheritance cycle")
        data = yaml.safe_load(filename.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError("Configuration must be a mapping")
        parent = data.pop("extends", None)
        initial = read(filename.parent / parent, visited | {filename}) if parent else asdict(Config())
        return merge(initial, data)

    # Merge defaults, inherited settings, and overrides into configuration objects.
    state = read(path, set()) if path else asdict(Config())
    state = merge(state, overrides or {})
    classes = {f.name: type(getattr(Config(), f.name)) for f in fields(Config)}
    config = Config(**{name: cls(**state[name]) for name, cls in classes.items()})

    # Resolve input paths before the final configuration checks.
    if config.data.source_path:
        config.data.source_path = str(Path(config.data.source_path).resolve())
    if config.data.ply_path:
        config.data.ply_path = str(Path(config.data.ply_path).resolve())
    return config.validate()
