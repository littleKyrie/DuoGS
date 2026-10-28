# Distribute the skin budget across seed times and sample near owner joints.

import math

import torch

from DualRep.core.types import SkinSeeds
from DualRep.utils.geometry import quaternion_matrix


@torch.no_grad()
def initialize_skins(sequence, config, seed=0):
    frames = sequence.frames[::config.keyframe_stride]
    if frames[-1] != sequence.frames[-1]:
        frames.append(sequence.frames[-1])
    if config.budget < len(frames):
        raise ValueError("Skin budget must cover every selected seed frame")

    # Use a separate CPU RNG and share the total budget across selected times.
    graph, _ = sequence.graph()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    result = {k: [] for k in ("xyz", "rotations", "log_scales", "opacity_logits", "features", "times", "spacing")}
    owners, references = [], []
    for index, frame_id in enumerate(frames):
        frame = sequence.frame(frame_id)
        count = config.budget // len(frames) + int(index < config.budget % len(frames))

        # Spread owners through random permutations, repeating joints when needed.
        owner = torch.cat([
            torch.randperm(sequence.count, generator=generator)
            for _ in range(math.ceil(count / sequence.count))
        ])[:count]

        # Keep reference neighbor IDs but measure distances at the seed frame.
        if graph.shape[1]:
            spacing_all = (frame.xyz[torch.from_numpy(graph)] - frame.xyz[:, None]).norm(dim=-1).median(-1).values.clamp_min(1e-5)
        else:
            spacing_all = frame.log_scales.exp().mean(-1).clamp_min(1e-5)
        spacing = spacing_all[owner, None]

        # Sample uniformly inside an owner-centered ball scaled by local spacing.
        directions = torch.randn((count, 3), generator=generator)
        directions = torch.nn.functional.normalize(directions, dim=-1)
        radius = torch.rand((count, 1), generator=generator).pow(1 / 3) * config.seed_radius * spacing
        xyz = frame.xyz[owner] + directions * radius

        # Copy available SH channels and initialize the remaining attributes locally.
        channels = (config.sh_degree + 1) ** 2
        features = torch.zeros((count, channels, 3))
        used = min(channels, frame.features.shape[1])
        features[:, :used] = frame.features[owner, :used]
        values = dict(
            xyz=xyz,
            rotations=frame.rotations[owner].clone(),
            log_scales=torch.minimum(
                frame.log_scales[owner].exp(), spacing.expand(-1, 3)
            ).mul(config.scale_factor).clamp_min(1e-7).log(),
            opacity_logits=frame.opacity_logits[owner].clone(),
            features=features,
            times=torch.full((count, 1), sequence.time(frame_id)),
            spacing=spacing
        )

        # Merge all seed times while retaining fixed owners and spatial reference frames.
        for name, value in values.items():
            result[name].append(value)
        owners.append(owner)
        references.append(torch.full((count,), frame_id, dtype=torch.long))
    return SkinSeeds(
        **{k: torch.cat(v) for k, v in result.items()},
        context={"owners": torch.cat(owners), "ref_frames": torch.cat(references)}
    )
