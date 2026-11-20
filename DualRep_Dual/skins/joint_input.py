"""Validate frozen joints as skins input, independently of training recovery."""
import math

import torch


def validate_joint_input(joint_trajectory, data_config):
    joint_trajectory.verify_integrity()
    if joint_trajectory.frames != data_config.frames or not math.isclose(joint_trajectory.fps, data_config.fps):
        raise ValueError("Configured frames/fps differ from the joints archive")

    # Check required tensor contracts and frozen attributes with bounded frame residency.
    first = joint_trajectory.frame(joint_trajectory.frames[0])
    for frame in joint_trajectory.frames:
        value = joint_trajectory.frame(frame)
        if value.features.shape != first.features.shape:
            raise ValueError("Joint SH layout changed across the input trajectory")
        for name in ("features", "log_scales", "opacity_logits"):
            if not torch.allclose(getattr(value, name), getattr(first, name), atol=2e-5, rtol=1e-5):
                raise ValueError("Frozen joint input attribute changed: " + name)
