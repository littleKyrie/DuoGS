"""Identify checkpoint stages without importing stage-specific models."""
from dataclasses import dataclass


JOINT_FORMAT = "DualRep_Dual-stage1-joints"
SKIN_FORMAT = "DualRep_Dual-stage2-skins"
FORMAT_TO_STAGE = {JOINT_FORMAT: "stage1", SKIN_FORMAT: "stage2"}


@dataclass(frozen=True)
class ResumeInfo:
    stage: str
    checkpoint_format: str
    schema_version: int


def identify_resume(payload):
    if not isinstance(payload, dict):
        raise ValueError("Expected a full DualRep_Dual training checkpoint, not a legacy model-only tuple")
    checkpoint_format = payload.get("format")
    if (not isinstance(checkpoint_format, str) or checkpoint_format not in FORMAT_TO_STAGE
            or type(payload.get("version")) is not int or payload["version"] != 1):
        raise ValueError(
            "Unknown or incompatible training checkpoint format; expected "
            + " or ".join(FORMAT_TO_STAGE) + " with version=1")
    return ResumeInfo(FORMAT_TO_STAGE[checkpoint_format], checkpoint_format, payload["version"])


def read_resume(path):
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    return identify_resume(payload), payload


def create_training_resume(stage, *, joint_args=None, directory=None, every=1000, resume_checkpoint=None):
    if stage == "stage1":
        from DualRep_Dual.training_resume.joint_resume import JointTrainingResume

        if joint_args is None or directory is None:
            raise ValueError("Stage1 recovery requires joint_args and a checkpoint directory")
        return JointTrainingResume(joint_args, directory, every, resume_checkpoint)
    if stage == "stage2":
        from DualRep_Dual.training_resume.skin_resume import SkinTrainingResume

        return SkinTrainingResume()
    raise ValueError("Unknown recovery stage: " + str(stage))
