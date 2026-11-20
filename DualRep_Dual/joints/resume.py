"""Compatibility adapter for the former stage1 controller and format-based reader."""
from DualRep_Dual.training_resume.dispatch import read_resume as _read_resume
from DualRep_Dual.training_resume.joint_resume import (
    FORMAT, JointTrainingResume, argument_signature, joint_training_code_signature,
    camera_state, capture_gaussian, dataset_stamp, move_state, restore_cameras,
    restore_gaussian, validate_completed,
)


class JointCheckpoint(JointTrainingResume):
    def __init__(self, args, directory, every=1000, resume=None):
        super().__init__(args, directory, every, resume_checkpoint=resume)


def read_resume(path):
    info, payload = _read_resume(path)
    return info.checkpoint_format, payload
