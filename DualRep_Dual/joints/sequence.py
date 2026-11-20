"""Compatibility import for the former trajectory reader name."""
from DualRep_Dual.joints.joint_trajectory import FrozenJointTrajectory


class JointSequence(FrozenJointTrajectory):
    def verify(self):
        return self.verify_integrity()
