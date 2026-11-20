"""Compatibility adapter; new callers use build_joint_archive and an explicit policy."""
from DualRep_Dual.joints.joint_archive import build_joint_archive


def archive_joint_plys(ply_directory, destination, frames, fps, graph_k=8, metadata=None, resume=False):
    return build_joint_archive(
        ply_directory, destination, frames, fps, graph_k, metadata,
        existing_archive_policy="reuse_or_rebuild" if resume else "error")
