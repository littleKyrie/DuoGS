# Validate joint PLY frames and commit a frozen CPU trajectory archive.

import json
from pathlib import Path

import torch

from DualRep_Dual.utils.io import atomic_json, atomic_torch, file_hash, read_gaussian_ply


def build_joint_archive(ply_directory, destination, frames, fps, graph_k=8, metadata=None, existing_archive_policy="error"):
    """Commit an index only after all frozen frame shards have been validated."""
    if existing_archive_policy not in ("error", "reuse_or_rebuild"):
        raise ValueError("Unknown existing archive policy: " + str(existing_archive_policy))
    directory, destination = Path(ply_directory), Path(destination)
    if destination.exists() and any(destination.iterdir()) and existing_archive_policy == "error":
        raise FileExistsError("Joint archive destination must be empty: " + str(destination))
    if not frames or sorted(set(frames)) != list(frames) or fps <= 0:
        raise ValueError("Frames must be nonempty, increasing and unique; fps must be positive")

    # Require all requested frames before archiving the trajectory.
    paths = [directory / f"point_cloud_{f}.ply" for f in frames]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError("Missing joint frame: " + str(path))

    # Reuse a committed archive only when configuration and source PLYs match.
    if existing_archive_policy == "reuse_or_rebuild" and (destination / "index.json").exists():
        from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
        joint_trajectory = load_joint_trajectory(destination)
        joint_trajectory.verify_integrity()
        if joint_trajectory.frames != list(frames) or joint_trajectory.fps != fps or joint_trajectory.index["graph_k"] != graph_k:
            raise ValueError("Existing archive configuration differs from requested source trajectory")
        for frame, path in zip(frames, paths):
            if joint_trajectory.records[frame]["source_sha256"] != file_hash(path):
                raise ValueError("Existing archive differs from source PLY outputs")
        return destination

    # Rebuild only owned shards; unknown content must never be overwritten or removed.
    allowed = {f"frames/frame_{frame}.pt" for frame in frames}
    allowed |= {name + ".tmp" for name in allowed} | {"index.json.tmp"}
    if destination.exists():
        for path in destination.rglob("*"):
            relative = path.relative_to(destination).as_posix()
            if path.is_symlink() or (path.is_file() and relative not in allowed) or (
                    path.is_dir() and relative != "frames"):
                raise ValueError("Unknown existing archive content: " + relative)

    # Preserve frame counts, row identities, and frozen attributes.
    records, first = [], None
    for frame_id, path in zip(frames, paths):
        frame = read_gaussian_ply(path)
        if first is None:
            first = frame
        if not torch.equal(frame.ids, first.ids) or frame.features.shape != first.features.shape:
            raise ValueError("Joint count/SH layout changed at frame " + str(frame_id))
        for name in ("features", "log_scales", "opacity_logits"):
            if not torch.allclose(getattr(frame, name), getattr(first, name), atol=2e-5, rtol=1e-5):
                raise ValueError("Frozen joint attribute changed: " + name + " at frame " + str(frame_id))

        # Save each shard atomically before recording its source and content hashes.
        relative = f"frames/frame_{frame_id}.pt"
        shard = destination / relative
        atomic_torch(shard, frame.state())
        records.append(dict(
            frame=frame_id,
            time=(frame_id - frames[0]) / fps,
            file=relative,
            sha256=file_hash(shard),
            source_sha256=file_hash(path)
        ))

    # Commit the final index only after all frame shards are ready.
    atomic_json(destination / "index.json", dict(
        format="DualRep_Dual-joints",
        version=1,
        fps=fps,
        joint_count=len(first.xyz),
        graph_k=graph_k,
        identity_provenance="DuoGS persistent PLY row order; no sorting or reassociation",
        frames=records,
        metadata=metadata or {}
    ))
    return destination
