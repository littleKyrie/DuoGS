"""Prepare an isolated sparse V1 training split with a train-only RoMa point cloud."""

import argparse
import hashlib
import math
import os
import runpy
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

from actor4_bass_v1 import END, HELD_OUT, REPO, START, VIEWS, write_json

SH_C0 = 0.28209479177387814
XYZ = ("x", "y", "z")
RGB = ("red", "green", "blue")


def read_training_calibration(source, split):
    """Validate every COLMAP record before using its original bytes in the new split."""
    sparse = source / "sparse/0"
    names = ("cameras.txt", "images.txt")
    paths = [sparse / name for name in names]
    if any(not path.resolve().is_relative_to(source) for path in paths):
        raise ValueError("Training calibration must be inside the source split")
    cameras, images = (path.read_bytes() for path in paths)
    camera_ids = set()
    for line in cameras.decode("utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 8 or fields[1] != "PINHOLE":
            raise ValueError("Expected V1 PINHOLE camera records in cameras.txt")
        camera_id = int(fields[0])
        if camera_id in camera_ids:
            raise ValueError(f"Duplicate camera ID in cameras.txt: {camera_id}")
        camera_ids.add(camera_id)

    expected = {f"{view}.png" for view in VIEWS[split]}
    heldout = {f"{view}.png" for view in HELD_OUT}
    poses, image_ids, used_cameras = {}, set(), set()
    lines = iter(images.decode("utf-8").splitlines())
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 10:
            raise ValueError("Invalid pose record in images.txt")
        image_id, camera_id, name = int(fields[0]), int(fields[8]), fields[9]
        if name in heldout:
            raise ValueError(f"Held-out camera in images.txt: {name}")
        if name not in expected or name in poses or image_id in image_ids or camera_id not in camera_ids:
            raise ValueError(f"Unexpected or duplicate V1 training camera record: {name}")

        pose = np.asarray(fields[1:8], dtype=np.float64)
        if not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[:4]), 1.0, atol=1e-4):
            raise ValueError(f"Invalid camera pose for {name}")
        poses[name] = (pose[:4], pose[4:])
        image_ids.add(image_id)
        used_cameras.add(camera_id)

        # COLMAP uses a second line of x, y, point-id triples; V1 normally leaves it blank.
        track_line = next(lines, None)
        if track_line is None or len(track_line.split()) % 3:
            raise ValueError(f"Invalid COLMAP track line for {name}")
        track = track_line.split()
        for x, y, point in zip(track[0::3], track[1::3], track[2::3]):
            float(x), float(y), int(point)

    if set(poses) != expected or used_cameras != camera_ids:
        raise ValueError(f"COLMAP camera set must exactly match V1 {split}: {sorted(expected)}")
    return dict(zip(names, (cameras, images))), poses


def load_init_points(path, kind, num_keyframes, keyframe_index, ftgs_repo):
    times = None
    if kind == "ftgspp_init_pt":
        import torch

        # FTGS++ saves a Gaussians object. Loading it requires a trusted checkpoint
        # and an importable FTGS++ installation (or source checkout and dependencies).
        add_checkout = (ftgs_repo / "ftgspp").is_dir()
        if add_checkout:
            sys.path.insert(0, str(ftgs_repo))
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        finally:
            if add_checkout:
                sys.path.pop(0)
        if isinstance(payload, dict):
            xyz, colors = payload["means"], payload["sh_0"]
            times = payload.get("times")
        else:
            xyz, colors = payload.means, payload.sh_0
            times = getattr(payload, "times", None)
        xyz = xyz.detach().numpy()
        colors = colors.detach().numpy().reshape(len(xyz), 3)
    else:
        ply = PlyData.read(path)
        if kind == "ftgspp_init_ply" and ply.text:
            raise ValueError("Expected the FTGS++ binary initialization PLY")
        vertex = ply["vertex"].data
        xyz = np.column_stack([vertex[name] for name in XYZ])
        properties = RGB if kind == "raw_points_ply" else ("f_dc_0", "f_dc_1", "f_dc_2")
        colors = np.column_stack([vertex[name] for name in properties])

    total = len(xyz)
    if kind != "raw_points_ply":
        if not total or total % num_keyframes:
            raise ValueError(f"Expected a positive vertex count divisible by {num_keyframes} keyframes, got {total}")
        per_keyframe = total // num_keyframes
        if times is not None:
            values = torch.as_tensor(times).detach().numpy()
            if values.size != total or not np.isfinite(values).all():
                raise ValueError("Expected one finite FTGS++ timestamp per vertex")
            chunk_means = values.reshape(num_keyframes, per_keyframe).mean(axis=1, dtype=np.float64)
            if (chunk_means[1:] < chunk_means[:-1]).any():
                raise ValueError("FTGS++ keyframe chunk mean times must be non-decreasing")
        begin = keyframe_index * per_keyframe
        selection = slice(begin, begin + per_keyframe)
        xyz, colors = xyz[selection], colors[selection]
    return xyz, colors, total


def filter_points(xyz, colors, poses, max_radius, verify_cheirality):
    valid = np.isfinite(xyz).all(axis=1) & np.isfinite(colors).all(axis=1)
    xyz, colors = xyz[valid], colors[valid]
    _, first = np.unique(xyz, axis=0, return_index=True)
    first.sort()
    xyz, colors = xyz[first], colors[first]
    if not len(xyz):
        raise ValueError("No finite initialization points in the selected keyframe")

    xyz64 = xyz.astype(np.float64)
    centroid = np.median(xyz64, axis=0)
    keep = np.linalg.norm(xyz64 - centroid, axis=1) <= max_radius
    radius_count = int(keep.sum())
    if verify_cheirality:
        parser = runpy.run_path(str(REPO / "scene/colmap_loader.py"))
        in_front = np.zeros(len(xyz), dtype=bool)
        for qvec, tvec in poses.values():
            rotation = parser["qvec2rotmat"](qvec)
            in_front |= (xyz64 @ rotation[2] + tvec[2]) > 0
        keep &= in_front
    if not keep.any():
        raise ValueError("No initialization points remain after filtering")

    counts = {"finite_count": int(valid.sum()), "unique_count": len(xyz), "within_radius_count": radius_count}
    return xyz[keep], colors[keep], counts


def write_points_ply(path, xyz, rgb):
    dtype = [(name, "<f4") for name in (*XYZ, "nx", "ny", "nz")] + [(name, "u1") for name in RGB]
    vertices = np.zeros(len(xyz), dtype=dtype)
    for axis, name in enumerate(XYZ):
        vertices[name] = xyz[:, axis]
    for channel, name in enumerate(RGB):
        vertices[name] = rgb[:, channel]
    PlyData([PlyElement.describe(vertices, "vertex")], text=False, byte_order="<").write(path)


def prepare(args):
    v1_data = args.v1_data.resolve()
    source = (v1_data / args.split).resolve()
    output = args.output.resolve()
    kind, init_path = next((kind, getattr(args, kind).resolve()) for kind in (
        "ftgspp_init_ply", "ftgspp_init_pt", "raw_points_ply",
    ) if getattr(args, kind) is not None)

    protected = [(v1_data / split).resolve() for split in VIEWS]
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in protected):
        raise ValueError("Choose an output directory outside the V1 source splits")
    if init_path.is_relative_to(output):
        raise ValueError("The output directory must not contain the source initialization file")
    if output.exists() and (not args.overwrite or not output.is_dir()):
        raise FileExistsError(f"Output already exists: {output}. Use --overwrite for an existing directory.")

    calibration, poses = read_training_calibration(source, args.split)
    xyz, colors, total_count = load_init_points(init_path, kind, args.num_keyframes,
                                                args.keyframe_index, args.ftgs_repo.resolve())
    raw_count = len(xyz)
    # Filter in the coordinate precision consumed by fetchPly and Stage 1.
    with np.errstate(over="ignore", invalid="ignore"):
        xyz = xyz.astype(np.float32)
    xyz, colors, counts = filter_points(xyz, colors, poses, args.max_radius, args.verify_cheirality)
    if kind != "raw_points_ply":
        colors = np.clip(colors * SH_C0 + 0.5, 0.0, 1.0) * 255.0
    rgb = np.rint(np.clip(colors, 0, 255)).astype(np.uint8)

    with init_path.open("rb") as stream:
        init_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {
        "source_split": args.split,
        "source_dataset": str(v1_data),
        "source_training_directory": str(source),
        "source_init_path": str(init_path),
        "source_init_kind": kind,
        "source_init_sha256": init_hash,
        "source_vertex_count": total_count,
        "source_frame": START if kind == "raw_points_ply" or args.keyframe_index == 0 else None,
        "num_keyframes": None if kind == "raw_points_ply" else args.num_keyframes,
        "keyframe_index": None if kind == "raw_points_ply" else args.keyframe_index,
        "raw_count": raw_count,
        **counts,
        "written_count": len(xyz),
        "xyz_min": xyz.min(axis=0).tolist(),
        "xyz_max": xyz.max(axis=0).tolist(),
        "xyz_mean": xyz.mean(axis=0, dtype=np.float64).tolist(),
        "max_radius_m": args.max_radius,
        "cheirality_checked": args.verify_cheirality,
        "camera_list": list(VIEWS[args.split]),
        "heldout_isolated": True,
        "start": START,
        "end_exclusive": END,
        "image_storage": "copy" if args.copy else "hardlink",
    }

    # Publish a complete dataset at once, and retain the prior directory if installation fails.
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    staging, previous = work / "dataset", work / "previous"
    published = False
    try:
        sparse = staging / "sparse/0"
        sparse.mkdir(parents=True)
        for name, data in calibration.items():
            (sparse / name).write_bytes(data)
        write_points_ply(sparse / "points3d.ply", xyz, rgb)

        transfer = shutil.copyfile if args.copy else os.link
        for frame in range(START, END):
            folder = staging / str(frame)
            folder.mkdir()
            for name in poses:
                original = (source / str(frame) / name).resolve(strict=True)
                if original != source / str(frame) / name:
                    raise ValueError(f"Training image path redirects outside its expected location: {original}")
                transfer(original, folder / name)
        write_json(staging / "roma_init_manifest.json", manifest)

        if output.exists():
            if not args.overwrite or not output.is_dir():
                raise FileExistsError(output)
            output.rename(previous)
        try:
            staging.rename(output)
            published = True
        except OSError:
            if previous.exists():
                previous.rename(output)
            raise
    finally:
        if published or not previous.exists():
            shutil.rmtree(work)
    print(f"Prepared {END - START} train-only {args.split} frames and {len(xyz)} RoMa points in {output}")
    return manifest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-data", type=Path, required=True, help="V1 dataset root containing ring4 and ring8")
    parser.add_argument("--split", required=True, choices=("ring4", "ring8"))
    parser.add_argument("--output", type=Path, required=True)
    init = parser.add_mutually_exclusive_group(required=True)
    init.add_argument("--ftgspp-init-ply", type=Path, help="Binary init.ply generated from this training split")
    init.add_argument("--ftgspp-init-pt", type=Path, help="Trusted FTGS++ init.pt generated from this training split")
    init.add_argument("--raw-points-ply", type=Path, help="Frame-74 XYZ/RGB PLY from this training split")
    parser.add_argument("--ftgs-repo", type=Path, default=REPO.parent / "FreeTimeGSPlusPlus",
                        help="Source checkout for deserializing FTGS++ init.pt")
    parser.add_argument("--num-keyframes", type=int, default=6)
    parser.add_argument("--keyframe-index", type=int, default=0)
    parser.add_argument("--max-radius", type=float, default=5.0, help="Maximum distance from the median, in meters")
    parser.add_argument("--verify-cheirality", action="store_true", help="Keep points in front of at least one train camera")
    parser.add_argument("--copy", action="store_true", help="Copy train images instead of hardlinking")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing prepared directory")
    args = parser.parse_args(argv)
    if not 0 <= args.keyframe_index < args.num_keyframes:
        parser.error("Use a keyframe index in [0, num-keyframes)")
    if not math.isfinite(args.max_radius) or args.max_radius <= 0:
        parser.error("--max-radius must be finite and positive")
    return args


def main(argv=None):
    prepare(parse_args(argv))


if __name__ == "__main__":
    main()
