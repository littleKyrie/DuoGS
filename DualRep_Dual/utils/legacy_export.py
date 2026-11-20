# Write original renderer/viewer metadata for baked frame PLYs.

"""Bake time-dependent skins to the original renderer/viewer's ordinary 3DGS layout."""
import argparse
import shutil
from pathlib import Path

import numpy as np

from DualRep_Dual.utils.io import atomic_json


def validate_legacy_frames(frames):
    if not frames or frames != sorted(set(frames)):
        raise ValueError("Legacy export requires increasing, unique observed frames")

    # The legacy viewer requires a uniform step; use one for a single frame.
    steps = np.diff(frames)
    if len(steps) and not np.all(steps == steps[0]):
        raise ValueError("Legacy viewer export requires a uniform frame step")
    return int(steps[0]) if len(steps) else 1


def export_legacy_metadata(directory, dataset, config, frames):
    directory = Path(directory).resolve()
    step = validate_legacy_frames(frames)
    first_ply = directory / "ckt" / f"point_cloud_{frames[0]}.ply"
    if not first_ply.is_file():
        raise FileNotFoundError("Export the frame PLYs before writing legacy metadata")
    # Match utils.camera_utils.camera_to_JSON without importing the CUDA Camera module.
    cameras = []
    for index, camera in enumerate(dataset.cameras):
        c2w = np.linalg.inv(camera.w2c)
        cameras.append(dict(
            id=index,
            img_name=Path(camera.name).stem,
            width=camera.width,
            height=camera.height,
            position=c2w[:3, 3].tolist(),
            rotation=c2w[:3, :3].tolist(),
            fx=camera.fx,
            fy=camera.fy
        ))
    atomic_json(directory / "cameras.json", cameras)

    # The original render.py reads ordinary 3DGS settings from cfg_args.
    namespace = argparse.Namespace(
        source_path=Path(config.data.source_path).resolve().as_posix(),
        model_path=directory.as_posix(),
        sh_degree=config.skins.sh_degree,
        images="images",
        resolution=config.data.resolution,
        white_background=config.data.white_background,
        data_device="cpu",
        eval=config.data.eval
    )
    (directory / "cfg_args").write_text(str(namespace), encoding="utf-8")

    # Use first-frame copies for startup and ckt for dynamic frame playback.
    shutil.copyfile(first_ply, directory / "input.ply")
    static = directory / "point_cloud" / "iteration_0" / "point_cloud.ply"
    static.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(first_ply, static)

    # Record frame indices, playback rate, and paths for the baked sequence.
    atomic_json(directory / "sequence.json", dict(
        frames=frames,
        start=frames[0],
        end_exclusive=frames[-1] + step,
        step=step,
        fps=config.data.fps,
        playback_fps=config.data.fps / step,
        point_directory=(directory / "ckt").as_posix() + "/",
        note="Baked observed frames; not the original trainable DualRep_Dual representation"
    ))
