"""Package 3DGS frame PLYs and camera metadata for the DuoGS dynamic SIBR viewer."""

import argparse
from pathlib import Path
import shutil


def pack(model, ply, output, frames, overlay=None):
    if not frames or frames != sorted(set(frames)):
        raise ValueError("Use distinct increasing frame IDs")
    gaps = {b - a for a, b in zip(frames, frames[1:])}
    if len(gaps) > 1:
        raise ValueError("Dynamic SIBR expects a fixed step between the selected frames")

    metadata = [model / name for name in ("cfg_args", "cameras.json", "input.ply")]
    paths = [ply / f"point_cloud_{frame}.ply" for frame in frames]
    overlays = [overlay / path.name for path in paths] if overlay is not None else []
    for path in metadata + paths + overlays:
        if not path.is_file():
            raise FileNotFoundError(path)

    output.mkdir(parents=True, exist_ok=False)
    for path in metadata:
        shutil.copyfile(path, output / path.name)

    ckt = output / "ckt"
    ckt.mkdir()
    for index, path in enumerate(paths):
        destination = ckt / path.name
        if overlays:
            merge_ply(path, overlays[index], destination)
        else:
            try:
                destination.hardlink_to(path)
            except OSError:
                shutil.copyfile(path, destination)

    startup = output / "point_cloud" / "iteration_0"
    startup.mkdir(parents=True)
    shutil.copyfile(ckt / paths[0].name, startup / "point_cloud.ply")
    step = next(iter(gaps), 1)
    print(f"-start {frames[0]} -end {frames[-1] + step} --step {step}")


def merge_ply(base, overlay, destination):
    import numpy as np
    from plyfile import PlyData, PlyElement

    first = PlyData.read(base, mmap=False)["vertex"].data
    second = PlyData.read(overlay, mmap=False)["vertex"].data
    if first.dtype != second.dtype:
        raise ValueError(f"Expected matching 3DGS vertex layouts: {base} and {overlay}")
    vertices = np.concatenate((first, second))
    PlyData([PlyElement.describe(vertices, "vertex")], byte_order="<").write(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Aligned cfg_args, cameras.json, and input.ply directory")
    parser.add_argument("--ply", type=Path, required=True, help="Frame PLY directory")
    parser.add_argument("--overlay", type=Path, help="Optional second frame PLY directory in the same coordinates")
    parser.add_argument("--output", type=Path, required=True, help="New SIBR model directory")
    parser.add_argument("--frames", nargs="+", type=int, required=True)
    args = parser.parse_args()
    pack(args.model, args.ply, args.output, args.frames, args.overlay)


if __name__ == "__main__":
    main()

