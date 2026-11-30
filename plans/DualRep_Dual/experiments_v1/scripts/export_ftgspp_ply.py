"""Bake the trained FreeTimeGS++ checkpoints into DuoGS-compatible frame PLYs."""

import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))


def export_frames(run, output, requested=None, device="cuda:0"):
    import torch
    import torch.nn.functional as functional

    from ftgspp.data.utils import MultiViewData
    from ftgspp.models import Gaussians
    from ftgspp.utils import Config

    from DualRep_Dual.utils.io import atomic_json, write_gaussian_ply

    config = Config.load(run / "config.toml")
    dataset = MultiViewData.load_memmap(config.data.memmap_path)
    dataset = dataset.at(config.data.frames.into_slice())
    timestamps = {}
    for i in range(dataset.num_frames):
        view = dataset[i, 0]
        timestamps[int(view.frame)] = float(view.time.item())
    frames = list(timestamps) if requested is None else requested
    if not frames or len(set(frames)) != len(frames) or any(f not in timestamps for f in frames):
        raise ValueError("Select distinct frame IDs from the trained sequence")

    device = torch.device(device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    checkpoint = run / "gaussians.pt"
    model = Gaussians.load(checkpoint, map_location="cpu").to(device).eval()

    with torch.inference_mode():
        features = torch.cat((model.sh_0, model.sh_n), dim=1).cpu()
        if features.shape[1] > 16:
            raise ValueError("The DuoGS evaluator supports at most degree-3 spherical harmonics")
        # DuoGS's evaluator expects degree 3. Zero padding preserves lower-degree color.
        features = functional.pad(features, (0, 0, 0, 16 - features.shape[1]))
        rotations = model.quats.detach().cpu()
        scales = model.scales.detach().cpu()
        output.mkdir(parents=True, exist_ok=False)
        for frame in sorted(frames):
            t = torch.tensor([[timestamps[frame]]], device=model.means.device, dtype=model.means.dtype)
            xyz = model.means_t(t, velocity_chunk_size=config.train.memory.velocity_chunk_size)
            opacity_logits = torch.logit(model.opacities_t(t).clamp(1e-7, 1 - 1e-7))
            write_gaussian_ply(
                output / f"point_cloud_{frame}.ply", xyz, rotations, scales, opacity_logits, features
            )

    atomic_json(output / "export.json", {
        "checkpoint": str(checkpoint.resolve()),
        "fps": config.data.fps,
        "frame_times_seconds": {frame: timestamps[frame] for frame in sorted(frames)},
        "sh_degree": 3,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="FTGS++ run with config.toml and gaussians.pt")
    parser.add_argument("--output", type=Path, required=True, help="New directory for standard Gaussian PLYs")
    parser.add_argument("--frames", nargs="+", type=int, help="Observed frame IDs. Default: all trained frames")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    export_frames(args.run, args.output, args.frames, args.device)


if __name__ == "__main__":
    main()

