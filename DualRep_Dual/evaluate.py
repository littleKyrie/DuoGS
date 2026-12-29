# Evaluate diagnostics and reference metrics, with optional rendering and export.

"""Sequential user-run diagnostics, optional rendering/PLY export, and reference metrics."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from DualRep_Dual.evaluation.diagnostics import time_diagnostics
from DualRep_Dual.evaluation.geometry import point_cloud_errors
from DualRep_Dual.evaluation.trajectories import trajectory_errors
from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
from DualRep_Dual.training_resume.skin_resume import SkinTrainingResume
from DualRep_Dual.utils.io import atomic_json, write_gaussian_ply


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--joints", dest="joints_archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--frames", type=int, nargs="+")
    parser.add_argument("--export-ply", action="store_true")
    parser.add_argument("--export-legacy", action="store_true",
                        help="Bake ckt/ plus cfg_args/cameras.json and viewer startup PLYs")
    parser.add_argument('--eval-sh-degree', type=int, choices=(0,1,2,3), help='Lower evaluation readout only')
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--lpips", action="store_true", help="Also evaluate LPIPS when rendering; requires lpips weights")
    parser.add_argument("--split", choices=("train", "eval", "all"), default="eval")
    parser.add_argument("--source", help="Override saved image source after moving the dataset")
    parser.add_argument("--reference-trajectories", type=Path,
                        help="NPZ: frames[T], joint_ids[N], xyz[T,N,3], optional valid[T,N]")
    parser.add_argument("--surface-prediction", type=Path, help="NPZ points[N,3] from a standardized surface extraction")
    parser.add_argument("--surface-reference", type=Path, help="Independent NPZ points[N,3] in the same coordinate system")
    parser.add_argument("--distance-threshold", type=float, default=0.01)

    # Validate the device before restoring the shared model.
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    if args.render and (device.type != "cuda" or not torch.cuda.is_available()):
        raise RuntimeError("Rendering requires the DuoGS CUDA environment; diagnostics/export support CPU")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but unavailable")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)

    # Verify the joints archive before loading the skins checkpoint.
    joint_trajectory = load_joint_trajectory(args.joints_archive)
    joint_trajectory.verify_integrity()
    model, config, payload = SkinTrainingResume().load_model(args.checkpoint, joint_trajectory, device)
    model.eval()
    if args.eval_sh_degree is not None and args.eval_sh_degree > model.appearance.active_sh_cap:
        raise ValueError('Readout exceeds trained cap')
    frames = args.frames or joint_trajectory.frames
    if len(set(frames)) != len(frames) or any(f not in joint_trajectory.frames for f in frames):
        raise ValueError("Requested frames must be unique observed frames")

    # Load images and optional metrics only when the selected outputs need them.
    dataset, names, perceptual = None, [], None
    if args.lpips and not args.render:
        raise ValueError("--lpips is an image evaluation option; also pass --render")
    if args.source:
        config.data.source_path = str(Path(args.source).resolve())
    if args.render or args.export_legacy:
        from DualRep_Dual.utils.data import StreamingDataset
        dataset = StreamingDataset(config.data, config.memory.image_cache_views)
    if args.export_legacy:
        from DualRep_Dual.utils.legacy_export import validate_legacy_frames
        validate_legacy_frames(frames)
    if args.render:
        from gaussian_renderer import render
        from utils.loss_utils import fast_ssim
        from PIL import Image
        names = dataset.train_names if args.split == "train" else dataset.eval_names if args.split == "eval" else [c.name for c in dataset.cameras]
        if not names:
            raise ValueError("Requested split has no cameras; choose an existing split explicitly")
        background = torch.tensor([float(config.data.white_background)] * 3, device=device)
        pipe = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False, separate_sh=True, debug=False)
        if args.lpips:
            import lpips
            perceptual = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)

    # Accumulate frame results and release temporary view tensors promptly.
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(
        checkpoint_step=payload["step"],
        position_strategy=model.position.strategy_id,
        **(dict(active_sh_cap=model.appearance.active_sh_cap,evaluation_sh_degree=args.eval_sh_degree if args.eval_sh_degree is not None else model.appearance.active_sh_cap,export_sh_storage=3,exported_inactive_terms='zero_padded') if config.train.v3_protocol else {}),
        frame_diagnostics=[],
        image_metrics=[],
        trajectory_accuracy=None,
        surface_accuracy=None,
        notes=[
            "Model diagnostics are not independent geometry accuracy measurements.",
            "Temporal alpha counts are not accumulated visibility/contribution statistics."
        ]
    )
    with torch.no_grad():
        for frame in frames:
            view, _ = model.at(frame, joint_trajectory, args.eval_sh_degree)
            record = dict(frame=frame, time=joint_trajectory.time(frame), **time_diagnostics(model, joint_trajectory.time(frame)))
            record.update(model.position.diagnostics(frame))
            report["frame_diagnostics"].append(record)
            if args.export_ply or args.export_legacy:
                directory = "ckt" if args.export_legacy else "ply"
                write_gaussian_ply(
                    args.output / directory / f"point_cloud_{frame}.ply",
                    view.get_xyz,
                    view.get_rotation,
                    view.get_scaling.log(),
                    torch.logit(view.get_opacity.clamp(1e-7, 1 - 1e-7)),
                    (torch.nn.functional.pad(view.get_features[:, :(view.active_sh_degree+1)**2],(0,0,0,16-(view.active_sh_degree+1)**2))
                     if config.train.v3_protocol else view.get_features)
                )

            # Reuse the evaluated spatial state across camera views.
            for name in names:
                camera, target = dataset.camera(frame, name, device)
                result = render(camera, view, pipe, background)
                prediction = result["render"].clamp(0, 1)
                mse = (prediction - target).square().mean().item()
                score = float(perceptual(
                    prediction.unsqueeze(0) * 2 - 1,
                    target.unsqueeze(0) * 2 - 1
                ).mean()) if perceptual is not None else None
                report["image_metrics"].append(dict(
                    frame=frame,
                    camera=name,
                    psnr=-10 * np.log10(max(mse, 1e-12)),
                    ssim=float(fast_ssim(prediction, target)),
                    lpips=score
                ))
                image = (prediction.cpu().permute(1, 2, 0).numpy() * 255).round().astype("uint8")
                image_path = args.output / "rgb" / str(frame) / (Path(name).stem + ".png")
                image_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(image).save(image_path)
                del result, camera, target, prediction
            del view

    # Write viewer metadata after all frame PLYs have been exported.
    if args.export_legacy:
        from DualRep_Dual.utils.legacy_export import export_legacy_metadata
        export_legacy_metadata(args.output, dataset, config, frames)

    # Use independent references for trajectory and surface accuracy.
    if args.reference_trajectories:
        with np.load(args.reference_trajectories, allow_pickle=False) as data:
            requested = data["frames"].astype(int).tolist()
            ids = data["joint_ids"].astype(int)
            if any(f not in joint_trajectory.frames for f in requested) or len(set(requested)) != len(requested):
                raise ValueError("Reference trajectory frames must be unique observed frames")
            if (ids < 0).any() or (ids >= joint_trajectory.count).any() or len(np.unique(ids)) != len(ids):
                raise ValueError("Reference joint_ids must be unique existing archive IDs")
            predicted = np.stack([joint_trajectory.frame(f).xyz[ids].numpy() for f in requested])
            report["trajectory_accuracy"] = trajectory_errors(predicted, data["xyz"],
                [joint_trajectory.time(f) for f in requested], data["valid"] if "valid" in data else None, args.distance_threshold)
    if bool(args.surface_prediction) != bool(args.surface_reference):
        raise ValueError("Surface evaluation requires both independent reference and standardized prediction")
    if args.surface_prediction:
        with np.load(args.surface_prediction, allow_pickle=False) as p, np.load(args.surface_reference, allow_pickle=False) as r:
            report["surface_accuracy"] = point_cloud_errors(p["points"], r["points"], args.distance_threshold)

    # Verify the joints source again before committing the report.
    joint_trajectory.verify_integrity()
    atomic_json(args.output / "metrics.json", report)
    print("Saved " + str(args.output / "metrics.json"))


if __name__ == "__main__":
    main()
