"""Prepare Actor4 Bass v1 datasets and score runs on the same held-out cameras."""

import argparse
import csv
import json
import math
import os
import shutil
import sys
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from zipfile import BadZipFile, ZipFile

REPO = next(
    (parent for parent in Path(__file__).resolve().parents if (parent / "DualRep_Dual/train.py").is_file()),
    None,
)
if REPO is None:
    raise RuntimeError("Cannot locate the DuoGS repository above this script")
sys.path.insert(0, str(REPO))

START, END = 74, 116
HELD_OUT = (2, 4, 8, 11, 15, 17, 21, 28, 38, 74)
VIEWS = {
    "dense": tuple(i for i in range(81) if i not in HELD_OUT),
    "ring8": (0, 3, 24, 30, 37, 50, 56, 60),
    "ring4": (0, 24, 30, 60),
    "arc4": (3, 5, 7, 50),
    "heldout": HELD_OUT,
}
TRAINING_SPLITS = tuple(split for split in VIEWS if split != "heldout")
PICKS = (74, 80, 86, 92, 96, 101, 106, 115)
SCORES = ("psnr", "foreground_psnr", "ssim", "lpips", "silhouette_iou")


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare(args):
    import runpy
    from PIL import Image

    source, output = args.source.resolve(), args.output.resolve()
    if output.exists() or source == output or source in output.parents:
        raise ValueError("Choose a new dataset directory outside the source")
    calibration = source / "colmap/sparse/0"
    parser = runpy.run_path(str(REPO / "scene/colmap_loader.py"))
    cameras = parser["read_intrinsics_binary"](calibration / "cameras.bin")
    images = parser["read_extrinsics_binary"](calibration / "images.bin")
    by_view = {int(Path(image.name).stem): image for image in images.values()}
    if set(by_view) != set(range(81)) or not (calibration / "points3d.ply").is_file():
        raise ValueError("Expected the Actor4 Bass 81-camera COLMAP calibration and initialization PLY")
    for frame in range(START, END):
        for view, image in by_view.items():
            camera = cameras[image.camera_id]
            path = source / str(frame) / f"{view}.png"
            with Image.open(path) as rgb:
                if rgb.mode != "RGB" or rgb.size != (camera.width, camera.height):
                    raise ValueError(f"Unexpected image format or size: {path}")

    output.mkdir(parents=True, exist_ok=False)
    for split, views in VIEWS.items():
        root = output / split
        sparse = root / "sparse/0"
        sparse.mkdir(parents=True)
        camera_ids = {by_view[v].camera_id for v in views}
        # The readers use camera poses/intrinsics only. Blank second lines omit
        # tracks from the calibration frame, which would refer to other images.
        (sparse / "cameras.txt").write_text(
            "".join(
                f"{c.id} {c.model} {c.width} {c.height} " + " ".join(map(str, c.params)) + "\n"
                for c in cameras.values() if c.id in camera_ids
            ), encoding="utf-8"
        )
        (sparse / "images.txt").write_text(
            "".join(
                " ".join(map(str, (i.id, *i.qvec, *i.tvec, i.camera_id, f"{v}.png"))) + "\n\n"
                for v in views for i in (by_view[v],)
            ), encoding="utf-8"
        )
        registered = parser["read_extrinsics_text"](sparse / "images.txt")
        if {entry.name for entry in registered.values()} != {f"{v}.png" for v in views}:
            raise ValueError(f"COLMAP reader did not recover the expected cameras: {split}")
        shutil.copyfile(calibration / "points3d.ply", sparse / "points3d.ply")
        for frame in range(START, END):
            folder = root / str(frame)
            folder.mkdir()
            for view in views:
                name = f"{view}.png"
                original = source / str(frame) / name
                if args.copy:
                    shutil.copyfile(original, folder / name)
                else:
                    os.link(original, folder / name)

    # JSON is a subset of YAML. The A0 configuration inherits every setting of A.
    config = {
        "extends": (REPO / "DualRep_Dual/configs/local_anchor.yaml").as_posix(),
        "data": {
            "format": "colmap", "frame_st": START, "frame_ed": END, "frame_step": 1,
            "fps": 30.0, "resolution": 2, "eval": False, "allow_random_init": False,
        },
        "joints": {
            "iterations": 30000, "subseq_iters": 6000, "joint_gs_num": 15000,
            "checkpoint_every": 3000, "extra_args": ["--test_iterations", "-1"],
        },
    }
    write_json(output / "A.yaml", config)
    write_json(output / "A0.yaml", {"extends": "A.yaml", "skins": {"position": {"neighbor_mode": "fixed"}}})
    write_json(output / "manifest.json", {
        "source": str(source), "start": START, "end_exclusive": END, "preserve_frame_ids": True,
        "views": VIEWS, "image_storage": "copy" if args.copy else "hardlink", "fps": 30.0,
    })
    print(f"Prepared {END - START} frames in {output}")


def prepare_ftgspp(args):
    """Write a calibrated, uniform-size training subset for the ftgspp converter."""
    import runpy
    from PIL import Image

    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists() or source == output or source in output.parents:
        raise ValueError("Choose a new output directory outside the V1 dataset")

    views = VIEWS[args.split]
    train = source / args.split
    parser = runpy.run_path(str(REPO / "scene/colmap_loader.py"))
    calibration = train / "sparse/0"
    cameras = parser["read_intrinsics_text"](calibration / "cameras.txt")
    images = parser["read_extrinsics_text"](calibration / "images.txt")
    by_view = {int(Path(image.name).stem): image for image in images.values()}
    if set(by_view) != set(views) or set(views).intersection(HELD_OUT):
        raise ValueError("The camera calibration does not match the V1 training split")

    # Keep the same target size in every split. Arc4 uses only camera 0's
    # dimensions from the dense calibration, without including that image or pose.
    if 0 in by_view:
        ref = cameras[by_view[0].camera_id]
    else:
        dense = source / "dense/sparse/0"
        dense_cameras = parser["read_intrinsics_text"](dense / "cameras.txt")
        dense_images = parser["read_extrinsics_text"](dense / "images.txt")
        camera_zero = next((image for image in dense_images.values() if image.name == "0.png"), None)
        if camera_zero is None:
            raise ValueError(f"Camera 0 is missing from the reference calibration: {dense}")
        ref = dense_cameras[camera_zero.camera_id]
    size = (ref.width // 2, ref.height // 2)
    sparse = output / "sparse/0"
    sparse.mkdir(parents=True, exist_ok=False)
    camera_lines, image_lines, mapping = [], [], {}
    for new, old in enumerate(views):
        image = by_view[old]
        camera = cameras[image.camera_id]
        sx, sy = size[0] / camera.width, size[1] / camera.height
        fx, fy, cx, cy = camera.params
        camera_id = new + 1
        camera_lines.append(
            f"{camera_id} PINHOLE {size[0]} {size[1]} {fx * sx} {fy * sy} {cx * sx} {cy * sy}\n"
        )
        fields = (camera_id, *image.qvec, *image.tvec, camera_id, f"{new}.png")
        image_lines.append(" ".join(map(str, fields)) + "\n\n")
        mapping[new] = old

    (sparse / "cameras.txt").write_text("".join(camera_lines), encoding="utf-8")
    (sparse / "images.txt").write_text("".join(image_lines), encoding="utf-8")
    (sparse / "points3D.txt").write_text("# Points are generated from the training views by RoMa.\n", encoding="utf-8")

    for frame in range(START, END):
        frame_dir = output / str(frame)
        frame_dir.mkdir()
        for new, old in mapping.items():
            camera = cameras[by_view[old].camera_id]
            path = train / str(frame) / f"{old}.png"
            with Image.open(path) as rgb:
                if rgb.mode != "RGB" or rgb.size != (camera.width, camera.height):
                    raise ValueError(f"Unexpected RGB format or calibration size: {path}")
                rgb.resize(size, Image.Resampling.LANCZOS).save(
                    frame_dir / f"{new}.png", compress_level=2
                )
    write_json(output / "manifest.json", {
        "source": str(train), "split": args.split, "start": START,
        "end_exclusive": END, "fps": 30, "size": size, "camera_to_original": mapping,
    })
    print(f"Prepared train-only ftgspp input: {len(views)} cameras, {END - START} frames in {output}")


def evaluate(args):
    import numpy as np
    import torch
    from PIL import Image

    from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
    from DualRep_Dual.training_resume.skin_resume import SkinTrainingResume
    from DualRep_Dual.utils.config import load_config
    from DualRep_Dual.utils.data import StreamingDataset
    from gaussian_renderer import render
    from scene.gaussian_model import GaussianModel
    from utils.loss_utils import fast_ssim

    if not torch.cuda.is_available():
        raise RuntimeError("This evaluator requires the repository CUDA environment")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    frames = list(range(args.start, args.end))
    if not frames or (args.checkpoint and not args.joints):
        raise ValueError("Use an increasing frame range and pass --joints with --checkpoint")
    dataset = StreamingDataset(load_config(overrides={"data": {
        "source_path": str(args.source.resolve()), "format": "colmap",
        "frame_st": args.start, "frame_ed": args.end, "resolution": 2, "eval": False,
    }}).data)
    expected_views = {f"{i}.png" for i in HELD_OUT}
    if set(dataset.train_names) != expected_views:
        raise ValueError("Use the v1 heldout dataset as the evaluation source")
    if args.ply:
        for frame in frames:
            path = args.ply / f"point_cloud_{frame}.ply"
            if not path.is_file():
                raise FileNotFoundError(path)
        model = GaussianModel(3)
    else:
        trajectory = load_joint_trajectory(args.joints)
        trajectory.verify_integrity()
        if not set(frames).issubset(trajectory.frames):
            raise ValueError("Evaluation frames are absent from the joints archive")
        model, _, _ = SkinTrainingResume().load_model(args.checkpoint, trajectory, device)
        model.eval()
    perceptual = None
    if args.lpips:
        import lpips
        perceptual = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)

    args.output.mkdir(parents=True, exist_ok=False)
    white, black = torch.ones(3, device=device), torch.zeros(3, device=device)
    pipe = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False, separate_sh=True, debug=False)
    diagnostics, rows = [], []
    with torch.no_grad():
        for frame in frames:
            if args.ply:
                model.load_ply(str(args.ply / f"point_cloud_{frame}.ply"), 1.0)
                gaussians = model
            else:
                gaussians, _ = model.at(frame, trajectory)
                diagnostics.append({"frame": frame, **model.position.diagnostics(frame)})
            for view in dataset.train_names:
                camera, target = dataset.camera(frame, view, device)
                raw = render(camera, gaussians, pipe, white)["render"]
                dark = render(camera, gaussians, pipe, black)["render"]
                # Background difference is the accumulated transmittance.
                covered = (raw - dark).mean(0) < 0.5
                prediction = raw.clamp(0, 1)
                foreground = target.amin(0) < 245 / 255
                if not foreground.any():
                    raise ValueError(f"Empty foreground at frame {frame}, view {view}")
                error = (prediction - target).square()
                lp = None
                if perceptual is not None:
                    lp = float(perceptual(prediction[None] * 2 - 1, target[None] * 2 - 1).mean())
                rows.append({
                    "frame": frame, "camera": view,
                    "psnr": -10 * math.log10(max(float(error.mean()), 1e-12)),
                    "foreground_psnr": -10 * math.log10(max(float(error[:, foreground].mean()), 1e-12)),
                    "ssim": float(fast_ssim(prediction, target)), "lpips": lp,
                    "silhouette_iou": float((foreground & covered).sum() / (foreground | covered).sum()),
                })
                if frame in args.save_frames:
                    folder = args.output / "rgb" / str(frame)
                    folder.mkdir(parents=True, exist_ok=True)
                    for prefix, pixels in (("pred", prediction), ("gt", target)):
                        rgb = (pixels.cpu().permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                        Image.fromarray(rgb).save(folder / f"{prefix}_{view}")
                    Image.fromarray(covered.cpu().numpy().astype(np.uint8) * 255).save(folder / f"mask_{view}")
            print(f"Scored frame {frame}", flush=True)
    with (args.output / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("frame", "camera", *SCORES))
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.output / "diagnostics.json", diagnostics)


def read_scores(directory):
    path = directory / "scores.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"frame", "camera", *SCORES}.issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing score columns: {path}")
        rows = list(reader)
    result = {(int(row["frame"]), row["camera"]): row for row in rows}
    if not rows or len(result) != len(rows):
        raise ValueError(f"Empty table or duplicate frame-camera keys: {path}")
    return result


def score_phases(keys):
    keys = sorted(keys)
    yield "all", keys
    if START <= keys[0][0] and keys[-1][0] < END:
        for phase, start, end in (("pre_bend", START, 82), ("bend", 82, 103), ("recovery", 103, END)):
            subset = [key for key in keys if start <= key[0] < end]
            if subset:
                yield phase, subset


def markdown_table(headers, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def compare(args):
    base, run = read_scores(args.baseline), read_scores(args.run)
    if run.keys() != base.keys():
        raise ValueError(f"Frame/camera sets differ: {args.baseline} and {args.run}")
    groups = dict(score_phases(run))
    for camera in sorted({camera for _, camera in run}):
        groups[camera] = [key for key in groups["all"] if key[1] == camera]
    rows = []
    for group, keys in groups.items():
        for metric in SCORES:
            pairs = [(float(base[key][metric]), float(run[key][metric])) for key in keys
                     if base[key][metric] and run[key][metric]]
            if pairs:
                a, b = zip(*pairs)
                delta = mean(y - x for x, y in pairs)
                rows.append((group, metric, f"{mean(a):.4f}", f"{mean(b):.4f}", f"{delta:+.4f}", len(pairs)))
    print(markdown_table(("Group", "Metric", "Baseline mean", "Run mean", "Delta", "Pairs"), rows))


def report(args):
    root = args.score_root
    sections = (
        ("H0 · 密集完整重建（71 视角）", ("duogs", "A", "A0"), ("duogs_full", "ftgspp_dense")),
        ("H1 · 第一阶段 Joints", ("joints_dense", "joints_ring8", "joints_ring4"), ("joints_arc4",)),
        ("V1 · ring8 完整重建（8 视角）", (), ("duogs_ring8", "A_ring8", "A0_ring8", "ftgspp_ring8")),
        ("V1 · ring4 完整重建（4 视角）", (), ("duogs_ring4", "A_ring4", "A0_ring4", "ftgspp_ring4")),
        ("V1 · arc4 完整重建（窄弧 4 视角）", (), ("duogs_arc4", "A_arc4", "A0_arc4", "ftgspp_arc4")),
    )
    contents = [
        "# Actor4 Bass V1 评估结果",
        "每项指标对对应帧与留出机位等权平均。PSNR 使用 dB，LPIPS 越低越好，其余指标越高越好。"
        "「—」表示该项缺少完整评分。模型名称链接到逐帧逐机位 CSV。",
        "动作阶段按原始帧号划分。pre_bend 为 74–81，bend 为 82–102，recovery 为 103–115。",
    ]
    found_scores = False
    for title, required, optional in sections:
        available = {
            name: read_scores(root / name) for name in (*required, *optional)
            if (root / name / "scores.csv").is_file()
        }
        if not available and not required:
            continue
        contents.append(f"## {title}")
        missing = [name for name in required if name not in available]
        if missing:
            contents.append("待评估 " + "、".join(f"`{name}`" for name in missing) + "。")
        if not available:
            continue
        found_scores = True
        reference = next(iter(available))
        keys = available[reference].keys()
        for name, scores in available.items():
            if scores.keys() != keys:
                raise ValueError(f"Frame/camera sets differ: {root / reference} and {root / name}")
        rows = []
        for phase, phase_keys in score_phases(keys):
            frames = f"{phase_keys[0][0]}–{phase_keys[-1][0]}"
            for name, scores in available.items():
                values = []
                for metric in SCORES:
                    samples = [float(scores[key][metric]) for key in phase_keys if scores[key][metric]]
                    values.append(f"{mean(samples):.4f}" if len(samples) == len(phase_keys) else "—")
                rows.append((f"[{name}]({name}/scores.csv)", phase, frames, len(phase_keys), *values))
        contents.append(markdown_table(
            ("模型", "阶段", "帧范围", "样本数", "PSNR", "前景 PSNR", "SSIM", "LPIPS", "轮廓 IoU"), rows
        ))
    if not found_scores:
        raise ValueError(f"No V1 scores.csv files found in {root}. Run Evaluate first.")
    output = root / "results.md"
    output.write_text("\n\n".join(contents) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


def complete_frame_plys(directory):
    # The V1 exporters write one binary vertex element with float properties.
    required = {b"x", b"y", b"z", b"f_dc_0", b"opacity", b"scale_0", b"rot_0"}
    for frame in range(START, END):
        try:
            with (directory / f"point_cloud_{frame}.ply").open("rb") as stream:
                if (stream.readline(128).strip() != b"ply"
                        or stream.readline(128).strip() != b"format binary_little_endian 1.0"):
                    return False
                vertices, properties = 0, []
                for _ in range(256):
                    fields = stream.readline(512).split()
                    if fields == [b"end_header"]:
                        break
                    if fields[:2] == [b"element", b"vertex"] and len(fields) == 3:
                        vertices = int(fields[2])
                    elif fields[:2] == [b"property", b"float"] and len(fields) == 3:
                        properties.append(fields[2])
                    elif not fields or fields[0] != b"comment":
                        return False
                else:
                    return False
                if (vertices <= 0 or not required.issubset(properties)
                        or os.fstat(stream.fileno()).st_size != stream.tell() + vertices * len(properties) * 4):
                    return False
        except (FileNotFoundError, ValueError):
            return False
    return True


def torch_checkpoint_written(path):
    # Detect truncated writes without loading tensors or unpickling the model.
    try:
        with ZipFile(path) as payload:
            return any(name.endswith("/data.pkl") for name in payload.namelist())
    except (FileNotFoundError, BadZipFile):
        return False


def read_run_manifest(path):
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    return result if isinstance(result, dict) else {}


def training_status(args):
    run = args.run
    state = {"complete": False}
    if args.kind == "joints":
        archive = run / "stage1/joints"
        index = read_run_manifest(archive / "index.json")
        frames = index.get("frames")
        expected = [
            (frame, f"frames/frame_{frame}.pt") for frame in range(START, END)
        ]
        state["archive_ready"] = (
            index.get("format") == "DualRep_Dual-joints" and index.get("version") == 1
            and isinstance(frames, list) and all(isinstance(record, dict) for record in frames)
            and [(record.get("frame"), record.get("file")) for record in frames] == expected
            and all(torch_checkpoint_written(archive / name) for _, name in expected)
        )
        state["ply_ready"] = complete_frame_plys(run / "stage1/track/ckt")
        state["complete"] = state["archive_ready"] and state["ply_ready"]
        checkpoint = run / "stage1/checkpoints/latest.pt"
        if not state["complete"] and torch_checkpoint_written(checkpoint):
            state["resume"] = str(checkpoint)
    elif args.kind == "skins":
        checkpoints = run / "stage2/checkpoints"
        state["complete"] = torch_checkpoint_written(checkpoints / "step_030000.pt")
        if not state["complete"]:
            # Atomic stage2 checkpoints use six-digit iteration filenames.
            candidates = sorted(checkpoints.glob("step_[0-9][0-9][0-9][0-9][0-9][0-9].pt"), reverse=True)
            candidates.append(run / "stage2/init_skins.pt")
            state["resume"] = next((str(path) for path in candidates if torch_checkpoint_written(path)), None)
    elif args.kind in ("duogs", "duogs-full"):
        state["complete"] = complete_frame_plys(run / "ckt") and (
            args.kind == "duogs" or complete_frame_plys(run / "track/ckt")
        )
    else:
        if args.work is None or args.prepared is None or args.source is None or args.split is None:
            raise ValueError("FTGS++ status requires --work, --prepared, --source, and --split")
        exported = read_run_manifest(run / "export.json").get("frame_times_seconds")
        state["complete"] = (
            isinstance(exported, dict) and set(exported) == {str(frame) for frame in range(START, END)}
            and complete_frame_plys(run)
        )
        if not state["complete"]:
            trained = args.work / "Actor4_Bass"
            if (trained / "config.toml").is_file() and torch_checkpoint_written(trained / "gaussians.pt"):
                state["phase"] = "export"
            elif (args.work / "Actor4_Bass.toml").is_file() and torch_checkpoint_written(trained / "init.pt"):
                state["phase"] = "train"
            else:
                state["phase"] = "prepare"
                manifest = read_run_manifest(args.prepared / "manifest.json")
                expected_views = VIEWS[args.split]
                state["input_ready"] = (
                    manifest.get("split") == args.split and manifest.get("start") == START
                    and manifest.get("end_exclusive") == END
                    and manifest.get("camera_to_original") == {str(i): camera for i, camera in enumerate(expected_views)}
                    and manifest.get("source") == str((args.source / args.split).resolve())
                    and all((args.prepared / "sparse/0" / name).is_file()
                            for name in ("cameras.txt", "images.txt", "points3D.txt"))
                    and all((args.prepared / str(frame) / f"{view}.png").is_file()
                            for frame in range(START, END) for view in range(len(expected_views)))
                )
    print(json.dumps(state))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--copy", action="store_true", help="Copy images when source/output are on different drives")
    prep.set_defaults(handler=prepare)

    ftgs = commands.add_parser("prepare-ftgspp", help="Prepare a train-only uniform-size ftgspp dataset")
    ftgs.add_argument("--source", type=Path, required=True, help="V1 dataset root with manifest and camera splits")
    ftgs.add_argument("--split", choices=TRAINING_SPLITS, required=True)
    ftgs.add_argument("--output", type=Path, required=True)
    ftgs.set_defaults(handler=prepare_ftgspp)

    score = commands.add_parser("evaluate")
    model = score.add_mutually_exclusive_group(required=True)
    model.add_argument("--ply", type=Path, help="Directory containing point_cloud_<frame>.ply")
    model.add_argument("--checkpoint", type=Path, help="DualRep_Dual skins checkpoint")
    score.add_argument("--joints", type=Path, help="Joints archive for the skins checkpoint")
    score.add_argument("--source", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--start", type=int, default=START)
    score.add_argument("--end", type=int, default=END, help="Exclusive")
    score.add_argument("--save-frames", type=int, nargs="+", default=PICKS)
    score.add_argument("--lpips", action="store_true")
    score.set_defaults(handler=evaluate)

    comparison = commands.add_parser("compare")
    comparison.add_argument("--baseline", type=Path, required=True)
    comparison.add_argument("--run", type=Path, required=True)
    comparison.set_defaults(handler=compare)

    summary = commands.add_parser("report", help="Write results.md from existing V1 scores.csv files")
    summary.add_argument("--score-root", type=Path, required=True, help="Evaluation root with per-run score directories")
    summary.set_defaults(handler=report)

    status = commands.add_parser("training-status", help="Inspect published V1 training outputs for the launcher")
    status.add_argument("--kind", choices=("joints", "skins", "duogs", "duogs-full", "ftgspp"), required=True)
    status.add_argument("--run", type=Path, required=True)
    status.add_argument("--work", type=Path)
    status.add_argument("--prepared", type=Path)
    status.add_argument("--source", type=Path)
    status.add_argument("--split", choices=TRAINING_SPLITS)
    status.set_defaults(handler=training_status)
    args = cli.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()

