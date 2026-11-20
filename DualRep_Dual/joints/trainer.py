# Validate stage-one inputs and launch the local joints training copy.

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from DualRep_Dual.utils.data import StreamingDataset, calibration_format, colmap_directory
from DualRep_Dual.utils.io import PROJECT_ROOT, atomic_json, load_colmap_parser, file_hash, write_point_ply


PROTECTED = {"-s", "--source_path", "-m", "--model_path", "--motion_folder", "--training_mode",
             "--frame_st", "--frame_ed", "--frame_step", "--ply_path", "--data_device",
             "--resolution", "-r", "--sh_degree", "--eval", "--white_background", "-w",
             "--iterations", "--subseq_iters", "--joint_gs_num"}


def build_joint_training_command(config, run, ply_path=None, executable=None, resume_checkpoint=None):
    d, j = config.data, config.joints
    for arg in j.extra_args:
        option = arg.split("=", 1)[0]
        if any(option == flag or (option.startswith("--") and flag.startswith("--") and flag.startswith(option))
               or (flag.startswith("-") and not flag.startswith("--") and option.startswith(flag)) for flag in PROTECTED):
            raise ValueError("joints.extra_args cannot override managed option: " + arg)
    if not d.white_background:
        raise ValueError("The unchanged DuoGS joints CLI always enables white_background; v1 stage1 requires true")

    # Separate wrapper options from the managed joints training arguments.
    run = Path(run).resolve()
    command = [str(executable or sys.executable), "-m", "DualRep_Dual.joints.stage1",
               "--checkpoint-dir", str(run/"stage1"/"checkpoints"),
               "--checkpoint-every", str(j.checkpoint_every)]
    if resume_checkpoint:
        command += ["--resume", str(Path(resume_checkpoint).resolve())]
    command += ["--",
               "--source_path", d.source_path, "--model_path", str(run / "stage1"),
               "--motion_folder", str(run / "stage1" / "track"), "--training_mode", "1",
               "--frame_st", str(d.frame_st), "--frame_ed", str(d.frame_ed), "--frame_step", str(d.frame_step),
               "--data_device", "cpu", "--resolution", str(d.resolution), "--sh_degree", str(config.skins.sh_degree),
               "--iterations", str(j.iterations), "--subseq_iters", str(j.subseq_iters), "--joint_gs_num", str(j.joint_gs_num)]
    if ply_path:
        command += ["--ply_path", str(ply_path)]
    if d.eval:
        command += ["--eval"]
    return command + list(j.extra_args)


def prepare_joint_initial_ply(config, run, selected_format):
    from plyfile import PlyData
    d = config.data
    root = Path(d.source_path)
    directory = colmap_directory(root) if selected_format == "colmap" else root
    path = Path(d.ply_path) if d.ply_path else directory / "points3d.ply"
    if path.is_dir():
        path = path / "points3d.ply"

    # Prefer real PLY input and report invalid existing point clouds explicitly.
    if path.exists():
        vertices = PlyData.read(str(path))["vertex"]
        xyz = np.stack([vertices[n] for n in ("x", "y", "z")], -1)
        if len(xyz) == 0 or not np.isfinite(xyz).all():
            raise ValueError("Initial PLY must contain finite points")
        return path.resolve(), dict(initialization_source="real_ply", sha256=file_hash(path))

    # Write converted or fallback points into the run directory for colmap data.
    output = Path(run) / "stage1" / "initialization" / "points3d.ply"
    if selected_format == "colmap":
        parser = load_colmap_parser()
        if (directory / "points3D.bin").is_file():
            xyz, rgb, _ = parser.read_points3D_binary(str(directory / "points3D.bin"))
        elif (directory / "points3D.txt").is_file():
            xyz, rgb, _ = parser.read_points3D_text(str(directory / "points3D.txt"))
        else:
            xyz = None
        if xyz is not None and len(xyz):
            if not np.isfinite(xyz).all():
                raise ValueError("COLMAP point cloud has nonfinite points")
            write_point_ply(output, xyz, rgb)
            return output.resolve(), dict(initialization_source="colmap_conversion", sha256=file_hash(output))

    # Use random initialization only when real points are unavailable and it is enabled.
    if not d.allow_random_init:
        raise FileNotFoundError("No initial point cloud and random initialization is disabled")
    rng = np.random.RandomState(config.train.seed)
    xyz = rng.uniform(-d.random_extent, d.random_extent, (d.random_points, 3))
    rgb = 255 * (0.5 + rng.random_sample((d.random_points, 3))/255 * 0.28209479177387814)
    write_point_ply(output, xyz, rgb)
    return output.resolve(), dict(initialization_source="random", seed=config.train.seed,
        extent=d.random_extent, count=d.random_points, sha256=file_hash(output))


def train_joints(config, run, executor=None, resume_checkpoint=None):
    run = Path(run).resolve() # resolve() to make run an absolute path.
    track = run / "stage1" / "track"
    if not resume_checkpoint and (track / "ckt").exists() and any((track / "ckt").iterdir()): # any((track / "ckt").iterdir() checks for non-empty directory
        raise FileExistsError("Existing tracking output; use a new run or stage2/prepare")

    # Check calibration and images before launching the training process.
    selected = calibration_format(config.data.source_path, config.data.format)
    if selected == "colmap" and (Path(config.data.source_path) / "transforms.json").exists():
        raise ValueError("Original Scene would select transforms.json; prepare an unambiguous COLMAP source directory")
    dataset = StreamingDataset(config.data, 0) # Load all cameras and validate their extrinsics before training and split training/evaluation datasets for the following validation of image params and existence.
    dataset.validate_images() # Validate all image params and existence.

    # Validate completed frames and initialization before preparing a resumed run.
    # ply means the path to the initial PLY file, and initialization is a dictionary recording the source of the initialization.
    if resume_checkpoint:
        import shutil
        from DualRep_Dual.training_resume.dispatch import read_resume
        from DualRep_Dual.training_resume.joint_resume import validate_completed
        resume_info, payload = read_resume(resume_checkpoint)
        if resume_info.stage != "stage1":
            raise ValueError("Expected a joints stage1 checkpoint")
        if (run/"stage2").exists() and any((run/"stage2").iterdir()):
            raise ValueError("Stage2 results already exist; branch stage1 recovery to a new -m directory")
        validate_completed(payload, track, copy_prefix=True)
        original = Path(payload["initial_ply"])
        if not original.is_file() or file_hash(original) != payload["initial_hash"]:
            raise ValueError("Original initialization PLY is missing or changed")
        ply = run/"stage1"/"initialization"/"resume_points3d.ply"
        if ply.exists() and file_hash(ply) != payload["initial_hash"]:
            raise ValueError("Target initialization PLY conflicts with checkpoint")
        if ply.resolve() != original.resolve():
            ply.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, ply)
        initialization = dict(initialization_source="checkpoint_reuse", sha256=payload["initial_hash"],
                              checkpoint=str(Path(resume_checkpoint).resolve()))
        del payload
    else:
        ply, initialization = prepare_joint_initial_ply(config, run, selected)

    # Configure subprocess device visibility and save the training manifest to store some input info for current training.
    command = build_joint_training_command(config, run, ply, resume_checkpoint=resume_checkpoint)
    env = os.environ.copy() # Store the current environment variables to pass to the subprocess, ensuring that the subprocess has access to the same environment as the parent process.
    device = config.train.device
    if device.startswith("cuda:"):
        index = int(device.split(":")[1])
        visible = env.get("CUDA_VISIBLE_DEVICES")
        choices = visible.split(",") if visible is not None else None
        if choices is not None and index >= len(choices):
            raise ValueError("Requested CUDA device is outside CUDA_VISIBLE_DEVICES")
        env["CUDA_VISIBLE_DEVICES"] = choices[index] if choices else str(index)
    elif device != "cuda":
        raise ValueError("Original joints training requires CUDA")
    manifest_path = run/"stage1"/"manifest.json"
    manifest = dict(command=command, initialization=initialization,
        data=config.state()["data"], seed=config.train.seed, joint_rng_seed=0,
        identity="persistent DuoGS PLY row order")
    if resume_checkpoint and manifest_path.exists():
        atomic_json(run/"stage1"/"resume_manifest.json", manifest)
    else:
        atomic_json(manifest_path, manifest)
    
    # Using the subprocess module to launch the joints training will isolate the state of the training process and allow for better control over the environment and resources.  
    # DuoGS safe_state initializes its RNG with zero. Preserve this behavior;
    # experiment train.seed applies to stage2/random PLY and is recorded separately.
    (executor or subprocess.run)(command, cwd=str(PROJECT_ROOT), env=env, check=True)

    # Require every requested joints frame before handing off to skins.
    for frame in config.data.frames:
        if not (track / "ckt" / f"point_cloud_{frame}.ply").is_file():
            raise FileNotFoundError("Joints stage did not produce frame " + str(frame))
    return track / "ckt"
