# Training entry point for joints, trajectory archiving, and time-conditioned skins.

"""CLI orchestration; use --dry-run to inspect commands without loading training data."""
import argparse
import json
from pathlib import Path

from DualRep_Dual.utils.config import load_config
from DualRep_Dual.utils.io import atomic_json


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", type=Path, default=Path(__file__).parent / "configs" / "local_anchor.yaml")
    result.add_argument(
        "-s", "--source_path", "--source",
        dest="source_path",
        type=str,
        help="Input dataset directory (3DGS aliases; --source remains supported)"
    )
    result.add_argument(
        "-m", "--model_path", "--run",
        dest="model_path",
        type=Path,
        required=True,
        help="Output model/run directory (3DGS aliases; --run remains supported)"
    )

    # Select stages and their input sources.
    result.add_argument("--stage", choices=("all", "stage1", "stage2", "prepare"), default="all") # prepare means to build a joints archive from an existing motion-folder instead of running joints training
    result.add_argument("--joints", dest="joints_archive", type=Path, help="Frozen joints trajectory archive used as stage2 input")
    result.add_argument("--motion-folder", type=Path, help="Existing joints track/ckt directory for prepare stage")
    result.add_argument("--resume", dest="resume_checkpoint", type=Path, help="Full training-state checkpoint; format selects the recovery stage")
    result.add_argument("--dry-run", action="store_true", help="Print effective config/commands; do not train or read dataset")
    result.add_argument("--record-vram", action="store_true", help="Log PyTorch CUDA peaks during Skins training")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    overrides = {"data": {"source_path": args.source_path}} if args.source_path is not None else {} # record some specific params from CLI
    config = load_config(args.config, overrides)
    if config.train.v3_protocol:
        raise ValueError('Use DualRep_Dual.v3.single or the V3 queue; legacy CLI has no V3 split/parent receipt gates')
    # # load the config file and apply overrides to replace the default values with the ones provided by the CLI
    run = args.model_path.resolve() # a Path object representing the output model/run directory, resolved to an absolute path

    # Identify the checkpoint type before choosing which stages to execute.
    resume_stage, checkpoint_format = None, None
    if args.resume_checkpoint:
        from DualRep_Dual.training_resume.dispatch import read_resume
        resume_info, payload = read_resume(args.resume_checkpoint)
        resume_stage, checkpoint_format = resume_info.stage, resume_info.checkpoint_format
        del payload
        if args.stage == "prepare" or (resume_stage is not None and args.stage not in ("all", resume_stage)):
            raise ValueError("Checkpoint recovery stage conflicts with --stage")

    # Resolve stage switches and reject incompatible input options.
    # Decide which stages to execute.
    run_joints = args.stage in ("all", "stage1") and resume_stage != "stage2"
    run_skins = args.stage in ("all", "stage2")
    if args.record_vram and not run_skins:
        raise ValueError("--record-vram requires the Skins stage")
    # Decide checkpoint paths for the corresponding stages.
    joint_resume_checkpoint = args.resume_checkpoint if resume_stage == "stage1" else None
    skin_resume_checkpoint = args.resume_checkpoint if resume_stage == "stage2" else None
    # Decide joints archive path.
    joints_archive = args.joints_archive or run / "stage1" / "joints"
    # Reject incompatible input options.
    if args.joints_archive and (run_joints or args.stage == "prepare"):
        raise ValueError("--joints is only used by stage2")
    if args.motion_folder and args.stage != "prepare":
        raise ValueError("--motion-folder is only used by prepare")

    # Preview which skips training data, output creation, and training execution.
    if args.dry_run:
        from DualRep_Dual.joints.trainer import build_joint_training_command
        # Only joints training command will show up in the current dry-run, which can be extended to include stage2 command if needed.
        joint_command = build_joint_training_command(config, run, resume_checkpoint=joint_resume_checkpoint) if run_joints else None
        print(json.dumps(
            dict(
                stage=args.stage,
                config=config.state(),
                record_vram=args.record_vram,
                joint_training_command=joint_command,
                resume_format=checkpoint_format,
                resume_stage=resume_stage,
                joints=str(joints_archive),
                joints_archive=str(joints_archive)
            ),
            indent=2
        ))
        return

    # Import trajectory and archive modules only for actual execution.
    from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
    from DualRep_Dual.joints.joint_archive import build_joint_archive
    if args.stage in ("all", "stage1", "stage2") and not config.data.source_path:
        raise ValueError("Set data.source_path or -s/--source_path before running")
    run.mkdir(parents=True, exist_ok=True)
    
    # Preserve the existing effective configuration when resuming.
    atomic_json(run / ("resume_config.json" if args.resume_checkpoint else "config.json"), config.state())

    # Training
    # Joints Stage: finish the joints sequence before committing its validated archive.
    if run_joints: # Train Joints 
        from DualRep_Dual.joints.trainer import train_joints
        joint_ply_directory = train_joints(config, run, resume_checkpoint=joint_resume_checkpoint)
        # Use the manifest to prereserve the joint training state and archive.
        joint_training_manifest = json.loads((run / "stage1" / "manifest.json").read_text(encoding="utf-8"))
        build_joint_archive(
            joint_ply_directory, joints_archive,
            config.data.frames, config.data.fps, config.joints.graph_k,
            metadata=dict(data=config.state()["data"], joint_training=joint_training_manifest),
            existing_archive_policy="reuse_or_rebuild" if joint_resume_checkpoint else "error"
        )
    elif args.stage == "prepare": # Prepare joints archive from an existing motion-folder
        joint_ply_directory = args.motion_folder or run / "stage1" / "track" / "ckt"
        if (joint_ply_directory / "ckt").is_dir():
            joint_ply_directory = joint_ply_directory / "ckt"
        build_joint_archive(
            joint_ply_directory, joints_archive,
            config.data.frames, config.data.fps, config.joints.graph_k,
            metadata=dict(data=config.state()["data"], imported=True)
        )

    # Skins Stage: Read frozen joints and resume skins from the matching checkpoint type.
    if run_skins: # Train Skins
        from DualRep_Dual.skins.trainer import train_skins
        # joint_trajectory will point to the joints_archive path on the disk and cache config.memory.joint_cache_frames joints model on the memory. 
        joint_trajectory = load_joint_trajectory(joints_archive, config.memory.joint_cache_frames)
        train_skins(
            config, joint_trajectory, run,
            resume_checkpoint=skin_resume_checkpoint,
            record_vram=args.record_vram
        )


if __name__ == "__main__":
    main()
