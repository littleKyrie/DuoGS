# Training entry point for joints, trajectory archiving, and time-conditioned skins.

"""CLI orchestration; use --dry-run to inspect commands without loading training data."""
import argparse
import json
from pathlib import Path

from DualRep.utils.config import load_config
from DualRep.utils.io import atomic_json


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
    result.add_argument("--stage", choices=("all", "stage1", "stage2", "prepare"), default="all")
    result.add_argument("--joints", type=Path, help="Existing joints archive for stage2")
    result.add_argument("--motion-folder", type=Path, help="Existing baseline track/ckt directory for prepare")
    result.add_argument("--resume", type=Path, help="Full stage1 or stage2 checkpoint; format selects recovery stage")
    result.add_argument("--dry-run", action="store_true", help="Print effective config/commands; do not train or read dataset")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    overrides = {"data": {"source_path": args.source_path}} if args.source_path is not None else {}
    config = load_config(args.config, overrides)
    run = args.model_path.resolve()

    # Identify the checkpoint type before choosing which stages to execute.
    resume_kind = None
    if args.resume:
        from DualRep.joints.resume import read_resume
        resume_kind, payload = read_resume(args.resume)
        del payload
        if args.stage == "prepare" or (resume_kind == "DualRep-skins" and args.stage == "stage1") or (
                resume_kind == "DualRep-joints-stage1" and args.stage == "stage2"):
            raise ValueError("Checkpoint recovery stage conflicts with --stage")

    # Resolve stage switches and reject incompatible input options.
    run_joints = args.stage in ("all", "stage1") and resume_kind != "DualRep-skins"
    run_skins = args.stage in ("all", "stage2")
    joint_resume = args.resume if resume_kind == "DualRep-joints-stage1" else None
    if args.joints and (run_joints or args.stage == "prepare"):
        raise ValueError("--joints is only used by stage2")
    if args.motion_folder and args.stage != "prepare":
        raise ValueError("--motion-folder is only used by prepare")

    # Preview skips training data, output creation, and training execution.
    if args.dry_run:
        from DualRep.joints.baseline_runner import baseline_command
        command = baseline_command(config, run, resume=joint_resume) if run_joints else None
        print(json.dumps(
            dict(
                stage=args.stage,
                config=config.state(),
                baseline_command=command,
                resume_format=resume_kind,
                joints=str(args.joints or run / "stage1" / "joints")
            ),
            indent=2
        ))
        return

    # Import trajectory and archive modules only for actual execution.
    from DualRep.joints.sequence import JointSequence
    from DualRep.joints.storage import archive_joint_plys
    archive = args.joints or run / "stage1" / "joints"
    if args.stage in ("all", "stage1", "stage2") and not config.data.source_path:
        raise ValueError("Set data.source_path or -s/--source_path before running")
    run.mkdir(parents=True, exist_ok=True)
    # Preserve the existing effective configuration when resuming.
    atomic_json(run / ("resume_config.json" if args.resume else "config.json"), config.state())

    # Finish the joints sequence before committing its validated archive.
    if run_joints:
        from DualRep.joints.baseline_runner import run_baseline
        plys = run_baseline(config, run, resume=joint_resume)
        manifest = json.loads((run / "stage1" / "manifest.json").read_text(encoding="utf-8"))
        archive_joint_plys(
            plys, archive,
            config.data.frames, config.data.fps, config.joints.graph_k,
            metadata=dict(data=config.state()["data"], baseline=manifest),
            resume=bool(joint_resume)
        )
    elif args.stage == "prepare":
        plys = args.motion_folder or run / "stage1" / "track" / "ckt"
        if (plys / "ckt").is_dir():
            plys = plys / "ckt"
        archive_joint_plys(
            plys, archive,
            config.data.frames, config.data.fps, config.joints.graph_k,
            metadata=dict(data=config.state()["data"], imported=True)
        )

    # Read frozen joints and resume skins from the matching checkpoint type.
    if run_skins:
        from DualRep.skins.trainer import train_skins
        sequence = JointSequence(archive, config.memory.joint_cache_frames)
        train_skins(
            config, sequence, run,
            args.resume if resume_kind == "DualRep-skins" else None
        )


if __name__ == "__main__":
    main()
