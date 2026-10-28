"""Execute the isolated joints training fork with full-state checkpoint hooks."""
import argparse
import runpy
import sys
from pathlib import Path

LOCAL_TRAIN = Path(__file__).with_name("baseline_train.py").resolve()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise ValueError("Separate stage1 wrapper options and baseline options with --")
    split = argv.index("--")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args(argv[:split])
    from DualRep.joints.resume import JointCheckpoint
    def factory(baseline_args):
        return JointCheckpoint(baseline_args, args.checkpoint_dir, args.checkpoint_every, args.resume)
    previous_argv = sys.argv
    try:
        sys.argv = [str(LOCAL_TRAIN)]+argv[split+1:]
        runpy.run_path(str(LOCAL_TRAIN), run_name="__main__",
                       init_globals={"_joint_checkpoint_factory": factory})
    finally:
        sys.argv = previous_argv


if __name__ == "__main__":
    main()
