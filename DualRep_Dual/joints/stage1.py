"""Execute the isolated joints training fork with full-state checkpoint hooks."""
import argparse
import runpy
import sys
from pathlib import Path

JOINT_TRAINING_LOOP = Path(__file__).with_name("training_loop.py").resolve()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # Use "--" to split training arguments and resume ones.
    if "--" not in argv:
        raise ValueError("Separate stage1 wrapper options and joints training options with --")
    split = argv.index("--")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--resume", dest="resume_checkpoint", type=Path)
    args = parser.parse_args(argv[:split])
    from DualRep_Dual.training_resume.dispatch import create_training_resume
    # Use a factory function to create a training resume object to preserve training state.
    def factory(joint_args):
        return create_training_resume(
            "stage1", joint_args=joint_args, directory=args.checkpoint_dir,
            every=args.checkpoint_every, resume_checkpoint=args.resume_checkpoint)
    previous_argv = sys.argv
    try:
        sys.argv = [str(JOINT_TRAINING_LOOP)]+argv[split+1:]
        # runpy.run_path executes the str(JOINT_TRAINING_LOOP) script's run_name function with init_globals as input global arguments.
        runpy.run_path(str(JOINT_TRAINING_LOOP), run_name="__main__",
                       init_globals={"_joint_checkpoint_factory": factory})
    finally:
        sys.argv = previous_argv


if __name__ == "__main__":
    main()
