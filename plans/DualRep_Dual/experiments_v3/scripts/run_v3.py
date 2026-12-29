"""Portable shared-venv launcher. Dry-run does not create a worktree or output."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[4]


def git(directory,*args):
    return subprocess.check_output(["git","-c","safe.directory="+directory.as_posix(),"-C",str(directory),*args],text=True).strip()


def main():
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument("--revision");parser.add_argument("--execute",action="store_true")
    a,other=parser.parse_known_args()
    args = sys.argv[1:]
    if a.execute and "--all-w" in args:
        if not a.revision:
            a.revision = git(ROOT, "rev-parse", "HEAD")
            args.extend(["--revision", a.revision])
        if not any(x == "--gpus" or x.startswith("--gpus=") for x in args):
            cards = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).split()
            if len(cards) != 1:
                parser.error("Specify a single 5090D UUID via --gpus")
            args.extend(["--gpus", cards[0]])
        print("W revision", a.revision, flush=True)
    common=Path(git(ROOT,"rev-parse","--path-format=absolute","--git-common-dir")).resolve().parent
    if "--all-w" in args:
        # Resolve user paths before switching cwd to the clean experiment checkout.
        for flag, default in (("--data-root", common/"data/Neural_3D"),
                              ("--checkpoints-dir", common.parent/"checkpoints"),
                              ("--external-repo", None)):
            for index, item in enumerate(args):
                if item == flag:
                    if index + 1 >= len(args) or args[index+1].startswith("--"):
                        parser.error(f"{flag} needs a directory")
                    args[index+1] = str(Path(args[index+1]).resolve())
                    break
                if item.startswith(flag+"="):
                    args[index] = flag + "=" + str(Path(item.split("=", 1)[1]).resolve())
                    break
            else:
                if default is not None:
                    args.extend([flag, str(default)])
    target=fixed_checkout(common, a.revision) if a.execute else ROOT
    python=common/(".venv/Scripts/python.exe" if os.name=="nt" else ".venv/bin/python")
    env=dict(os.environ,OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([str(python),"-B","-m","DualRep_Dual.v3.queue",*args],cwd=target,env=env).returncode


def fixed_checkout(common, revision):
    if not revision or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Specify the complete reviewed V3 implementation commit, not its planning base")
    if git(common, "rev-parse", revision+"^{commit}") != revision:
        raise ValueError("Commit unavailable")
    try:
        git(common, "cat-file", "-e", revision+":DualRep_Dual/v3/queue.py")
    except subprocess.CalledProcessError:
        raise ValueError("Revision contains plans only; commit/review the implementation first") from None
    target = common.parent / ("DuoGS-v3-run-" + revision[:12])
    if ROOT != common and git(ROOT, "rev-parse", "HEAD") == revision and git(ROOT, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD":
        target = ROOT
    if not target.exists():
        git(common, "worktree", "add", "--detach", str(target), revision)
    if (git(target, "rev-parse", "--abbrev-ref", "HEAD") != "HEAD" or
            git(target, "rev-parse", "HEAD") != revision or git(target, "status", "--porcelain", "--untracked-files=all")):
        raise ValueError("Fixed worktree is not clean and detached; will not overwrite it")
    return target


if __name__=="__main__":sys.exit(main())
