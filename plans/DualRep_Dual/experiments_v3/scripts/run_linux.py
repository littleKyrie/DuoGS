"""Linux 3x3090 launcher. Keep the checkout and interpreter on this host."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from run_v3 import ROOT, fixed_checkout, git


def interpreter(common, execute):
    shared = common / ".venv"
    python = shared / "bin/python"
    if python.is_file():
        return python
    if not execute:
        return Path(sys.executable)
    if shared.exists() or shared.is_symlink():
        raise RuntimeError(f"Missing {python}. Existing .venv left untouched.")
    prefix = os.environ.get("CONDA_PREFIX")
    if not prefix or not (Path(prefix) / "bin/python").is_file():
        raise RuntimeError("Activate the V2 Conda environment or use the main repository .venv")
    # Use a directory alias so operations.fixed and all children see the same environment.
    shared.symlink_to(Path(prefix).resolve(), target_is_directory=True)
    print(f"Linked {shared} -> {prefix}", flush=True)
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Run all eight L arms without hardware budget trimming")
    mode.add_argument("--prepare-only", action="store_true", help="Build and validate local V3 inputs only")
    parser.add_argument("--revision", help="Full commit to reuse, default HEAD")
    parser.add_argument("--gpus", nargs=3, help="Three physical GPU UUIDs in lane order")
    parser.add_argument("--v2-shared", type=Path, help="Override the V2 actor4_bass_074_115/shared directory")
    args = parser.parse_args()
    common = (ROOT / git(ROOT, "rev-parse", "--git-common-dir")).resolve().parent
    revision = args.revision or git(ROOT, "rev-parse", "HEAD")
    shared = args.v2_shared or common / "output/DualRep_Dual/v2/actor4_bass_074_115/shared"
    active = args.execute or args.prepare_only
    target = fixed_checkout(common, revision) if active else ROOT
    if not (target / "DualRep_Dual/v3/linux.py").is_file():
        parser.error("Linux launcher absent from the selected commit. Sync the Linux changes first.")
    python = interpreter(common, active)
    cmd = [str(python), "-B", "-m", "DualRep_Dual.v3.linux", "--revision", revision,
           "--v2-shared", str(shared.resolve())]
    if args.gpus:
        cmd.extend(["--gpus", *args.gpus])
    if active:
        cmd.append("--execute" if args.execute else "--prepare-only")
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2",
               PYTHONDONTWRITEBYTECODE="1")
    print("Linux V3", revision, python, shared, flush=True)
    return subprocess.run(cmd, cwd=target, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
