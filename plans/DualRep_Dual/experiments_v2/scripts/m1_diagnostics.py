"""Standalone D004 M1-A CPU geometry and M1-B frozen Actor4 perturbation diagnostics."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from DualRep_Dual.v2.m1_diagnostics import STRATA, perturb, synthetic


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command")
    a = sub.add_parser("synthetic", help="independent noisy 2D triangulation (CPU)")
    b = sub.add_parser("perturb", help="explicit frozen Actor4 single-GPU diagnostic")
    for q in (a, b):
        q.add_argument("--out", type=Path, required=True, help="new directory only")
        q.add_argument("--seed", type=int, default=0)
    a.add_argument("--trials", type=int, default=512)
    a.add_argument("--focal", type=float, default=700.)
    a.add_argument("--radius", type=float, default=4.)
    a.add_argument("--noise", type=float, default=.35, help="isotropic noise SD in pixels")
    b.add_argument("--inputs", type=Path, required=True, help="train directory from v2.py actor4-prepare")
    b.add_argument("--archive", type=Path, required=True, help="frozen stage1/joints")
    b.add_argument("--legacy-source", type=Path, help="original stage1/manifest.json; required for V1 archive")
    group = b.add_mutually_exclusive_group()
    group.add_argument("--frames", type=int, nargs="+", default=[74,94,115])
    group.add_argument("--all-frames", action="store_true", help="all 42 frames (explicit opt-in)")
    b.add_argument("--samples-per-frame", type=int, default=8)
    b.add_argument("--epsilon-scales", type=float, nargs="+", default=[.1,.3])
    b.add_argument("--strata", choices=STRATA, nargs="+", default=STRATA)
    args = vars(p.parse_args(argv))
    name = args.pop("command")
    if not name:
        p.print_help()
        return
    if name == "synthetic":
        synthetic(**args)
    else:
        if args.pop("all_frames"):
            args["frames"] = list(range(74,116))
        perturb(**args)
    print(args["out"] / "m1_summary.json")


if __name__ == "__main__":
    main()

