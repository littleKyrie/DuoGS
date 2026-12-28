"""Actor4 V2: import the frozen A-safe joints, warm up once and train three Linux branches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE if (HERE / "experiment_hosts.py").is_file() else HERE.parents[1]))
from experiment_hosts import HOSTS

PROFILE = HOSTS["linux3090"]
SCRIPTS = Path("plans/DualRep_Dual/experiments_v2/scripts")
GROUPS = ("D", "X", "D-same")
FRAMES = list(range(74, 116))


def read(path):
    return json.loads(path.read_bytes())


def stage_sources(assets, package, images, base):
    """Only the four training cameras are copied. Leave all source manifests intact."""
    from DualRep_Dual.v2.inputs import dump, sha
    from DualRep_Dual.v2.actor4_contract import RING, DEV, HELD

    original = read(assets / "v2_inputs.json")
    evidence = read(assets / "init_evidence.json")
    if (sha(assets / "init_evidence.json") != original["spec"]["initialization"]["evidence_sha256"]
            or sha(assets / "roma_init_manifest.json") != evidence["source_generator_manifest"]
            or sha(assets / "consumer.json") != evidence["consumer_manifest"]):
        raise ValueError("Original RoMa provenance does not match the imported inputs")
    if not (package / "manifest.json").is_file() and (images.parent / package.name / "manifest.json").is_file():
        package = images.parent / package.name
    manifest = read(package / "manifest.json")
    # Keep the server's existing ring8 and heldout directories for evaluation and identity checks.
    if Path(manifest["source"]).resolve() != images:
        local = base / "package"
        local.mkdir(parents=True, exist_ok=True)
        dump(local / "manifest.json", dict(manifest, source=str(images)))
        for split in ("ring8", "heldout"):
            (local / split).symlink_to(package / split, target_is_directory=True)
        package = local

    raw = base / "actor4_bass_v1_074_115/gap2_roma_init/ring4/data"
    consumer = raw.parent / "run/stage1/manifest.json"
    excluded = set()
    for f in FRAMES:
        for split, names in (("ring8", DEV), ("heldout", HELD)):
            for name in names:
                s = (package / split / str(f) / name).stat()
                excluded.add((s.st_dev, s.st_ino))
    for f in FRAMES:
        (raw / str(f)).mkdir(parents=True)
        for name in RING:
            src = images / str(f) / name
            stat = src.stat()
            if (stat.st_dev, stat.st_ino) in excluded:
                raise ValueError(f"Excluded camera alias: {src}")
            shutil.copyfile(src, raw / str(f) / name)
    shutil.copytree(assets / "cal", raw / "sparse/0")
    generator = read(assets / "roma_init_manifest.json")
    generator.update(source_dataset=str(package), source_training_directory=str(package / "ring4"))
    dump(raw / "roma_init_manifest.json", generator)
    receipt = read(assets / "consumer.json")
    receipt["data"]["source_path"] = str(raw)
    consumer.parent.mkdir(parents=True)
    dump(consumer, receipt)
    return raw, consumer


def check_equivalent(assets, train, current):
    """Compare actual RGB and poses across PNG encoders and Windows/Linux line endings."""
    import numpy as np
    from PIL import Image
    from DualRep_Dual.v2.inputs import sha

    old = read(assets / "v2_inputs.json")
    for doc in (old, current):
        if doc["spec"]["frames"] != FRAMES or doc["spec"]["root_seed"] != 17:
            raise ValueError("Wrong Actor4 frame window or seed")
    for key in ("train_files", "streams"):
        if old[key] != current[key]:
            raise ValueError(f"Changed {key}")
    for key in ("calibration", "background", "fps", "reference_size", "development", "heldout"):
        if old["spec"][key] != current["spec"][key]:
            raise ValueError(f"Changed {key}")
    if old["files"]["points3d.ply"] != current["files"]["points3d.ply"]:
        raise ValueError("Different initial point cloud")
    if sha(assets / "transforms.json") != old["files"]["transforms.json"]:
        raise ValueError("Original camera data changed")
    for a, b in zip(read(assets / "transforms.json")["frames"], read(train / "transforms.json")["frames"], strict=True):
        if a.keys() != b.keys() or a["file_path"] != b["file_path"]:
            raise ValueError("Changed camera layout")
        for k in a.keys() - {"file_path"}:
            if not np.allclose(a[k], b[k], rtol=0, atol=1e-10):
                raise ValueError(f"Different camera {a['file_path']} {k}")
    pixels = read(assets / "rgb.json")
    for f in FRAMES:
        for name in old["train_files"]:
            rel = f"{f}/{name}"
            with Image.open(train / rel) as image:
                if hashlib.sha256(image.convert("RGB").tobytes()).hexdigest() != pixels[rel]:
                    raise ValueError(f"Different training pixels: {rel}")


def import_joints(assets, train, dest, current):
    """Create a derived Linux index, retaining Windows provenance and the original tensors."""
    from DualRep_Dual.v2.inputs import digest, dump, sha
    from DualRep_Dual.v2.trajectory import CachedTrajectory

    src = assets / "motion"
    original = digest(read(assets / "v2_inputs.json"))
    parent = read(src / "run.json")
    signature = parent.pop("signature")
    index = read(src / "stage1/joints/index.json")
    meta = index["metadata"]["v2"]
    if (signature != digest(parent) or parent["inputs"] != original or parent["stage"] != "joints"
            or index["metadata"]["input"] != original or meta["spec"] != original
            or meta != read(src / "stage1/manifest.json") or meta["graph"] != "A-safe"
            or parent["experiment"] != meta["experiment"] or meta["experiment"]["group"] != "A-safe"):
        raise ValueError("A-safe archive, parent and original inputs do not match")
    source = CachedTrajectory(src / "stage1/joints", 64 << 20)
    source.verify_integrity()
    if source.frames != FRAMES or source.fps != 30:
        raise ValueError("Unexpected joint frames or cadence")
    for f in FRAMES:
        if sha(src / f"motion/frame_{f}.json") != meta["motion_controls"]["frame_files"][str(f)]:
            raise ValueError(f"Motion record mismatch at {f}")
    # The untouched Windows index and manifests remain in the kit.
    stage = dest / "stage1"
    track = stage / "track"
    track.mkdir(parents=True)
    shutil.copytree(src / "motion", dest / "motion")
    shutil.copytree(src / "stage1/joints/frames", stage / "joints/frames")
    parent["imported_from"] = dict(signature=signature, inputs=original, archive=source.index_hash,
                                   source_run="actor4-20261218-181524-4dbf79916cca4da9a237c2ff29a8fbe7")
    parent["inputs"] = meta["spec"] = index["metadata"]["input"] = digest(current)
    paths = dict(source_path=str(train), ply_path=str(train / "points3d.ply"))
    parent["config"]["data"].update(paths)
    meta["args"].update(paths, motion_folder=str(track), model_path=str(track))
    dump(stage / "joints/index.json", index)
    dump(stage / "manifest.json", meta)
    dump(dest / "run.json", dict(parent, signature=digest(parent)))
    CachedTrajectory(stage / "joints", 64 << 20).verify_integrity()


def prepare(args):
    sys.path[:0] = [str(args.project), str(args.project / SCRIPTS)]
    from prep import actor4
    from DualRep_Dual.v2.actor4_contract import verified
    from DualRep_Dual.v2.inputs import dump

    base = args.out / "shared"
    if (base / "ready.json").is_file():
        return
    print("Preparing training data and importing frozen A-safe joints", flush=True)
    if not (base / "prepare").exists():
        raw, receipt = stage_sources(args.assets, args.package, args.images, base / "source")
        actor4(raw, receipt, base / "prepare", FRAMES, "ring4", 17)
    train = base / "prepare/train"
    current = verified(train)
    check_equivalent(args.assets, train, current)
    import_joints(args.assets, train, base / "motion-A-safe", current)
    dump(base / "ready.json", dict(source=current["source"], frames=FRAMES, train=current["train_files"]))
    print("Inputs ready: 42 frames, shared A-safe archive", flush=True)

def run_batch(args):
    from contextlib import ExitStack
    logs = args.out / "logs"
    common = args.out / "shared"
    bind = args.out / "binding/A-safe"
    warm, field = bind / "warmup", bind / "field"
    entry = args.project / SCRIPTS / "v2.py"
    config = entry.parent.parent / "configs/actor4_direction_dev.yaml"
    shared = ["--inputs", common / "prepare/train", "--config", config,
              "--archive", common / "motion-A-safe/stage1/joints"]

    def launch(label, gpu, action, dest, *extra):
        cmd = [sys.executable, "-B", "-u", entry, action, *shared, *extra, "--out", dest]
        print(f"START {label} GPU {gpu} -> {dest}", flush=True)
        with (logs / f"{label}.log").open("ab") as log:
            proc = subprocess.Popen(cmd, cwd=args.project, stdout=log, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
        print(f"{label} PID {proc.pid}", flush=True)
        return proc

    for label, action, dst, marker, flags in [
        ("warmup", "binding-warmup", warm, "warmup.json", ["--warmup-step", "500"]),
        ("field", "binding-field", field, "binding_receipt.json", ["--warmup", warm, "--route", "F_M"]),
    ]:
        if not (dst / marker).is_file():
            if launch(label, args.gpus[0], action, dst, *flags).wait() or not (dst / marker).is_file():
                raise RuntimeError(f"{label} failed. See {logs / (label + '.log')}")
    jobs = {}
    failed = []
    with ExitStack() as stack:
        for group, gpu in zip(GROUPS, args.gpus):
            dst = bind / group
            if (dst / "cache.json").is_file() and (dst / "stage2/checkpoints/step_030000.pt").is_file():
                print(f"Already complete: {group}", flush=True)
                continue
            if dst.exists():
                print(f"Unfinished output retained: {dst}. No automatic resume.", flush=True)
                failed.append(group)
                continue
            jobs[group] = stack.enter_context(launch(group, gpu, "binding-train", dst, "--warmup", warm,
                                                      "--field", field, "--route", "F_M", "--gate", "strict",
                                                      "--group", group))
        while jobs:
            for group, proc in list(jobs.items()):
                code = proc.poll()
                if code is None:
                    continue
                dst = bind / group
                ok = code == 0 and (dst / "cache.json").is_file() and (dst / "stage2/checkpoints/step_030000.pt").is_file()
                print(f"{'DONE' if ok else 'FAILED'} {group} exit={code}", flush=True)
                if not ok:
                    failed.append(group)
                del jobs[group]
            if jobs:
                time.sleep(2)
    if failed:
        raise RuntimeError(f"Incomplete groups: {failed}. See {logs}")
    print("COMPLETE D X D-same", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("start", "prepare", "status", "worker"))
    p.add_argument("--project", type=Path, default=PROFILE["project"])
    p.add_argument("--package", type=Path, default=PROFILE["package"])
    p.add_argument("--images", type=Path, default=PROFILE["original"])
    p.add_argument("--assets", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--python", type=Path)
    p.add_argument("--gpus", type=int, nargs=3, default=PROFILE["devices"])
    args = p.parse_args()
    if len(set(args.gpus)) != 3:
        p.error("Specify three different GPU IDs for D X D-same")
    args.project = args.project.resolve()
    args.out = (args.out or args.project / "output/DualRep_Dual/v2/actor4_bass_074_115").resolve()
    if not args.assets:
        args.assets = HERE / "assets" if (HERE / "assets").is_dir() else args.project / "actor4_linux_kit/assets"
    args.package, args.images, args.assets = (path.resolve() for path in (args.package, args.images, args.assets))
    logs = args.out / "logs"
    master = logs / "batch.log"
    if args.action == "status":
        print(master)
        if master.exists():
            print("\n".join(master.read_text(errors="replace").splitlines()[-15:]))
        for name in ("warmup", "field", *GROUPS):
            log = logs / f"{name}.log"
            if log.exists():
                with log.open("rb") as f:
                    f.seek(max(0, log.stat().st_size - 4096))
                    print(name, (f.read().decode(errors="replace").strip().splitlines() or ["..."])[-1])
        return
    args.project.resolve(strict=True)
    logs.mkdir(parents=True, exist_ok=True)
    if args.action == "start":
        # Prefer the project's interpreter. The venv executable may itself be a symlink.
        python = args.python or args.project / ".venv/bin/python"
        if not args.python and not python.is_file():
            python = sys.executable
        with master.open("ab") as log:
            child = subprocess.Popen([python, "-B", "-u", Path(__file__).resolve(), "worker", *sys.argv[2:]],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        print(f"Background PID {child.pid}. Follow with: tail -f {master}")
        return
    import fcntl
    with (logs / "batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(time.strftime("%Y-%m-%d %H:%M:%S"), "Actor4 A-safe", args.gpus, flush=True)
        prepare(args)
        if args.action == "worker":
            run_batch(args)


if __name__ == "__main__":
    main()
