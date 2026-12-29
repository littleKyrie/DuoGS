"""Local Actor4 data preparation and the explicit Linux three-GPU queue."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from DualRep_Dual.v3 import queue
from DualRep_Dual.v3.dataset import SCENES, actor, verify_train_paths
from DualRep_Dual.v3.operations import fixed, recipe


UNITS = ("L_AH", "L_S", "L_HS", "L_G", "L_T2", "L_HST2", "L_Tpsd")


def prepare(root, shared):
    target = root / SCENES["Bass42"] / "prepare"
    source = shared / "source/actor4_bass_v1_074_115/gap2_roma_init/ring4/data"

    def check(path):
        seal = verify_train_paths(path, recipe("Bass42", 17, path, "A").data)
        if seal["scene"] != "Bass42":
            raise ValueError(f"Expected sealed Bass42 training data in {path}")
        return seal

    with queue.lock(root / "locks/prepare_L.lock", True):
        if target.exists():
            seal = check(target)
        else:
            if not source.is_dir():
                raise FileNotFoundError(f"Missing V2 ring4 data: {source}. Check --v2-shared.")
            target.parent.mkdir(parents=True, exist_ok=True)
            # Publish only complete inputs. An interrupted import cannot poison a retry.
            with tempfile.TemporaryDirectory(dir=target.parent, prefix=".v2-import-") as tmp:
                staged = Path(tmp) / "prepare"
                actor(source, staged, "train", v2_shared=shared)
                seal = check(staged)
                staged.rename(target)
    print("Bass42 ready", target, seal["placement_fingerprint"], flush=True)
    return seal


def devices(requested):
    inventory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).split()
    available = inventory
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        # Numeric CUDA ordinals may differ from nvidia-smi indices.
        import torch
        visible = [str(torch.cuda.get_device_properties(i).uuid) for i in range(torch.cuda.device_count())]
        by_id = {card.lower().removeprefix("gpu-"): card for card in inventory}
        available = [by_id[uuid.lower().removeprefix("gpu-")] for uuid in visible]
    selected = requested or available
    if len(selected) != 3 or len(set(selected)) != 3 or not set(selected) <= set(available):
        raise ValueError(f"Select three distinct visible GPU UUIDs with --gpus. Available: {available}")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--v2-shared", required=True, type=Path)
    parser.add_argument("--gpus", nargs=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    cards = devices(args.gpus) if args.execute else args.gpus or ["0", "1", "2"]
    lanes = queue.select(queue.matrix("L"), UNITS, cards)
    print(json.dumps({gpu: [r["task_id"] for r in rows] for gpu, rows in lanes.items()}, indent=2), flush=True)
    if not (args.prepare_only or args.execute):
        return
    root = fixed(args.revision)
    prepare(root, args.v2_shared)
    if args.execute:
        print("Explicit L run: eight arms, no hardware receipt or budget trimming", flush=True)
        if not queue.execute(lanes, "L", args.revision, shared_bass=True):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
