"""D010 import adapter. Execute the original 5080 scorer with explicit, checked paths."""
import argparse
import copy
import sys
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OLD = ROOT.parent / "DuoGS-v2-7a24132"
sys.path[:0] = [str(OLD / Path(__file__).parent.resolve().relative_to(ROOT)), str(OLD)]
import actor4_eval as ev
import actor4_eval_report as rep
from DualRep_Dual.v2.actor4_contract import partition
from DualRep_Dual.v2.inputs import child, digest, dump, load, sha

V = ROOT / "output/DualRep_Dual/v2/actor4_bass_074_115"
R = ROOT.parent / "DualRep-V2-runs"
LOCAL = R / "actor4-20261218-181524-4dbf79916cca4da9a237c2ff29a8fbe7/outputs"
BASE = LOCAL / "prep/train"
SCORES = R / "actor4-5080-retry-20261222"
SRC = ROOT / "data/DualGS_Dataset/4K_Actor4_Bass/actor4_bass_v1_074_115/ring8"
L = V / "incoming/Linux3090"
LINUX = "/mnt/data0/4DGS_Projects/DuoGS/output/DualRep_Dual/v2/actor4_bass_074_115"
W = V / "incoming/5090D"
A = W / "actor4-5090D-6060b1a5998c443da3a50c4827d4e074/outputs"
B = W / "actor4-5090D-d822f0b23fac45679a5e5fd1dcbd964c/outputs"
ARMS = ("G-A", "D-A", "A-safe-D", "A-safe-X", "A-safe-D-same")


def require(test, reason):
    if not test:
        raise ValueError(reason)


def paths(name):
    j, k = name.split("-")[:1][0], name.split("-", 2)[-1]
    if name.startswith("A-safe-"):
        parent = L / "shared/motion-A-safe"
        t = L / "binding/A-safe"
        return L / "shared/prepare/train", parent, t/k, t/"warmup", t/"field"
    return A/"prep/train", A/f"motion-{j}", B/f"bind-{j}-A", B/f"bind-{j}-warm", B/f"bind-{j}-field"


def imported_inputs(train, local):
    m = load(train/"v2_inputs.json")
    partition(m)
    spec = copy.deepcopy(m["spec"])
    ref = copy.deepcopy(local["spec"])
    for s in (spec, ref):
        for key in ("ply", "evidence", "evidence_sha256"):
            del s["initialization"][key]
    require(spec == ref and set(m["files"]) == set(local["files"]), "different protocol")
    from PIL import Image
    import hashlib
    pixels = {}
    for rel, h in m["files"].items():
        require(sha(child(train, rel)) == h, "changed "+rel)
        canonical = child(BASE, rel)
        require(sha(canonical) == local["files"][rel], "local source digest changed "+rel)
        if rel.lower().endswith(".png") and local["files"][rel] != h:
            # PNG container identity is not an image equivalence test. Do not
            # relax actual RGB, orientation, alpha, bit depth, size or calibration.
            with Image.open(canonical) as ca, Image.open(child(train, rel)) as cb:
                require(ca.mode == cb.mode == "RGB" and ca.size == cb.size, "image format "+rel)
                a, b = np.asarray(ca), np.asarray(cb)
                require(a.dtype == b.dtype == np.uint8 and np.array_equal(a,b), "different training pixels "+rel)
                pixels[rel] = dict(canonical_png=local["files"][rel], source_png=h,
                    decoded_rgb_sha256=hashlib.sha256(a.tobytes()).hexdigest(), rgb_shape=list(a.shape))
        elif rel != "transforms.json":
            require(local["files"][rel] == h, "different train bytes "+rel)
    diffs = {}
    for x, y in zip(load(train/"transforms.json")["frames"], load(BASE/"transforms.json")["frames"], strict=True):
        key = "transform_matrix"
        diffs[x["file_path"]] = float(np.abs(np.subtract(x.pop(key), y.pop(key))).max())
        require(x == y and diffs[x["file_path"]] < 1e-6, "camera mismatch")
    n, r = m["normalization"], local["normalization"]
    diff = float(np.abs(np.subtract([*n["center"],n["radius"]], [*r["center"],r["radius"]])).max())
    require(n["source"] == r["source"] and diff < 1e-6, "normalization mismatch")
    evidence = train.parent/"init_evidence.json"
    require(sha(evidence) == m["spec"]["initialization"]["evidence_sha256"], "bad init proof")
    raw = (L/"shared/source/actor4_bass_v1_074_115/gap2_roma_init/ring4/data"
           if L in train.parents else Path(local["source"]))
    gen = raw/"roma_init_manifest.json"
    require(load(evidence) == dict(sha256=m["files"]["points3d.ply"], cameras=list(ev.TRAIN),
            source_frame=74, source_generator_manifest=sha(gen),
            consumer_manifest=sha(raw.parent/"run/stage1/manifest.json")), "bad RoMa evidence")
    require(all(load(gen)[x] == load(Path(local["source"])/gen.name)[x]
                for x in ("camera_list","source_split","source_frame","heldout_isolated")), "bad RoMa split")
    return m, dict(matrix_max_abs=diffs, normalization_max_abs=diff, files=len(m["files"]), pixel_equivalence=pixels)


def score(name):
    train, parent, run, warm, field = paths(name)
    out = V / "scores" / name
    ref = load(SCORES/"score-bind-A-safe-A/score_manifest.json")
    require(ev.REPO == OLD and all(sha(OLD/p) == h for p,h in ref["scorer"].items()), "wrong scorer")
    local = ev.open_inputs(BASE)
    m, audit = imported_inputs(train, local)
    def original(path):
        if L in path.parents:
            return LINUX + "/" + path.relative_to(L).as_posix()
        return str(R/path.relative_to(W))
    mapping = {original(p):p for p in (train, parent/"stage1/track", run)}
    mapping[m["source"]] = Path(local["source"])
    def mapped(p):
        return mapping.get(str(p), Path(p))
    def clone(fn, **changes):
        return FunctionType(fn.__code__, dict(fn.__globals__, Path=mapped, **changes), fn.__name__, fn.__defaults__)
    signed = clone(ev.signed_run)
    for folder in (parent, run, warm):
        record, _ = signed(SimpleNamespace(run=folder, inputs=train), m)
        require(record["config"]["data"]["source_path"] == original(train), "wrong prepared input")
    require(load(parent/"stage1/manifest.json")["args"]["motion_folder"] == original(parent/"stage1/track"),
            "wrong parent")
    require(load(warm/"run.json")["archive"] == sha(parent/"stage1/joints/index.json"), "wrong warmup")
    def source_contract(inputs, source, manifest, frames):
        # Canonical RoMa and GT provenance. Also check actual imported transforms against ring8.
        return ev.source_contract(inputs, source, local, frames)
    def output(args):
        return ev.output_path(ev.score_output(SimpleNamespace(**(vars(args) | {"inputs":BASE}))), train.parent)
    runner = clone(ev.score, signed_run=signed, score_output=output, open_inputs=lambda _:m,
                   source_contract=source_contract, checked_model=clone(ev.checked_model, signed_run=signed))
    args = SimpleNamespace(inputs=train, run=run, source=SRC, out=out, frames=None, lpips=True,
                           joints=parent/"stage1/joints", checkpoint=run/"stage2/checkpoints/step_030000.pt",
                           field=field, warmup=warm)
    print(name, {k:v for k,v in audit.items() if k!="pixel_equivalence"}, "byte-different but pixel-identical images", len(audit["pixel_equivalence"]), flush=True)
    runner(args)
    meta, rows, _ = rep.read_scores(out)
    dump(out/"import.json", dict(adapter_sha256=sha(__file__), argv=sys.argv, worktree=str(OLD),
         mapping={k:str(v) for k,v in mapping.items()}, audit=audit, canonical=digest(local),
         original=digest(m), manifest_sha256=sha(out/"score_manifest.json"),
         environment_diff=[k for k in meta["environment"] if meta["environment"][k]!=ref["environment"].get(k)]))
    require(len(rows)==168 and meta["sources"]==ref["sources"], "different GT")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    score(parser.parse_args().arm)
