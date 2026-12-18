"""D004 training only: allow the native ring4 protocol BEFORE hashing prepared RGB."""
from pathlib import Path

from .inputs import calibration_rows, digest, directory_identity, load, sha, verify

RING = ["0.png","24.png","30.png","60.png"]
DEV = ["3.png","37.png","50.png","56.png"]
HELD = [f"{i}.png" for i in (2,4,8,11,15,17,21,28,38,74)]


def partition(m):
    s=m["spec"]
    train=RING
    f=s["frames"]
    if (s["scene"]!="Actor4_Bass" or s["unit"]!="Actor4_world" or s["fps"]!=30 or
            s["background"]!="white" or s["reference_size"]!=[2048,1080] or s["schema"]!=1 or
            not isinstance(f,list) or not f or any(type(t) is not int for t in f) or
            not 74<=f[-1]<=115 or f!=list(range(74,f[-1]+1)) or s["train"]!=train or
            s["development"]!=DEV or s["heldout"]!=HELD or m["train_files"]!=train or
            s["calibration"]["format"]!="colmap" or s["calibration"]["cameras"]!=train or
            s["initialization"]["kind"]!="train_ply" or s["initialization"]["source_frame"]!=74 or
            s["initialization"]["cameras"]!=train or
            set(m["files"]) != {f"{i}/{n}" for i in f for n in train}|{"points3d.ply","transforms.json"}):
        raise ValueError("D004 only supports the prepared native Actor4 ring4 split: 0,24,30,60; frames 74..115")


def source_protected_paths(source, *, split="ring4"):
    """Canonical no-write roots of the original V1 generation chain (metadata only)."""
    source=Path(source).resolve(strict=True)
    if (split not in ("ring4","ring8") or
            tuple(source.parts[-4:])!=("actor4_bass_v1_074_115","gap2_roma_init",split,"data") or
            not source.is_dir()):
        raise ValueError(f"Expected the original Actor4 V1 {split} data root")
    history=source.parents[2]
    generator=load(source/"roma_init_manifest.json")
    if generator.get("source_split")!=split or generator.get("heldout_isolated") is not True:
        raise ValueError("Unsafe Actor4 source provenance")
    package=Path(generator["source_dataset"]).resolve(strict=True)
    authoritative=Path(load(package/"manifest.json")["source"]).resolve(strict=True)
    if not package.is_dir() or not authoritative.is_dir():
        raise ValueError("Expected Actor4 source directories")
    return history,package,authoritative


def protected_paths(inputs, manifest=None):
    """Canonical protected roots: complete prepared bundle plus original V1 data.

    The separate prepare parent owns split.json and init_evidence.json.
    No image data, held-out or otherwise, is opened here.
    """
    train=Path(inputs).resolve(strict=True)
    m=load(train/"v2_inputs.json") if manifest is None else manifest
    partition(m)
    source=Path(m["source"]).resolve(strict=True)
    if directory_identity(source)!=m["source_identity"]:
        raise ValueError("Actor4 V1 source directory identity changed")
    if Path(m["spec"]["initialization"]["evidence"]).resolve(strict=True)!=(train.parent/"init_evidence.json").resolve(strict=True):
        raise ValueError("Expected complete prepared Actor4 bundle including init_evidence.json")
    return (train.parent,*source_protected_paths(source))


def verified(root):
    root=Path(root).resolve(strict=True)
    m=load(root/"v2_inputs.json")
    partition(m)
    s=m["spec"]
    raw=Path(m["source"]).resolve(strict=True)
    if tuple(raw.parts[-4:])!=("actor4_bass_v1_074_115","gap2_roma_init","ring4","data") or directory_identity(raw)!=m["source_identity"]:
        raise ValueError("D004 requires the original V1 ring4 RoMa source")
    init=s["initialization"]
    evidence=(root.parent/"init_evidence.json").resolve(strict=True)
    cal=raw/"sparse"/"0"
    if Path(init["evidence"]).resolve()!=evidence or sha(evidence)!=init["evidence_sha256"] or Path(init["ply"]).resolve()!=(cal/"points3d.ply").resolve():
        raise ValueError("Invalid Actor4 RoMa provenance")
    gen_file=raw/"roma_init_manifest.json"
    gen=load(gen_file)
    consumer=raw.parent/"run"/"stage1"/"manifest.json"
    if (gen["source_split"]!="ring4" or sorted(gen["camera_list"])!=[0,24,30,60] or not gen["heldout_isolated"]
            or gen["source_frame"]!=74 or sha(cal/"points3d.ply")!=init["sha256"] or
            digest({n:sha(cal/n) for n in ("images.txt","cameras.txt")})!=s["calibration"]["sha256"] or
            load(evidence)!=dict(sha256=init["sha256"],cameras=RING,source_frame=74,
                                 source_generator_manifest=sha(gen_file),consumer_manifest=sha(consumer))):
        raise ValueError("Actor4 generator, calibration or signed consumer differs")
    # Reject hardlink aliases of the real heldout and development views without
    # reading their pixels. Copied prepared RGBs are checked against their hashes.
    v1=Path(gen["source_dataset"]).resolve(strict=True)
    def identity(path):
        stat=path.stat()
        if not stat.st_ino:
            raise ValueError("Cannot verify image filesystem identity")
        return stat.st_dev,stat.st_ino
    excluded={identity(v1/sub/str(f)/n) for f in s["frames"] for sub,cams in (("heldout",HELD),("ring8",DEV)) for n in cams}
    if any(identity(root/str(f)/n) in excluded or identity(raw/str(f)/n) in excluded for f in s["frames"] for n in RING):
        raise ValueError("Actor4 train camera aliases an excluded image")
    consumer_record=load(consumer)
    if (not raw.samefile(consumer_record["data"]["source_path"]) or
            consumer_record["initialization"]["sha256"]!=init["sha256"]):
        raise ValueError("Stage1 historical consumer does not attest this source")
    authoritative=Path(load(v1/"manifest.json")["source"]).resolve(strict=True)
    canonical=calibration_rows(raw,s)
    if load(root/"transforms.json")!={"frames":canonical}:
        raise ValueError("Staged camera calibration differs from the original train-only camera transforms")
    # Replicate prepare()'s lossless compositing on authorized camera bytes,
    # not the candidate image. Reject a forged manifest before staged PNG reads.
    for f in s["frames"]:
        for row,n in zip(canonical,RING):
            actual=raw/str(f)/n
            origin=authoritative/str(f)/n
            if not origin.samefile(actual) and sha(origin)!=sha(actual):
                raise ValueError(f"RoMa source image differs from canonical Actor4 camera: {f}/{n}")
            if rgb_digest(actual,(row["w"],row["h"]))!=m["files"][f"{f}/{n}"]:
                raise ValueError(f"Prepared RGB is not derived from the authorized Actor4 train camera: {f}/{n}")
    checked=verify(root)
    if checked!=m:
        raise ValueError("Actor4 input manifest changed during verification")
    return checked


def rgb_digest(path,size):
    import hashlib
    import io
    from PIL import Image

    with Image.open(path) as img:
        if img.size!=tuple(size):
            raise ValueError("Canonical RGB dimensions differ from calibration")
        rgba=img.convert("RGBA")
        image=Image.alpha_composite(Image.new("RGBA",img.size,(255,255,255,255)),rgba).convert("RGB")
        buffer=io.BytesIO()
        image.save(buffer,format="PNG")
        return hashlib.sha256(buffer.getbuffer()).hexdigest()
