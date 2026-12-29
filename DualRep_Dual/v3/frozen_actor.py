"""Central freeze of *identified* V1 Actor4 data and dense reference archives.

Only the registered producer paths can generate the committed manifest. Consumers
may rebind paths, never identities or frame inventories.
"""
import argparse
import json
import os
from pathlib import Path

from DualRep_Dual.utils.io import PROJECT_ROOT,file_hash,object_hash,atomic_json
from DualRep_Dual.v2.actor4_contract import source_protected_paths,RING,DEV,HELD

DOC=PROJECT_ROOT/"plans/DualRep_Dual/experiments_v3/docs"
REFERENCES=DOC/"actor4_reference_manifest.json"
SOURCE=DOC/"actor4_source_manifest.json"
RUN="actor4_bass_v1_074_115"
FRAMES=range(74,116)


def read(path):
    obj=json.loads(path.read_text("utf8"));sha=obj.pop("sha256")
    if object_hash(obj)!=sha:raise ValueError("Central Actor4 manifest integrity mismatch")
    return dict(**obj,sha256=sha)


def write(path,body):
    if path.exists():raise FileExistsError(path)
    atomic_json(path,dict(**body,sha256=object_hash(body)))


def identity(path):
    s=path.stat()
    if not s.st_ino:raise ValueError("Filesystem cannot verify Actor4 file identity")
    return s.st_dev,s.st_ino


def origin_roots(main):
    raw=main/"output/DualRep_Dual"/RUN/"gap2_roma_init/ring4/data"
    _,package,authoritative=source_protected_paths(raw)
    return raw,package,authoritative


def no_alias(paths,package,authoritative,kind):
    # Metadata-only scans of quarantined names; do not open or hash their RGB.
    excluded=set()
    for f in FRAMES:
        groups=[("heldout",HELD)]
        if kind=="train":groups.append(("ring8",DEV))
        elif kind=="dev":groups.append(("ring4",RING))
        for group,names in groups:
            for n in names:
                for p in (package/group/str(f)/n,authoritative/str(f)/n):
                    if p.exists():excluded.add(identity(p))
    if any(identity(p) in excluded for p in paths):raise ValueError("Actor4 candidate hardlink aliases a prohibited view")


def calibration_rows(path,names):
    from DualRep_Dual.utils.io import load_colmap_parser
    from DualRep_Dual.utils.data import colmap_directory
    col=colmap_directory(path);parser=load_colmap_parser()
    ext,intp=(parser.read_extrinsics_binary(str(col/"images.bin")),parser.read_intrinsics_binary(str(col/"cameras.bin"))) if (col/"images.bin").exists() else (parser.read_extrinsics_text(str(col/"images.txt")),parser.read_intrinsics_text(str(col/"cameras.txt")))
    out={}
    for e in ext.values():
        n=Path(e.name).name
        if n not in names:continue
        if n in out:raise ValueError("Duplicate calibration camera")
        k=intp[e.camera_id]
        out[n]=dict(model=k.model,dimensions=[k.width,k.height],intrinsics=[float(v) for v in k.params],qvec=[float(v) for v in e.qvec],tvec=[float(v) for v in e.tvec])
    if set(out)!=set(names):raise ValueError("Incomplete Actor calibration")
    return out


def freeze_source(main):
    raw,package,authoritative=origin_roots(main);train={};dev={}
    paths={"train":raw,"dev":package/"ring8"}
    result={}
    for kind,names in (("train",RING),("dev",DEV)):
        selected=paths[kind]
        ps=[selected/str(f)/n for f in FRAMES for n in names]
        no_alias(ps,package,authoritative,kind)
        files={}
        for f in FRAMES:
            for n in names:
                key=f"{f}/{n}";path=selected/key;original=authoritative/key
                h=file_hash(original)
                if not path.samefile(original) and file_hash(path)!=h:raise ValueError("Actor4 source is not authoritative "+key)
                files[key]=h
        result[kind]=dict(files=files,calibration=calibration_rows(selected,names))
    gen=raw/"roma_init_manifest.json";consumer=raw.parent/"run/stage1/manifest.json"
    point=raw/"sparse/0/points3d.ply"
    g=json.loads(gen.read_text());c=json.loads(consumer.read_text())
    if file_hash(point)!=c["initialization"]["sha256"] or not raw.samefile(c["data"]["source_path"]):raise ValueError("V1 historical consumer mismatch")
    if file_hash(g["source_init_path"])!=g["source_init_sha256"]:raise ValueError("V1 RoMa original source mismatch")
    write(SOURCE,dict(schema="actor4-v1-canonical-splits/1",run_id=RUN,frames=list(FRAMES),roots=dict(raw=str(raw),package=str(package),authoritative=str(authoritative)),
        generator_sha=file_hash(gen),consumer_sha=file_hash(consumer),package_manifest_sha=file_hash(package/"manifest.json"),point_sha=file_hash(point),splits=result))


def freeze_reference(main):
    duo=main/"output/DualGS"/RUN/"dense";ft=main.parent/"FreeTimeGSPlusPlus/output"/RUN/"dense"
    specs=[("duogs",duo/"ckt",duo/"cfg_args",duo/"cameras.json"),("ftgspp_dense",ft/"ply",ft/"work/Actor4_Bass/config.toml",ft/"ply/export.json")]
    import tomllib
    native=tomllib.loads(specs[1][2].read_text());export=json.loads(specs[1][3].read_text())
    if len(json.loads(specs[0][3].read_text()))!=71 or len(native["data"]["train_cameras"])!=71 or native["data"]["eval_cameras"] or set(export["frame_times_seconds"])!=set(map(str,FRAMES)):
        raise ValueError("Two V1 dense 71-camera producer metadata do not match expected frame/partition")
    records={}
    for name,path,cfg,meta in specs:
        wanted={f"point_cloud_{f}.ply" for f in FRAMES}
        if {p.name for p in path.glob("*.ply")}!=wanted:raise ValueError("Wrong V1 dense frame inventory")
        records[name]=dict(run_id=RUN+"/dense/"+name,source=str(path),config_path=str(cfg),config_sha256=file_hash(cfg),
            producer_metadata=str(meta),producer_metadata_sha256=file_hash(meta),files={str(f):file_hash(path/f"point_cloud_{f}.ply") for f in FRAMES})
    if records["duogs"]["files"]==records["ftgspp_dense"]["files"]:raise ValueError("Duplicate dense producers")
    write(REFERENCES,dict(schema="V3-fixed-v1-dense-reference/1",frames=list(FRAMES),frozen_protocol="both V1 dense 71-camera trained proxies, not independent geometry truth",references=records))


def verify_actor_candidate(tree,kind,sealed_files=None,raw_locations=None):
    m=read(SOURCE)
    record=m["splits"][kind];names=RING if kind=="train" else DEV
    if calibration_rows(tree,names)!=record["calibration"]:
        raise ValueError("Actor4 calibration differs from central original")
    # Source metadata may be rebound after transport, but the image bytes and
    # calibration always remain tied to this committed independent manifest.
    roots=raw_locations or m["roots"]
    package=Path(roots["package"]);authoritative=Path(roots["authoritative"])
    paths=[tree/key for key in record["files"]]
    if package.is_dir() and authoritative.is_dir():
        no_alias(paths,package,authoritative,kind)
    if sealed_files is not None:
        if any(sealed_files.get(k)!=v for k,v in record["files"].items()):raise ValueError("Actor4 sealed image hashes differ from central manifest (before reads)")
        if kind=="train" and sealed_files.get("points3d.ply")!=m["point_sha"]:raise ValueError("Actor4 initialization changed")
    else:
        if any(file_hash(tree/k)!=v for k,v in record["files"].items()):raise ValueError("Unauthorized Actor4 image bytes")
    return m["sha256"]


def canonical_references(paths,fs):
    m=read(REFERENCES)
    if list(fs)!=m["frames"]:raise ValueError("Wrong central reference frame set")
    out={}
    for name,path in zip(("duogs","ftgspp_dense"),paths):
        wanted=m["references"][name]["files"]
        if {p.name for p in path.glob("*.ply")}!={f"point_cloud_{f}.ply" for f in fs}:raise ValueError("Reference archive frame inventory changed")
        if any(file_hash(path/f"point_cloud_{f}.ply")!=h for f,h in wanted.items()):raise ValueError("Not the frozen original V1 dense reference")
        out[name]=wanted
    return m["sha256"],out


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("freeze-source","freeze-reference"))
    p.add_argument("main",type=Path)
    a=p.parse_args()
    # Caller must select main repository; the data is read-only. Files are
    # generated into this implementation worktree, never the old outputs.
    root=a.main.resolve()
    if root.name!="DuoGS":raise ValueError("Expected the historical main DuoGS checkout")
    if a.action=="freeze-source":freeze_source(root)
    else:freeze_reference(root)
