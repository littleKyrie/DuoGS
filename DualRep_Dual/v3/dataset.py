"""Physical split construction. Stage-1/2 accept only a sealed four-camera tree."""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

from DualRep_Dual.utils.io import atomic_json, file_hash, object_hash

N3_NAMES = ("cam01", "cam10", "cam13", "cam20")
ACTOR_TRAIN = ("0","24","30","60")
ACTOR_DEV = ("3","37","50","56")
SCENES = {"Bass42":"bass074_115","Cook50":"cook000_049","Flame50":"flame000_049"}


def frames(scene):
    return range(74,116) if scene=="Bass42" else range(50)


def llff(row):
    pose=np.asarray(row,dtype=np.float64).reshape(17)
    raw=pose[:15].reshape(3,5)
    h,w,f=raw[:,4]
    if (not np.isfinite(pose).all() or min(h,w,f)<=0 or pose[-1]<=pose[-2] or pose[-2]<=0):
        raise ValueError("Invalid LLFF bounds/intrinsics")
    # Stored down/right/back -> OpenGL right/up/back. Reader applies GL->CV exactly once.
    gl=np.eye(4)
    gl[:3,:4]=np.stack((raw[:,1],-raw[:,0],raw[:,2],raw[:,3]),axis=1)
    r=gl[:3,:3]
    if not np.allclose(r.T@r,np.eye(3),atol=1e-4) or not np.isclose(np.linalg.det(r),1.,atol=1e-4):
        raise ValueError("Nonrigid LLFF rotation")
    return gl,h,w,f


def link(source,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists(): raise FileExistsError(dest)
    try: os.link(source,dest)
    except OSError: shutil.copyfile(source,dest)


def write_seal(root,scene,kind,extra):
    records={p.relative_to(root/kind).as_posix():file_hash(p) for p in sorted((root/kind).rglob("*")) if p.is_file()}
    sig=dict(scene=scene,kind=kind,files=records,**extra)
    atomic_json(root/(kind+"_seal.json"),dict(**sig,sha256=object_hash(sig)))


def placement_fingerprint(seal):
    # Content identity deliberately excludes machine-local source paths and locators.
    origin={k:seal[k] for k in ('poses_sha','row_mapping','timestamps','actor_canonical_sha256') if k in seal}
    return object_hash(dict(scene=seal['scene'],kind=seal['kind'],files=seal['files'],cameras=sorted(seal['cameras']),resolution=seal['resolution'],**origin))


def require_current_initialization(seal):
    """Formal execution requires explicitly identifiable initialization; historical evidence remains readable."""
    if seal['scene']=='Bass42':return "actor4-registered-sparse"
    q=seal["initialization"]
    protocols={"common-grid":"v3-common-grid-indoor/1"}
    mode=q.get('track_mode');protocol=protocols.get(mode)
    if protocol is None or q.get('initialization_protocol')!=protocol:
        raise ValueError("Unknown/legacy N3DV initialization protocol: regenerate explicit train-only evidence")
    w=q['worker']
    if (w['model']!='indoor' or w['dense']!=(mode=='common-grid') or q['points']<15000 or
            len(q['per_fold_counts'])!=4 or min(q['per_fold_counts'])<100 or q['invalid_loo_by_fold']!=[0]*4 or
            q.get('camera_order')!=sorted(n+'.png' for n in N3_NAMES)):
        raise ValueError("N3DV initialization proof violates current protocol")
    if mode=='common-grid' and (w['grid_stride'],w['certainty_min'],w['cycle_max_px'])!=(3,.5,2.):
        raise ValueError("Changed common-grid optical support parameters")
    print("N3DV initialization protocol:",protocol)
    return protocol


def verify_train_paths(root, data):
    source=(root/"train").resolve()
    if source != Path(data.source_path).resolve() or (source/"points3d.ply").resolve()!=Path(data.ply_path).resolve():
        raise ValueError("Training config must name the sealed train root and its exact initialization PLY")
    seal=verify_train(root)
    bass=seal["scene"]=="Bass42";fs=frames(seal["scene"])
    if (data.frames!=list(fs) or data.fps!=30 or data.resolution!=(2 if bass else 1) or data.white_background!=bass
            or data.format!=("colmap" if bass else "transforms") or data.eval or data.allow_random_init):
        raise ValueError("Training config differs from sealed scene protocol")
    return seal


def n3_identity(data):
    expected={f"cam{i:02d}":i for i in range(21)}
    if data["row_mapping"]!=expected or not re.fullmatch("[a-f0-9]{64}",data["poses_sha"]):raise ValueError("N3DV source calibration identity invalid")
    stamps=data["timestamps"]
    if set(stamps)!=set(data["cameras"]):raise ValueError("N3DV timestamp camera set differs")
    t=np.asarray(list(stamps.values()),dtype=np.float64)
    if t.shape!=(len(stamps),50) or not np.isfinite(t).all() or np.ptp(t,axis=0).max()>.0001 or not np.allclose(t-t[:,:1],np.arange(50)[None]/30,atol=.0001,rtol=0):
        raise ValueError("N3DV incomplete or desynchronized absolute frame timestamps")
    return t[0]


def match_splits(train,dev):
    if train["scene"]!=dev["scene"] or train["kind"]!="train" or dev["kind"]!="dev":raise ValueError("Different split scene/role")
    if train["scene"]=="Bass42":
        if train["actor_canonical_sha256"]!=dev["actor_canonical_sha256"]:raise ValueError("Different Actor4 canonical provenance")
    elif (train["poses_sha"]!=dev["poses_sha"] or train["row_mapping"]!=dev["row_mapping"]
            or not np.allclose(n3_identity(train),n3_identity(dev),atol=.0001,rtol=0)):
        raise ValueError("N3DV train/dev calibration, camera rows or absolute timestamps differ")


def verify_seal(root,kind):
    p=root/(kind+"_seal.json")
    data=json.loads(p.read_text("utf8"))
    sha=data.pop("sha256")
    if sha!=object_hash(data) or data["kind"]!=kind or data["scene"] not in SCENES:
        raise ValueError("Invalid prepared data signature")
    tree=root/kind
    if tree.is_symlink() or root.resolve()!=tree.resolve().parent:
        raise ValueError("Prepared split escapes its declared root")
    files=list(tree.rglob("*"))
    # Reject additions or aliases by names and calibration before opening any image bytes.
    if any(p.is_symlink() or tree.resolve() not in p.resolve().parents for p in files):
        raise ValueError("Symlink/reparse escape in prepared split")
    names=ACTOR_TRAIN if data["scene"]=="Bass42" and kind=="train" else ACTOR_DEV if data["scene"]=="Bass42" else N3_NAMES if kind=="train" else tuple(f"cam{i:02d}" for i in range(21) if f"cam{i:02d}" not in N3_NAMES)
    expected={f"{f}/{n}.png" for f in frames(data["scene"]) for n in names}
    calibration={"sparse/0/cameras.txt","sparse/0/images.txt"} if data["scene"]=="Bass42" else {"transforms.json"}
    allowed=expected|calibration|({"points3d.ply"} if kind=="train" else set())
    actual_names={p.relative_to(tree).as_posix() for p in files if p.is_file()}
    if actual_names!=allowed or set(data["files"])!=allowed or set(data["cameras"])!=set(names):
        raise ValueError("Physical split whitelist mismatch (rejected before RGB reads)")
    if data["scene"]=="Bass42":
        from DualRep_Dual.utils.io import load_colmap_parser
        parser=load_colmap_parser()
        specs=parser.read_extrinsics_text(str(tree/"sparse/0/images.txt"))
        calibration_names={e.name for e in specs.values()}
        if len(specs)!=len(names):raise ValueError('Duplicate/unexpected cameras')
    else:
        calib=json.loads((tree/"transforms.json").read_text("utf8"))
        calibration_names={e['file_path'] for e in calib['frames']}
        if len(calib['frames'])!=len(names):raise ValueError('Duplicate/unexpected camera')
    if calibration_names!={n+".png" for n in names}:
        raise ValueError("Unexpected camera in calibration (before RGB reads)")
    if data['scene']=='Bass42':
        from DualRep_Dual.v3.frozen_actor import verify_actor_candidate
        if data.get('actor_canonical_sha256')!=verify_actor_candidate(tree,kind,data['files']):raise ValueError('Actor canonical source signature mismatch')
    else:n3_identity(data)
    actual={n:file_hash(tree/n) for n in actual_names}
    if actual!=data["files"]:
        raise ValueError("Missing, extra or modified prepared input")
    return dict(**data,sha256=sha,placement_fingerprint=placement_fingerprint(data))


def verify_train(root):
    data=verify_seal(root,"train")
    names=ACTOR_TRAIN if data["scene"]=="Bass42" else N3_NAMES
    if set(data["cameras"])!=set(names) or "points3d.ply" not in data["files"]:
        raise ValueError("Train-only inventory or frozen initialization missing")
    from DualRep_Dual.utils.config import DataConfig
    from DualRep_Dual.utils.data import StreamingDataset
    fs=frames(data["scene"])
    ds=StreamingDataset(DataConfig(source_path=str(root/"train"),frame_st=fs.start,frame_ed=fs.stop))
    if set(ds.train_names)!={n+".png" for n in names}: raise ValueError("Calibration includes nontrain camera")
    for f in fs:
        if {x.name for x in (root/"train"/str(f)).iterdir()} != set(ds.train_names):
            raise ValueError("Missing or extra camera in physical training directory")
    if data["scene"]!="Bass42":
        q=data["initialization"]
        if not q["accepted"] or q["loo_median_px"]>2 or q["loo_p90_px"]>5:
            raise ValueError("Failed training camera reprojection gate")
    return data


def verify_v2_actor(shared, source, point):
    """Bind a transported V2 ring4 export to its local evidence and frozen V3 PLY."""
    from DualRep_Dual.v2.actor4_contract import partition, RING
    from DualRep_Dual.v2.inputs import digest, load
    from DualRep_Dual.v3.frozen_actor import SOURCE, read

    manifest = shared / "prepare/train/v2_inputs.json"
    evidence = shared / "prepare/init_evidence.json"
    inputs = load(manifest)
    partition(inputs)
    spec = inputs["spec"]
    init = spec["initialization"]
    point_sha = file_hash(point)
    expected = dict(sha256=point_sha, cameras=RING, source_frame=74,
                    source_generator_manifest=file_hash(source / "roma_init_manifest.json"),
                    consumer_manifest=file_hash(source.parent / "run/stage1/manifest.json"))
    calibration = {name: file_hash(point.parent / name) for name in ("images.txt", "cameras.txt")}
    if (spec["frames"] != list(frames("Bass42")) or
            digest(calibration) != spec["calibration"]["sha256"] or
            point_sha != read(SOURCE)["point_sha"] or point_sha != init["sha256"] or
            point_sha != inputs["files"]["points3d.ply"] or
            file_hash(evidence) != init["evidence_sha256"] or load(evidence) != expected):
        raise ValueError("V2 ring4 initialization, calibration or provenance mismatch")
    return dict(inputs_sha256=file_hash(manifest), evidence_sha256=init["evidence_sha256"])


def actor(source,root,kind,*,v2_shared=None):
    names=ACTOR_TRAIN if kind=="train" else ACTOR_DEV
    source=source.resolve()
    from DualRep_Dual.v3.frozen_actor import verify_actor_candidate
    locations = None
    if v2_shared is not None:
        if kind != "train":
            raise ValueError("Only the V2 training export can be imported")
        package = Path(json.loads((source / "roma_init_manifest.json").read_text("utf8"))["source_dataset"])
        if (package / "manifest.json").is_file():
            locations = dict(package=package, authoritative=json.loads(
                (package / "manifest.json").read_text("utf8"))["source"])
    canonical=verify_actor_candidate(source,kind,raw_locations=locations)
    out=root/kind
    out.mkdir(parents=True,exist_ok=False)
    from DualRep_Dual.utils.io import load_colmap_parser
    from DualRep_Dual.utils.data import colmap_directory
    col=colmap_directory(source); parser=load_colmap_parser()
    ext,intp=(parser.read_extrinsics_binary(str(col/"images.bin")),parser.read_intrinsics_binary(str(col/"cameras.bin"))) if (col/"images.bin").exists() else (parser.read_extrinsics_text(str(col/"images.txt")),parser.read_intrinsics_text(str(col/"cameras.txt")))
    selected={Path(e.name).stem:e for e in ext.values() if Path(e.name).stem in names}
    if set(selected)!=set(names) or (kind=="train" and len(ext)!=4):
        raise ValueError("Unexpected camera set in Actor calibration")
    # Re-emit only allowed camera metadata; never open sealed held-out RGB.
    sparse=out/"sparse/0";sparse.mkdir(parents=True)
    camlines=[];imglines=[]
    for i,n in enumerate(names,1):
        e=selected[n];intr=intp[e.camera_id]
        if intr.model not in ("PINHOLE","SIMPLE_PINHOLE"): raise ValueError("Distorted Actor camera")
        camlines.append(" ".join(map(str,[i,intr.model,intr.width,intr.height,*intr.params])))
        imglines.extend([" ".join(map(str,[i,*e.qvec,*e.tvec,i,n+".png"])),""])
        for f in frames("Bass42"): link(source/str(f)/(n+".png"),out/str(f)/(n+".png"))
    # Match the original 5080 calibration bytes for cross-host placement fingerprints.
    newline = "\r\n" if v2_shared is not None else os.linesep
    for name, lines in (("cameras.txt", camlines), ("images.txt", imglines)):
        (sparse / name).write_bytes((newline.join(lines) + newline).encode("utf8"))
    extra=dict(cameras=list(names),source=str(source),resolution=2,actor_canonical_sha256=canonical)
    if kind=='train':
        origin=json.loads((source/"roma_init_manifest.json").read_text("utf8"))
        consumer=json.loads((source.parent/"run/stage1/manifest.json").read_text("utf8"))
        if (origin["source_split"]!="ring4" or origin["camera_list"]!=[0,24,30,60] or origin["source_frame"]!=74 or
                not origin["heldout_isolated"] or file_hash(col/"points3d.ply")!=consumer["initialization"]["sha256"]):
            raise ValueError("Actor first-frame RoMa provenance mismatch")
        if v2_shared is not None:
            extra["v2_export"] = verify_v2_actor(v2_shared, source, col / "points3d.ply")
        elif file_hash(origin["source_init_path"]) != origin["source_init_sha256"]:
            raise ValueError("Actor first-frame RoMa provenance mismatch")
        link(col/"points3d.ply",out/"points3d.ply");extra["initialization"]=origin
    write_seal(root,"Bass42",kind,extra)


def video_probe(video):
    args=["ffprobe","-v","error","-select_streams","v:0","-read_intervals","%+#100",
          "-show_entries","stream=width,height,avg_frame_rate:frame=best_effort_timestamp_time","-of","json",str(video)]
    data=json.loads(subprocess.check_output(args))
    stream=data["streams"][0]
    pts=np.array([float(x["best_effort_timestamp_time"]) for x in data["frames"][:50]])
    if len(pts)!=50 or not np.isfinite(pts).all() or abs(float(Fraction(stream["avg_frame_rate"]))-30)>1e-3 or not np.allclose(pts-pts[0],np.arange(50)/30,atol=.0001):
        raise ValueError("Nonuniform 30 FPS or incomplete first 50 video frames")
    return stream,pts


def n3dv(source,root,scene,kind):
    if source.name!={"Cook50":"cook_spinach","Flame50":"flame_steak"}[scene]:
        raise ValueError("Video directory does not match scene")
    videos=sorted(source.glob("cam*.mp4"))
    if len(videos)!=21 or [p.stem for p in videos]!=[f'cam{i:02d}' for i in range(21)]:raise ValueError('Cook/Flame require complete 21-camera mapping')
    if not all(re.fullmatch(r"cam\d{2}",p.stem) for p in videos): raise ValueError("Ambiguous camera name")
    poses=np.load(source/"poses_bounds.npy",allow_pickle=False)
    if poses.shape!=(len(videos),17) or not set(N3_NAMES)<={v.stem for v in videos}: raise ValueError("LLFF row count")
    out=root/kind;out.mkdir(parents=True,exist_ok=False)
    rows={p.stem:i for i,p in enumerate(videos)}
    cameras=[]; stamps={}
    for p in videos:
        if (p.stem in N3_NAMES)!=(kind=="train"): continue
        # Calibration dimensions can be an LLFF reference size; scale K to decoded RGB explicitly.
        gl,h,w,f=llff(poses[rows[p.stem]])
        st,pts=video_probe(p)
        if (st["width"],st["height"])!=(2704,2028) or not math.isclose(w/h,1352/1014,rel_tol=.002):
            raise ValueError("Unexpected video dimensions/aspect for frozen half-resolution protocol")
        stamps[p.stem]=pts.tolist()
        scratch=out/("_decode_"+p.stem);scratch.mkdir()
        subprocess.run(["ffmpeg","-nostdin","-v","error","-i",str(p),"-frames:v","50","-vf","scale=1352:1014:flags=lanczos","-pix_fmt","rgb24","-start_number","0",str(scratch/"%03d.png")],check=True)
        for frame in range(50):
            dest=out/str(frame)/(p.stem+".png");dest.parent.mkdir(exist_ok=True)
            (scratch/f"{frame:03d}.png").replace(dest)
        scratch.rmdir()
        cameras.append(dict(file_path=p.stem+".png",w=1352,h=1014,fl_x=float(f*1352/w),fl_y=float(f*1014/h),cx=676.,cy=507.,transform_matrix=gl.tolist()))
    if np.ptp(np.asarray(list(stamps.values())),axis=0).max()>.0001: raise ValueError("Camera timestamps are not synchronized")
    atomic_json(out/"transforms.json",dict(frames=cameras))
    meta=dict(cameras=sorted(stamps),poses_sha=file_hash(source/"poses_bounds.npy"),row_mapping=rows,timestamps=stamps,resolution=1,
              source=str(source),source_sha256={n:file_hash(source/(n+".mp4")) for n in stamps})
    n3_identity(meta)
    if kind=='dev':
        prior=root/'train_seal.json'
        if prior.exists():
            train=json.loads(prior.read_text());match_splits(train,dict(scene=scene,kind='dev',**meta))
        elif (root/'train_extracted.json').exists():
            train=json.loads((root/'train_extracted.json').read_text());match_splits(dict(**train,kind='train'),dict(scene=scene,kind='dev',**meta))
        write_seal(root,scene,kind,meta)
    else: atomic_json(root/"train_extracted.json",dict(scene=scene,**meta))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("scene",choices=SCENES);p.add_argument("kind",choices=("train","dev"))
    p.add_argument("source",type=Path);p.add_argument("root",type=Path)
    a=p.parse_args()
    if a.source.resolve()==a.root.resolve() or a.source.resolve() in a.root.resolve().parents: raise ValueError("Cannot write in raw source")
    if a.scene=="Bass42": actor(a.source,a.root,a.kind)
    else: n3dv(a.source,a.root,a.scene,a.kind)


if __name__=="__main__":main()
