"""Prepare a train-only workspace. No evaluator imports, no held-out image reads."""
import hashlib
import json
import math
import os
import platform
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def dump(path, obj):
    with Path(path).open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def exact(obj, keys):
    if set(obj) != set(keys):
        raise ValueError(f"Unexpected/missing keys: {sorted(set(obj)^set(keys))}")


def child(root, relative):
    path = (Path(root)/relative).resolve()
    if Path(root).resolve() not in path.parents:
        raise ValueError(f"Input escapes root: {relative}")
    return path


def output_path(out,*protected):
    """Reserve a not-yet-existing path, independent of the files and directories it reads.

    resolve() follows existing symlinks/junctions. samefile() also checks existing
    ancestor identities (e.g. a mapped Windows drive). No writes occur in this helper.
    """
    out=Path(out)
    def check_components(path):
        if os.name=="nt":
            for part in path.parts[1:]:
                if ":" in part or part.endswith((".", " ")) or Path(part).is_reserved():
                    raise ValueError(f"Ambiguous Windows path: {path}")
    check_components(out.absolute());out=out.resolve()
    if out.exists():raise FileExistsError(f"Output already exists: {out}")
    def ancestors(p):return (p,*p.parents)
    def matches(a,b):
        return a==b or a.exists() and b.exists() and a.samefile(b)
    for value in protected:
        if value is None:continue
        origin=Path(value).resolve(strict=True)
        check_components(origin)
        if any(matches(origin,p) for p in ancestors(out)) or any(matches(out,p) for p in ancestors(origin)):
            raise ValueError(f"Output overlaps read-only source: {origin}")
    return out


def namesafe(name):
    # Be strict across systems, not just while running on Windows.
    from pathlib import PureWindowsPath
    return isinstance(name,str) and bool(re.fullmatch(r"[A-Za-z0-9_.-]+",name)) and name not in (".","..") and not name.endswith(".") and not PureWindowsPath(name).is_reserved()


def directory_identity(path):
    p=Path(path).resolve(strict=True)
    if not p.is_dir():raise ValueError("Expected original source directory")
    st=p.stat()
    return {"device":st.st_dev,"inode":st.st_ino}


def source_image(root,spec,f,name):
    if spec["calibration"]["format"]=="mvkubric":
        return child(root,Path("img")/name/f"img{f:06d}.png")
    return child(root,Path(str(f))/name)


def audit_image_entities(source,spec):
    # Stat declared candidate paths only. Never open held-out images.
    entities={}
    for frame in spec["frames"]:
        for role in ("train","development","heldout"):
            for name in spec[role]:
                p=source_image(source,spec,frame,name)
                if role!="train" and not p.exists():continue
                stat=p.stat()
                identity=(stat.st_dev,stat.st_ino) if stat.st_ino else os.path.normcase(str(p))
                key=(role,name)
                if identity in entities and entities[identity]!=key:
                    raise ValueError(f"Aliased camera images across IDs or splits: {entities[identity]} vs {key}")
                entities[identity]=key


def seeds(root):
    if type(root) is not int or not 0 <= root < 2**32:
        raise ValueError("root_seed must be uint32")
    return {name:int.from_bytes(hashlib.sha256(f"dualrep-v2:{root}:{name}".encode()).digest()[:4],"big")
            for name in ("initial_ply","joints","skins_seed","skins_camera","observation","diagnostics")}


def plan(obj):
    timed = type(obj.get("schema")) is int and obj["schema"] == 2
    exact(obj, ("schema","scene","train","development","heldout","frames","fps",
                "unit","background","root_seed","reference_size","calibration","initialization") + (("time_basis",) if timed else ()))
    if type(obj["schema"]) is not int or obj["schema"] not in (1,2) or not obj["scene"] or not obj["unit"]:
        raise ValueError("Invalid schema/scene/unit")
    if timed and (obj["time_basis"]!="original_frame_index" or obj["fps"]!=1.0 or obj["calibration"]["format"]!="mvkubric"):
        raise ValueError("Index-time schema requires one unit per original MV-Kubric frame; physical FPS is unknown")
    ids = obj["train"]+obj["development"]+obj["heldout"]
    if not obj["train"] or any(not namesafe(x) for x in ids) or len(ids) != len({Path(x).stem.casefold() for x in ids}):
        raise ValueError("Missing, duplicate, overlapping, or unsafe camera name")
    frames=obj["frames"]
    if not frames or any(type(f) is not int or f < 0 for f in frames) or sorted(set(frames))!=frames or (len(frames)>2 and len(set(np.diff(frames)))!=1):
        raise ValueError("Require unique increasing frames at a fixed step")
    if obj["background"] not in ("real","white","black") or not math.isfinite(obj["fps"]) or obj["fps"]<=0:
        raise ValueError("Invalid background/fps")
    if not isinstance(obj["reference_size"],list) or len(obj["reference_size"])!=2 or any(type(x)is not int or x<=0 for x in obj["reference_size"]):
        raise ValueError("reference_size must be two positive integer dimensions")
    seeds(obj["root_seed"])
    cal=obj["calibration"]
    if cal["format"] not in ("transforms","mvkubric","colmap"):
        raise ValueError("Prepare centered pinhole transforms or MV-Kubric calibration first")
    exact(cal,("format","origin","cameras","sha256"))
    if not cal["origin"] or set(cal["cameras"])!=set(obj["train"]) or len(cal["cameras"])!=len(obj["train"]):
        raise ValueError("Calibration provenance must declare the exact selected training views")
    init=obj["initialization"]
    if init["kind"]=="random":
        exact(init,("kind","count","extent"))
        if type(init["count"])is not int or init["count"]<1 or not np.isfinite(init["extent"]) or init["extent"]<=0:
            raise ValueError("Bad random point specification")
    elif init["kind"]=="train_ply":
        exact(init,("kind","ply","sha256","cameras","source_frame","evidence","evidence_sha256"))
        if not init["cameras"] or not set(init["cameras"])<=set(obj["train"]) or init["source_frame"]!=frames[0]:
            raise ValueError("Initialization leakage or bad source frame")
    else:
        raise ValueError("Unknown initialization kind")
    return obj


def provenance():
    root=Path(__file__).resolve().parents[2]
    git=["git","-c","safe.directory="+root.as_posix(),"-C",str(root)]
    rev=subprocess.check_output(git+["rev-parse","HEAD"],text=True).strip()
    paths=[p for base in ("DualRep_Dual","plans/DualRep_Dual/experiments_v2/scripts","gaussian_renderer","arguments","scene","utils") for p in (root/base).rglob("*.py") if "tests" not in p.relative_to(root/base).parts]
    return dict(git=rev,python=platform.python_version(),platform=platform.platform(),
                files={p.relative_to(root).as_posix():sha(p) for p in sorted(paths)})


def calibration_rows(root,spec):
    p=Path(root)/("metadata.yaml" if spec["calibration"]["format"]=="mvkubric" else "transforms.json")
    if spec["calibration"]["format"]=="colmap":
        from DualRep_Dual.utils.data import StreamingDataset, colmap_directory
        from DualRep_Dual.utils.config import DataConfig
        path=colmap_directory(root)
        files=[path/(n+".bin") for n in ("cameras","images")]
        if not all(q.is_file() for q in files):
            files=[path/(n+".txt") for n in ("cameras","images")]
        if digest({q.name:sha(q) for q in files})!=spec["calibration"]["sha256"]:
            raise ValueError("COLMAP calibration pair hash mismatch")
        d=StreamingDataset(DataConfig(source_path=str(root),format="colmap",eval=False))
        return [dict(file_path=name,w=c.width,h=c.height,fl_x=c.fx,fl_y=c.fy,cx=c.width/2,cy=c.height/2,
                     transform_matrix=(np.linalg.inv(c.w2c.astype(np.float64))@np.diag([1,-1,-1,1])).tolist())
                for name in spec["train"] for c in [d.by_name[name]]]
    if sha(p)!=spec["calibration"]["sha256"]:
        raise ValueError("Calibration hash differs from declared source")
    rows=[]
    if spec["calibration"]["format"]=="mvkubric":
        import yaml
        m=yaml.safe_load(p.read_text(encoding="utf8"))
        if any(v not in {f"view_{i}" for i in range(4)} for v in spec["train"]):
            raise ValueError("MV-Kubric training may use view_0..3 only")
        for name in spec["train"]:
            K=np.asarray(m["intrinsic_matrices"][name],float)
            W=np.asarray(m["extrinsic_matrices"][name],float)
            if np.any(m["distortion_matrices"][name]) or not np.allclose(K,[[K[0,0],0,K[0,2]],[0,K[1,1],K[1,2]],[0,0,1]]):
                raise ValueError("Distorted/skewed cameras unsupported")
            rows.append(dict(file_path=name,fl_x=K[0,0],fl_y=K[1,1],cx=K[0,2],cy=K[1,2],
                             w=int(m["camera_widths"][name]),h=int(m["camera_heights"][name]),
                             transform_matrix=(np.linalg.inv(W)@np.diag([1,-1,-1,1])).tolist()))
    else:
        raw=load(p)["frames"]
        by_name={r["file_path"]:r for r in raw}
        if len(by_name)!=len(raw):
            raise ValueError("Duplicate calibration camera")
        rows=[dict(by_name[name]) for name in spec["train"]]
    for row in rows:
        T=np.asarray(row["transform_matrix"],float)
        if T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1]) or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(T[:3,:3]),1,atol=1e-5):
            raise ValueError("Invalid camera pose")
    return rows


def prepare(spec_file, source, out):
    from DualRep_Dual.utils.io import write_point_ply
    from plyfile import PlyData
    spec=plan(load(spec_file))
    source=Path(source).resolve(strict=True)
    init=spec["initialization"]
    out=output_path(out,source,spec_file,init.get("ply"),init.get("evidence"))
    audit_image_entities(source,spec)
    rows=calibration_rows(source,spec)
    init=spec["initialization"]
    if init["kind"]=="train_ply":
        inp=Path(init["ply"]).resolve()
        ev=Path(init["evidence"]).resolve()
        if sha(inp)!=init["sha256"] or sha(ev)!=init["evidence_sha256"]:
            raise ValueError("Initialization files do not match signed provenance")
        record=load(ev)
        if record["sha256"]!=init["sha256"] or set(record["cameras"])!=set(init["cameras"]) or record["source_frame"]!=init["source_frame"]:
            raise ValueError("Generator evidence does not match PLY or view provenance")
    out.mkdir(parents=True,exist_ok=False)
    files={}
    for f in spec["frames"]:
        (out/str(f)).mkdir()
        for row,name in zip(rows,spec["train"]):
            path=source_image(source,spec,f,name)
            dest=out/str(f)/(name+".png" if spec["calibration"]["format"]=="mvkubric" else name)
            if dest.suffix.lower() not in (".png",".jpg",".jpeg"):
                raise ValueError("Training image needs a portable extension")
            with Image.open(path) as img:
                w,h=img.size
                if any(not np.isfinite(row[k]) or row[k]<=0 for k in ("fl_x","fl_y")) or abs(row.get("cx",w/2)-w/2)>.51 or abs(row.get("cy",h/2)-h/2)>.51 or (row.get("w",w),row.get("h",h))!=(w,h):
                    raise ValueError("Mismatch in intrinsics/image dimensions")
                row.update(w=w,h=h)
                rgba=img.convert("RGBA")
                if spec["background"]=="real" and rgba.getchannel("A").getextrema()!=(255,255):
                    raise ValueError("Real background requires opaque RGB")
                bg=255 if spec["background"]=="white" else 0
                rgb=Image.alpha_composite(Image.new("RGBA",img.size,(bg,bg,bg,255)),rgba).convert("RGB")
                # Write PNG losslessly even if the original camera filename ends in .jpg.
                rgb.save(dest,format="PNG")
            files[dest.relative_to(out).as_posix()]=sha(dest)
    if spec["calibration"]["format"]=="mvkubric":
        for row in rows:
            row["file_path"]+=".png"
    dump(out/"transforms.json",dict(frames=rows))
    dest=out/"points3d.ply"
    if init["kind"]=="random":
        rng=np.random.RandomState(seeds(spec["root_seed"])["initial_ply"])
        xyz=rng.uniform(-init["extent"],init["extent"],(init["count"],3))
        rgb=255*(.5+rng.random_sample(xyz.shape)/255*.28209479177387814)
        write_point_ply(dest,xyz,rgb)
    else:
        import shutil
        shutil.copyfile(inp,dest)
    vertex=PlyData.read(str(dest))["vertex"]
    if not len(vertex) or not np.isfinite(np.column_stack([vertex[k] for k in ("x","y","z")])).all():
        raise ValueError("Nonfinite or empty initial PLY")
    centers=np.stack([np.asarray(row["transform_matrix"])[:3,3] for row in rows])
    center=centers.mean(0)
    extent=float(np.linalg.norm(centers-center,axis=1).max()*1.1)
    files.update({"points3d.ply":sha(dest),"transforms.json":sha(out/"transforms.json")})
    manifest=dict(schema="dualrep-v2-input/2",spec=spec,source=str(source),source_identity=directory_identity(source),files=files,
                  train_files=[row["file_path"] for row in rows],streams=seeds(spec["root_seed"]),
                  normalization=dict(center=center.tolist(),radius=extent,source="train_centers_only"))
    dump(out/"v2_inputs.json",manifest)
    return verify(out)


def verify(root):
    root=Path(root).resolve()
    m=load(root/"v2_inputs.json")
    exact(m,("schema","spec","source","source_identity","files","train_files","streams","normalization"))
    s=plan(m["spec"])
    if m["schema"]!="dualrep-v2-input/2" or m["streams"]!=seeds(s["root_seed"]):
        raise ValueError("Bad input version or streams")
    names=[n+".png" if s["calibration"]["format"]=="mvkubric" else n for n in s["train"]]
    rows=load(root/"transforms.json")["frames"]
    if names!=m["train_files"] or [r["file_path"] for r in rows]!=names:
        raise ValueError("Expected and consumed stage camera IDs differ")
    C=np.asarray([np.asarray(row["transform_matrix"])[:3,3] for row in rows],float)
    mean=C.mean(0)
    norm=m["normalization"]
    if norm["source"]!="train_centers_only" or not np.allclose(mean,norm["center"]) or not np.isclose(1.1*np.linalg.norm(C-mean,axis=1).max(),norm["radius"]):
        raise ValueError("Normalization disagrees with training cameras")
    if s["initialization"]["kind"]=="train_ply" and m["files"]["points3d.ply"]!=s["initialization"]["sha256"]:
        raise ValueError("Prepared PLY differs from attested source PLY")
    expect={f"{f}/{n}" for f in s["frames"] for n in names}|{"transforms.json","points3d.ply"}
    actual={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual!=expect|{"v2_inputs.json"} or set(m["files"])!=expect:
        raise ValueError("Training source contains extra or missing files")
    identities=set()
    for k,h in m["files"].items():
        path=child(root,k);stat=path.stat()
        identity=(stat.st_dev,stat.st_ino) if stat.st_ino else os.path.normcase(str(path))
        if identity in identities:raise ValueError("Aliased prepared file: "+k)
        identities.add(identity)
        if sha(path)!=h:
            raise ValueError("Input content changed: "+k)
    return m
