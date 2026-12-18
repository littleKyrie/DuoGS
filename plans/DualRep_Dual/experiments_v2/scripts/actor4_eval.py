"""Score frozen Actor4 artifacts on the ring4 development views; never select model/thresholds."""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from DualRep_Dual.v2.inputs import child, digest, dump, load, output_path, sha

TRAIN = ("0.png", "24.png", "30.png", "60.png")
DEV = ("3.png", "37.png", "50.png", "56.png")
HELD = tuple(f"{v}.png" for v in (2, 4, 8, 11, 15, 17, 21, 28, 38, 74))
METRICS = ("psnr", "foreground_psnr", "ssim", "lpips")
COLUMNS = ("frame", "camera", *METRICS, "fg_pixels", "image_pixels")
PROTOCOL = "Actor4_Bass/ring4-internal/V1-image-recipe/1"


def frames_ok(frames):
    if (not isinstance(frames, list) or not frames or any(type(f) is not int or not 74 <= f <= 115 for f in frames)
            or frames != sorted(set(frames))):
        raise ValueError("Actor4 frames must be unique and increasing in 74..115")


def open_inputs(root):
    from DualRep_Dual.v2.actor4_contract import verified

    # Authenticate canonical inputs and reject excluded-image aliases before
    # hashing any staged RGB. Generic self-attested verification is not enough.
    return verified(root)


def source_contract(inputs, source, m, frames):
    from DualRep_Dual.utils.config import DataConfig
    from DualRep_Dual.utils.data import StreamingDataset
    import numpy as np

    init = m["spec"]["initialization"]
    if sha(init["evidence"]) != init["evidence_sha256"]:
        raise ValueError("RoMa evidence changed")
    raw = Path(m["source"])
    gen = raw / "roma_init_manifest.json"
    if sha(gen) != load(init["evidence"])["source_generator_manifest"]:
        raise ValueError("RoMa generator changed")
    generator = load(gen)
    if generator["source_split"] != "ring4" or not generator["heldout_isolated"]:
        raise ValueError("Wrong initialization source partition")
    v1 = Path(generator["source_dataset"]).resolve(strict=True)
    source = source.resolve(strict=True)
    if not source.samefile(v1 / "ring8"):
        raise ValueError(f"--source must be the RoMa source dataset's ring8: {v1 / 'ring8'}")
    manifest = load(v1 / "manifest.json")
    for k, ids in (("ring4", TRAIN), ("ring8", TRAIN + DEV), ("heldout", HELD)):
        if sorted(f"{i}.png" for i in manifest["views"][k]) != sorted(ids):
            raise ValueError("V1 split manifest differs from frozen protocol")
    if (manifest["start"], manifest["end_exclusive"], manifest["fps"]) != (74, 116, 30):
        raise ValueError("Wrong V1 source sequence")
    ds = StreamingDataset(DataConfig(source_path=str(source), format="colmap", resolution=2, eval=False,
                                     frame_st=frames[0], frame_ed=frames[-1]+1, white_background=True))
    if sorted(ds.train_names) != sorted(TRAIN + DEV) or ds.eval_names:
        raise ValueError("Wrong ring8 calibration")
    for row in load(inputs / "transforms.json")["frames"]:
        c = ds.by_name[row["file_path"]]
        if ((row["w"], row["h"]) != (c.width, c.height)
                or not np.allclose([row["fl_x"], row["fl_y"]], [c.fx, c.fy], rtol=0, atol=1e-6)
                or not np.allclose(np.asarray(row["transform_matrix"]) @ np.diag([1,-1,-1,1]),
                                   np.linalg.inv(c.w2c.astype(float)), rtol=0, atol=1e-6)):
            raise ValueError("Ring8 calibration differs from prepared ring4 world")
    source_cal = source / "sparse/0"
    paths = [source_cal / f"{n}.bin" for n in ("images", "cameras")]
    if not all(p.is_file() for p in paths):
        paths = [source_cal / f"{n}.txt" for n in ("images", "cameras")]
    keys = {}
    # Check filesystem identity before opening any pixels. No decoding or
    # hashing of heldout files, even for this cross-partition alias check.
    for f in frames:
        for name in (*HELD, *TRAIN, *DEV):
            base = v1 / "heldout" if name in HELD else source
            p = child(base, f"{f}/{name}")
            st = p.stat()
            if not st.st_ino or (st.st_dev, st.st_ino) in keys:
                raise ValueError(f"Missing identity or duplicate source image at {f}/{name}")
            keys[st.st_dev, st.st_ino] = (f, name)
    # Confirm the selected GT bytes really descend from the named Actor4 source.
    original = Path(manifest["source"]).resolve(strict=True)
    for f in frames:
        for n in DEV:
            archived, raw_rgb = child(source,f"{f}/{n}"), child(original,f"{f}/{n}")
            if not archived.samefile(raw_rgb) and sha(archived) != sha(raw_rgb):
                raise ValueError(f"Selected validation RGB differs from the V1 source at {f}/{n}")
    proof = dict(v1_manifest=sha(v1 / "manifest.json"), calibration={p.name:sha(p) for p in paths},
                 gt={f"{f}/{n}":sha(child(source,f"{f}/{n}")) for f in frames for n in DEV})
    return ds, proof


def image_metrics(raw, target, ssim, perceptual=None):
    import torch

    if (raw.ndim != 3 or raw.shape[0] != 3 or raw.shape != target.shape or not raw.isfinite().all()
            or not target.isfinite().all() or target.min() < 0 or target.max() > 1):
        raise ValueError("Invalid renderer/target RGB or mismatched shape")
    pred = raw.clamp(0, 1)
    mask = target.amin(0) < 245/255
    err = (pred - target).square()
    db = lambda mse: -10 * math.log10(max(float(mse), 1e-12))
    lp = None if perceptual is None else float(perceptual(pred[None]*2-1, target[None]*2-1).mean())
    vals = dict(psnr=db(err.mean()), foreground_psnr=db(err[:,mask].mean()) if mask.any() else None,
                ssim=float(ssim(pred, target)), lpips=lp, fg_pixels=int(mask.sum()), image_pixels=mask.numel())
    if not all(math.isfinite(x) for x in vals.values() if x is not None):
        raise ValueError("Nonfinite metric")
    return vals


def signed_run(args, m):
    record = load(args.run / "run.json")
    sig = record.pop("signature")
    if sig != digest(record) or record["inputs"] != digest(m):
        raise ValueError("Run signature/input mismatch")
    cfg = record["config"]["data"]
    if (cfg["resolution"] != 2 or not cfg["white_background"] or cfg["fps"] != 30 or cfg["eval"]
            or Path(cfg["source_path"]).resolve() != args.inputs.resolve()
            or list(range(cfg["frame_st"], cfg["frame_ed"], cfg["frame_step"])) != m["spec"]["frames"]):
        raise ValueError("Run data settings differ from frozen half-resolution protocol")
    return record, sig


def frozen_skin_view(model, trajectory, step, configured_degree):
    # Match the renderer activation on the last completed training iteration, not the
    # next update or the default (all SH bands). Higher-order inherited coefficients
    # can already be nonzero before they are activated.
    if type(step) is not int or step < 1 or type(configured_degree) is not int or not 0 <= configured_degree <= 3:
        raise ValueError("Invalid Skins checkpoint step/SH schedule")
    requested = min((step - 1)//1000, configured_degree)
    active = min(requested, model.appearance.sh_degree)
    def at(frame):
        view = model.at(frame, trajectory, sh_degree=requested)[0]
        if view.active_sh_degree != active:
            raise ValueError("Skins renderer SH activation differs from checkpoint schedule")
        return view
    return at, dict(policy="last_completed_training_iteration",step=step,configured_max=configured_degree,
                    stored_max=model.appearance.sh_degree,requested=requested,active=active)


def training_controls(r):
    # Group and exact trained tensor hashes are treatment outputs, not fixed training budgets.
    return {k:r[k] for k in ("stage","mode","baseline_kind","config","streams","env","cache_mib","pixel_recipe")} | {
        "training_code":digest(r["code"]), "input_signature":r["inputs"]}


def arm_id(record, joint):
    jexp = joint.get("experiment") or {}
    sexp = record.get("experiment") or {}
    if record["stage"] == "joints":
        skin = None
    elif sexp.get("kind") == "binding-child":
        skin = sexp["group"]
    else:
        skin_cfg = record["config"]["skins"]
        skin = "native:"+skin_cfg["strategy"]+":"+str(skin_cfg["position"].get("neighbor_mode"))
    return dict(joints=jexp.get("group",joint["baseline_kind"]),skins=skin,
                joints_kind=jexp.get("kind","staged-baseline"),skins_kind=sexp.get("kind","staged-baseline") if skin else None)


def checked_model(args, m, record, sig, frames, device):
    import torch
    from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
    from DualRep_Dual.training_resume.skin_resume import SkinTrainingResume
    from DualRep_Dual.v2.training import bind, signed_payload
    from scene.gaussian_model import GaussianModel

    is_skin = record["stage"] == "skins"
    if record["stage"] not in ("skins","joints") or bool(args.joints) != is_skin or bool(args.checkpoint) != is_skin:
        raise ValueError("Skins requires explicit --joints and --checkpoint; omit both for Joints")
    run = args.run.resolve()
    archive = (args.joints if is_skin else run/"stage1/joints").resolve()
    traj = load_joint_trajectory(archive)
    traj.verify_integrity()
    idx = traj.index
    if (idx["metadata"].get("input") != digest(m) or traj.frames != m["spec"]["frames"] or traj.fps != 30
            or not set(frames) <= set(traj.frames)):
        raise ValueError("Archive does not belong to this Actor4 input")
    hashes = {"archive":traj.index_hash}
    if is_skin:
        # Locate the parent via its actual signed track, never the directory's display name.
        joint_meta = idx["metadata"]["v2"]
        joint_run = Path(joint_meta["args"]["motion_folder"]).resolve(strict=True).parent.parent
        parent, parent_sig = signed_run(SimpleNamespace(run=joint_run,inputs=args.inputs),m)
        if (parent["stage"] != "joints" or sha(joint_run/"stage1/joints/index.json") != traj.index_hash
                or load(joint_run/"stage1/manifest.json") != joint_meta
                or joint_meta["graph"] != parent["mode"] or joint_meta.get("experiment") != parent.get("experiment")):
            raise ValueError("Cannot authenticate Skins' exact signed parent Joints recipe")
        ckpt = args.checkpoint.resolve(strict=True)
        if (ckpt.parent != (run/"stage2/checkpoints").resolve() or record["archive"] != traj.index_hash):
            raise ValueError("Skins checkpoint or parent archive not bound to this run")
        hashes["checkpoint"] = sha(ckpt)
        payload = torch.load(ckpt, map_location="cpu", weights_only=True)
        if Path(payload["v2_run_root"]).resolve() != run:
            raise ValueError("Copied checkpoint from another run")
        # Use the real signed header and V1 model reconstruction (no optimizer/RNG restoration).
        class Reader(signed_payload(SkinTrainingResume, "skins", sig, run)):
            _load = bind(SkinTrainingResume._load, read_resume=lambda _path:(None, payload))
        model, cfg, state = Reader().load_model(ckpt, traj, device)
        if state["step"] != record["config"]["train"]["iterations"]:
            raise ValueError("Use the terminal Skins checkpoint for this report")
        model.eval()
        at, hashes["sh"] = frozen_skin_view(model,traj,state["step"],cfg.skins.sh_degree)
        return at, hashes, traj, parent, parent_sig
    manifest = load(run/"stage1/manifest.json")
    if (manifest != idx["metadata"]["v2"] or manifest["spec"] != digest(m)
            or manifest.get("experiment") != record.get("experiment") or manifest["graph"] != record["mode"]
            or manifest["seed"] != m["streams"]["joints"]
            or Path(manifest["args"]["motion_folder"]).resolve() != (run/"stage1/track").resolve()):
        raise ValueError("Final Joints archive not bound to this run/track")
    max_sh = manifest["args"]["sh_degree"]
    model = GaussianModel(max_sh)
    plys = {f:child(run,f"stage1/track/ckt/point_cloud_{f}.ply") for f in frames}
    hashes["ply"] = {str(f):traj.records[f]["source_sha256"] for f in frames}
    hashes["sh"] = dict(policy="recorded_frame_complete",stored_max=max_sh,
                        per_frame={str(f):manifest["per_frame_sh"][str(f)] for f in frames})
    def at(f):
        if sha(plys[f]) != hashes["ply"][str(f)]:
            raise ValueError(f"PLY differs from frozen Joints archive at {f}")
        model.load_ply(str(plys[f]),1.0)
        # Never promote an early checkpoint to all SH bands on disk reload.
        degree = manifest["per_frame_sh"][str(f)]["active"]
        if type(degree) is not int or not 0 <= degree <= max_sh:
            raise ValueError("Invalid observed SH degree")
        model.active_sh_degree = degree
        return model
    return at, hashes, traj, record, sig


def optional_lpips(device):
    import lpips
    import torch

    # Offline only: torchvision would otherwise download the missing backbone.
    backbone = Path(torch.hub.get_dir())/"checkpoints/alexnet-owt-7be5be79.pth"
    linear = Path(lpips.__file__).parent/"weights/v0.1/alex.pth"
    if not backbone.is_file() or not linear.is_file():
        raise FileNotFoundError("LPIPS requires locally provisioned AlexNet backbone + v0.1/alex.pth")
    backbone_hash = sha(backbone)
    linear_hash=sha(linear)
    if (backbone_hash!="7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"
            or linear_hash!="df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"):
        raise ValueError("LPIPS AlexNet backbone / linear weights differ from the frozen local v0.1 protocol")
    return (lpips.LPIPS(net="alex", version="0.1").to(device).eval().requires_grad_(False),
            {"backbone":backbone_hash,"linear":linear_hash})


def loaded_cuda_backends(lib):
    """Hash mapped Windows code, not an assumed conda/torch installation path."""
    if sys.platform!="win32":
        return {},None
    import ctypes
    from ctypes import wintypes
    k=ctypes.WinDLL("kernel32",use_last_error=True)
    get=k.GetModuleHandleW
    get.argtypes=[wintypes.LPCWSTR]
    get.restype=wintypes.HMODULE
    name=k.GetModuleFileNameW
    name.argtypes=[wintypes.HMODULE,wintypes.LPWSTR,wintypes.DWORD]
    name.restype=wintypes.DWORD
    candidates=sorted({p.name for pattern in ("cudart*.dll","cublas*.dll","cudnn*.dll")
                      for p in lib.glob(pattern)}|{"nvcuda.dll"})
    mapped={}
    for n in candidates:
        h=get(n)
        if not h:
            continue
        buf=ctypes.create_unicode_buffer(32768)
        size=name(h,buf,len(buf))
        if 0<size<len(buf):
            mapped[n]=sha(Path(buf.value))
    driver=None
    h=get("nvcuda.dll")
    if h:
        fn=ctypes.WinDLL("nvcuda.dll",handle=h).cuDriverGetVersion
        fn.argtypes=[ctypes.POINTER(ctypes.c_int)]
        fn.restype=ctypes.c_int
        version=ctypes.c_int()
        if fn(ctypes.byref(version))==0:
            driver=version.value
    return mapped,driver


def score_environment(lpips_active):
    import torch
    import os
    import importlib
    import importlib.metadata
    from DualRep_Dual.v2.training import environment
    from utils.loss_utils import USE_FUSED_SSIM
    env=environment()
    env.update(cudnn=torch.backends.cudnn.version(), cudnn_enabled=torch.backends.cudnn.enabled,
        cudnn_tf32=torch.backends.cudnn.allow_tf32, matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        float32_precision=torch.get_float32_matmul_precision(), deterministic=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,cudnn_benchmark=torch.backends.cudnn.benchmark,
        cublas_workspace=os.getenv("CUBLAS_WORKSPACE_CONFIG"),compute_capability=list(torch.cuda.get_device_capability()),
        ssim_backend="fused" if USE_FUSED_SSIM else "torch",runtime_sha256=sha(torch._C.__file__))
    lib=Path(torch.__file__).parent/"lib"
    binaries=[lib/n for n in ("torch_cpu.dll","torch_cuda.dll","c10.dll","c10_cuda.dll")] if sys.platform=="win32" else []
    env["runtime_binaries"]={p.name:sha(p) for p in binaries}
    env["runtime_platform"]=sys.platform
    env["mapped_cuda_binaries"],env["cuda_driver_api"]=loaded_cuda_backends(lib)
    names=["PIL.Image","PIL._imaging"]
    distributions=["Pillow"]
    if lpips_active:
        names+=["lpips","lpips.lpips","lpips.pretrained_networks","torchvision.models.alexnet","torchvision.models._api"]
        distributions+=["lpips","torchvision"]
    env["scoring_code"]={n:sha(importlib.import_module(n).__file__) for n in names}
    env["scoring_packages"]={n:importlib.metadata.version(n) for n in distributions}
    if USE_FUSED_SSIM:
        import fused_ssim_cuda
        env["extensions"]["fused_ssim_cuda"]=sha(fused_ssim_cuda.__file__)
    return env


def score_output(args):
    from DualRep_Dual.v2.actor4_contract import protected_paths

    out = output_path(args.out,args.inputs,args.run,args.source,args.joints,args.checkpoint,args.field,args.warmup)
    return output_path(out,*protected_paths(args.inputs))


def score(args):
    out = score_output(args)
    m = open_inputs(args.inputs)
    record,sig = signed_run(args,m)

    import torch
    from PIL import Image
    from gaussian_renderer import render
    from utils.loss_utils import fast_ssim, USE_FUSED_SSIM
    from DualRep_Dual.v2.training import environment
    from actor4_eval_report import capture_telemetry, write_csv

    frames = args.frames if args.frames is not None else m["spec"]["frames"]
    frames_ok(frames)
    if not set(frames) <= set(m["spec"]["frames"]):
        raise ValueError("Requested frames not present in training run")
    raw = Path(m["source"]).resolve(strict=True)
    # Guard the V1 source and its surrounding experiment tree, including sibling historical outputs.
    original_v1 = next((p for p in raw.parents if p.name=="actor4_bass_v1_074_115"), raw)
    out = output_path(out,original_v1,args.source.resolve().parent)
    ds, sources = source_contract(args.inputs,args.source,m,frames)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    metric,weights = optional_lpips(device) if args.lpips else (None,None)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    start = time.monotonic()
    frame_model, model_hashes, trajectory, parent, parent_sig = checked_model(args,m,record,sig,frames,device)
    pipe = SimpleNamespace(compute_cov3D_python=False,convert_SHs_python=False,separate_sh=True,debug=False)
    white = torch.ones(3,device=device)
    rows = []
    with torch.no_grad():
        for f in frames:
            gs = frame_model(f)
            for name in DEV:
                p = child(args.source,f"{f}/{name}")
                with Image.open(p) as im:
                    c = ds.by_name[name]
                    if im.mode != "RGB" or im.size != (c.width,c.height):
                        raise ValueError(f"Unexpected dev RGB format/dimensions: {p}")
                camera, target = ds.camera(f,name,device)
                raw = render(camera,gs,pipe,white)["render"]
                rows.append(dict(frame=f,camera=name,**image_metrics(raw,target,fast_ssim,metric)))
                del camera, target, raw
            print(f"Scored frame {f}, {len(DEV)} internal cameras",flush=True)
    torch.cuda.synchronize()
    resources = dict(score_seconds=time.monotonic()-start,score_peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
    trajectory.verify_integrity()
    for rel,h in sources["gt"].items():
        if sha(child(args.source,rel)) != h:
            raise ValueError(f"Development GT changed during scoring: {rel}")
    scorer = {p.relative_to(REPO).as_posix():sha(p) for p in (Path(__file__).resolve(),
        Path(__file__).resolve().with_name("actor4_eval_report.py"),
        REPO/"scene/gaussian_model.py",REPO/"DualRep_Dual/training_resume/skin_resume.py",
        REPO/"DualRep_Dual/skins/temporal.py",REPO/"DualRep_Dual/skins/render_adapter.py",REPO/"DualRep_Dual/skins/trainer.py",
        REPO/"gaussian_renderer/__init__.py",REPO/"utils/loss_utils.py",REPO/"DualRep_Dual/utils/data.py",
        REPO/"plans/DualRep_Dual/experiments_v1/scripts/actor4_bass_v1.py")}
    scorer_env=score_environment(weights is not None)
    telem = capture_telemetry(args.run)
    joint_meta=trajectory.index["metadata"]["v2"]
    if record["stage"]=="skins" and joint_meta.get("motion_controls") is not None:
        joint_run=Path(joint_meta["args"]["motion_folder"]).resolve().parent.parent
        telem["parent_motion_triggers"]=capture_telemetry(joint_run)["motion_triggers"]
    exp = record.get("experiment") or {}
    if args.field:
        index = child(args.field,"index.json")
        if exp.get("field_index") != sha(index):
            raise ValueError("Mismatched field parent for complementary/zero-support statistics")
        evidence = load(index)
        telem["paired_layer_support"] = [dict(path="field/index.json",sha256=sha(index),
            data=[dict(frame=r["frame"],stats=r["stats"],seconds=r["seconds"]) for r in evidence["records"]])]
    if args.warmup:
        from DualRep_Dual.v2.intervention import warm_record
        _,warm_sig,_,warm_seal = warm_record(args.warmup)
        if exp.get("warm_signature") != warm_sig or exp.get("warm_sha") != warm_seal["sha256"]:
            raise ValueError("Warmup provenance mismatch for common-cost accounting")
        for k,v in capture_telemetry(args.warmup).items():
            if v is not None:
                telem["shared_warmup_"+k] = v
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/"scores.csv", COLUMNS,rows)
    dump(out/"telemetry.json",telem)
    manifest = dict(schema=PROTOCOL,run_signature=sig,group=record.get("experiment") or {"kind":record["stage"],"group":record["mode"]},
                    train=list(TRAIN),development=list(DEV),heldout=list(HELD),frames=frames,inputs=record["inputs"],
                    sources=sources,model=model_hashes,scorer=scorer,lpips=weights,ssim_fused=USE_FUSED_SSIM,
                    run_dir=str(args.run.resolve()),artifacts={n:sha(out/n) for n in ("scores.csv","telemetry.json")},
                    motion_controls=joint_meta.get("motion_controls"),environment=scorer_env,training_environment=record["env"],score_resources=resources,
                    arm=arm_id(record,parent),lineage=dict(joints_run=parent_sig,joints_archive=model_hashes["archive"],
                        warm_sha=exp.get("warm_sha"),field_index=exp.get("field_index")),
                    comparison_controls=dict(stage_recipe=training_controls(record),joints_recipe=training_controls(parent),
                        joints_route=(parent.get("experiment") or {}).get("route"),
                        skins_route=exp.get("route") if record["stage"]=="skins" else None,
                        gate=exp.get("gate"),conservative=exp.get("conservative")))
    dump(out/"score_manifest.json",dict(signature=digest(manifest),**manifest))


def main(argv=None):
    from actor4_eval_report import report
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("score",help="Render frozen V2 archive/checkpoint; ring4 internal GT only")
    for k in ("inputs","source","run","out"):
        s.add_argument("--"+k,type=Path,required=True)
    for k in ("joints","checkpoint","field","warmup"):
        s.add_argument("--"+k,type=Path)
    s.add_argument("--frames",type=lambda s:[int(x) for x in s.split(",")],help="Comma-separated subset; defaults to signed frame window")
    s.add_argument("--lpips",action="store_true",help="Compute LPIPS AlexNet using entirely local weights")
    r = sub.add_parser("report",help="Recalculate a report from previously scored artifacts (no GPU)")
    r.add_argument("--scores",type=Path,action="append",default=[])
    r.add_argument("--not-run",action="append",default=[],metavar="GROUP=REASON")
    r.add_argument("--out",type=Path,required=True)
    a = p.parse_args(argv)
    if a.cmd == "score":
        score(a)
    elif a.cmd == "report":
        return report(a)
    else:
        p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

