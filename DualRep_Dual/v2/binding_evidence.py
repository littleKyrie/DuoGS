"""No-grad snapshot collector. Both render passes use the SAME train camera instance."""
import hashlib
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .binding import EYE, ROUTES
from .field import FieldSpec, field, unpacked
from .inputs import digest, dump, load, output_path, sha, verify

FORMAT = "dualrep-m3-frozen-owner/1"
# These thresholds are fixed before any held-out observation or group score.
SUPPORT_THRESHOLD = .5
LOW_SUPPORT_Q = .25


def array_hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        if isinstance(a, torch.Tensor):
            a = a.detach().cpu().numpy()
        a = np.ascontiguousarray(a)
        h.update(repr((a.shape, a.dtype.str)).encode()+b"\0")
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def validate_ownership(owners, refs, joint_count, frames):
    """Owners are Joint row indices, never NumPy negative indices; refs are frame IDs."""
    if (owners.ndim!=1 or not owners.size or owners.dtype.kind not in "iu" or
            refs.shape!=owners.shape or refs.dtype.kind not in "iu" or
            np.any(owners<0) or np.any(owners>=joint_count) or not np.isin(refs,frames).all()):
        raise ValueError("Invalid owner/reference indices or layout")


def mapping_hash(mapping):
    return array_hash(mapping.indices, mapping.weights, mapping.baseline, mapping.offset_transform,
                      mapping.owner_rotations, mapping.fallback)


def seeds_hash(position):
    s = position.seeds
    return array_hash(s.context["owners"], s.context["ref_frames"], s.xyz, s.rotations,
                      s.spacing, s.times, s.log_scales, s.features, s.opacity_logits)


def _same_tree(a,b):
    if isinstance(a,torch.Tensor) and isinstance(b,torch.Tensor):
        return a.dtype==b.dtype and torch.equal(a.detach().cpu(), b.detach().cpu())
    if isinstance(a,dict) and isinstance(b,dict):
        return set(a)==set(b) and all(_same_tree(a[k],b[k]) for k in a)
    return False


def _verify_warm(model, config, traj, warm):
    from DualRep_Dual.training_resume.skin_resume import training_signature
    if (warm["format"]!="DualRep_Dual-v2-skins" or warm["version"]!=2 or
            warm["source_index_hash"]!=traj.index_hash or
            not 0 < warm["step"] == config.train.warmup_steps < config.train.iterations or
            warm["training_signature"]!=training_signature(config) or
            any(warm.get(k) is None for k in ("optimizer","scheduler","rng"))):
        raise ValueError("Expected verified common A warm boundary; not a compatible checkpoint")
    if (model.position.strategy_id!="local_anchor" or config.train.relocation or
            not _same_tree(model.position.construction_state(), warm["position"]["construction"]) or
            not _same_tree(model.position.state_dict(), warm["position"]["state"]) or
            not _same_tree(model.appearance.state_dict(), warm["appearance"])):
        raise ValueError("Live model does not match the frozen A checkpoint")


def _render_field(view, cameras, dataset, frame, device, background, ref, spec, route):
    from gaussian_renderer import render
    from .observe import local_errors, pipe
    x = view.get_xyz.detach().cpu().numpy()
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite frozen XYZ")
    contribution, radius, errors, valid, centers, areas, texture = [], [], [], [], [], [], []
    for name in cameras:
        camera, target = dataset.camera(frame, name, device)
        h,w = target.shape[1:]
        if h<2:
            raise ValueError("Cannot obtain accum_blend for H<2")
        buf = render(camera,view,pipe(True),background,pixel_weights=torch.ones((h,w),device=device))
        c = buf["accum_blend"].reshape(-1).cpu().numpy()
        if c.shape!=(len(x),) or not np.isfinite(c).all() or (c<0).any():
            raise ValueError("Invalid rendered contribution")
        err,ok,_,z,_,tex,_ = local_errors(buf["render"],target,x,camera,dataset.by_name[name],w,h,ref)
        if np.any((z<=0)&(c>0)):
            raise ValueError("Nonpositive camera depth contributes")
        contribution.append(c); radius.append(buf["radii"].reshape(-1).cpu().numpy())
        errors.append(err); valid.append(ok); texture.append(tex)
        centers.append(camera.camera_center.detach().cpu().numpy()); areas.append(w*h/(ref[0]*ref[1]))
        del buf,camera,target
    observed = field(x,centers,contribution,errors,valid,cameras,area_ratio=areas,spec=spec)
    c = np.asarray(contribution)
    weights = c/(c+spec.c0*np.asarray(areas)[:,None])
    result = {k:observed[k] for k in (route,"M","valid","n","S","q","r","weak_dimension",
                                        "weak_projector","n_eff","e")}
    result.update(xyz=x, contribution=c.T.copy(), camera_support=(weights>spec.w_min).T.copy(),
                  opacity=view.get_opacity.detach().reshape(-1).cpu().numpy(),
                  footprint_px=np.asarray(radius).T.copy(), texture=np.asarray(texture).T.copy(),
                  scale=view.get_scaling.detach().cpu().numpy())
    return result


def strata(j,s,owners,mapping_valid,route,threshold=SUPPORT_THRESHOLD):
    # Project F responses onto EACH identifiable Joint weak subspace (mean per dimension).
    f1, f2 = unpacked(j[route][owners]), unpacked(s[route])
    dim = j["weak_dimension"][owners]
    proj = unpacked(j["weak_projector"][owners])
    good = mapping_valid & j["valid"][owners] & s["valid"] & (dim>0)
    def projected(f):
        return np.divide(np.einsum("nij,nji->n",proj,f),dim,
                         where=good,out=np.full(len(dim), np.nan))
    a,b = projected(f1),projected(f2)
    jv,sv = j["camera_support"][owners],s["camera_support"]
    union = (jv|sv).sum(1)
    iou = np.divide((jv&sv).sum(1),union,out=np.full(len(dim),np.nan),where=union>0)
    w = EYE-f1
    eig = np.linalg.eigvalsh(w @ f2 @ w)
    stats = {"skin_rows":len(dim),"identified":int(good.sum()),"unidentified":int((~good).sum()),
             "zero_joint":int((~j["valid"][owners]).sum()),"zero_skin":int((~s["valid"]).sum()),
             "zero_either":int((~j["valid"][owners] | ~s["valid"]).sum()),
             "mapping_fallback":int((~mapping_valid).sum())}
    for aj,an in ((True,"strong"),(False,"weak")):
        for bs,bn in ((True,"strong"),(False,"weak")):
            stats[an+"_"+bn] = int((good&((a>=threshold)==aj)&((b>=threshold)==bs)).sum())
    stats["same_source_not_independent"] = True
    return dict(proj_joint=a,proj_skin=b,weak_identified=good,view_iou=iou,
                B_eigen=eig,M_difference=np.linalg.norm(unpacked(j["M"][owners])-unpacked(s["M"]),axis=(1,2))), stats


@torch.no_grad()
def collect(inputs, archive, warmup_checkpoint, model, config, traj, out, manifest, route="F_M", *, expected_warm_sha):
    from DualRep_Dual.utils.data import StreamingDataset
    from .observe import view, kernel_check, active_degree
    if route not in ROUTES:
        raise ValueError("Use F_M or F_H")
    inputs, archive, warmup_checkpoint = [Path(x).resolve(strict=True) for x in (inputs,archive,warmup_checkpoint)]
    out = output_path(out, inputs, archive, warmup_checkpoint, Path(warmup_checkpoint).parent)
    spec = FieldSpec()
    if (verify(inputs)!=manifest or archive!=traj.directory or Path(config.data.source_path).resolve()!=inputs or
            list(config.data.frames)!=traj.frames or manifest["spec"]["frames"]!=traj.frames or
            traj.index.get("metadata",{}).get("input")!=digest(manifest)):
        raise ValueError("M3 requires original matched train-only inputs and signed Joints")
    from .intervention import load_warm_bytes
    warm_sha = expected_warm_sha
    warm = load_warm_bytes(warmup_checkpoint,warm_sha)
    _verify_warm(model,config,traj,warm)
    step = warm["step"]
    del warm
    data = StreamingDataset(config.data,0)
    names = manifest["train_files"]
    if data.train_names!=names or data.eval_names or not names:
        raise ValueError("M3 observation must use exactly the train cameras")
    traj.verify_integrity()
    gate = kernel_check()
    device = model.position.offset.device
    if device.type!="cuda":
        raise ValueError("Cannot collect rendered field on CPU")
    bg = torch.full((3,),float(config.data.white_background),device=device)
    out.mkdir(parents=True,exist_ok=False)
    pos = model.position
    seeds = seeds_hash(pos)
    owners = pos.seeds.context["owners"].numpy()
    refs = pos.seeds.context["ref_frames"].numpy()
    validate_ownership(owners,refs,traj.count,traj.frames)
    records = []
    for f in traj.frames:
        started = time.perf_counter()
        a = traj.frame(f)
        joint_view = view(a,active_degree(traj.index,f)[0])
        skin_view,_ = model.at(f,traj,sh_degree=min((step-1)//1000,config.skins.sh_degree))
        def measure(v):
            return _render_field(v,names,data,f,device,bg,manifest["spec"]["reference_size"],spec,route)
        j,s = measure(joint_view),measure(skin_view)
        mapping = pos.mapping.get(f)
        map_ok = ~mapping.fallback.numpy()
        projections,stats = strata(j,s,owners,map_ok,route)
        arrays = {**{"joint_"+k:v for k,v in j.items()}, **{"skin_"+k:v for k,v in s.items()}, **projections}
        # No relocation in this schema. Identity consists of slot, generation and fixed owner/ref.
        arrays.update(frame_id=f,owner=owners,reference=refs,skin_id=np.arange(len(owners)),
                      generation=np.zeros(len(owners),np.int32),joint_id=a.ids.numpy(),mapping_valid=map_ok)
        file = f"frame_{f}.npz"
        with (out/file).open("xb") as stream:
            np.savez_compressed(stream,**arrays)
        records.append(dict(frame=f,file=file,sha256=sha(out/file),map_hash=mapping_hash(mapping),
                            stats=stats,seconds=time.perf_counter()-started))
    traj.verify_integrity()
    if sha(warmup_checkpoint)!=warm_sha or seeds_hash(pos)!=seeds or verify(inputs)!=manifest:
        raise ValueError("Source changed during observation; no index published")
    index = dict(format=FORMAT,inputs_hash=digest(manifest),archive_hash=traj.index_hash,
                 warm_sha=warm_sha,warm_step=step,seeds_hash=seeds,route=route,world="archive world",
                 cameras=names,kernel_gate=gate,field_spec=asdict(spec),support_threshold=SUPPORT_THRESHOLD,
                 low_support_q=LOW_SUPPORT_Q,generation=0,records=records,
                 sampling="Same train cameras, centered perspective, Skins floor/LANCZOS for BOTH raster passes",
                 gate_policy="fallback disables relaxation; low_support option disables rows where q_J and q_S < 0.25",
                 statement="Same camera sources are not independent geometric evidence.")
    dump(out/"index.json",index)
    return index

