"""Dev-only common-renderer evaluator; one row per frozen camera/frame/readout."""
import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from DualRep_Dual.utils.io import PROJECT_ROOT, atomic_json, file_hash, object_hash
from DualRep_Dual.v3.dataset import ACTOR_DEV,N3_NAMES,frames,verify_seal,match_splits
from DualRep_Dual.v3.identity import read_receipt,procedure_identity,code_identity


def baseline_module(version,name):
    directory=PROJECT_ROOT/f"plans/DualRep_Dual/experiments_v{version}/scripts"
    sys.path.insert(0,str(directory))
    spec=importlib.util.spec_from_file_location("v3_import_"+name,directory/(name+".py"))
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def bands(mask,radius=5):
    inside=distance_transform_edt(mask)>radius if mask.any() and not mask.all() else mask
    far=distance_transform_edt(~mask)>radius if mask.any() and not mask.all() else ~mask
    return inside,mask&~inside,(~mask)&~far,far


def roi(frames_gray,threshold):
    return np.quantile(frames_gray,.95,axis=0)-np.quantile(frames_gray,.05,axis=0)>threshold/255


def gray(rgb):
    return np.einsum("c,chw->hw",np.array([.299,.587,.114],np.float32),rgb)


def db(m):
    return -10*math.log10(max(float(m),1e-12))


def pair_depth(candidate,base,refs,geo):
    depth,domain,_=geo.consensus_reference(*refs)
    common=domain&candidate.foreground&base.foreground
    if not common.any() or not domain.any():raise ValueError("Empty fixed common depth domain")
    out={}
    for prefix,view in (("",candidate),("baseline_",base)):
        d=100*(view.depth[common]-depth[common])
        out.update({prefix+"depth_p90":float(torch.quantile(d.abs(),.9)),prefix+"depth_med":float(d.abs().median()),
            prefix+"depth_signed_med":float(d.median()),prefix+"depth_front_fraction":float((d<0).float().mean()),
            prefix+"coverage_pct":100*float((view.foreground&domain).sum()/domain.sum())})
    return out


def subject(ckpt,joints,readout):
    from DualRep_Dual.training_resume.skin_resume import SkinTrainingResume
    from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
    seq=load_joint_trajectory(joints,2);seq.verify_integrity()
    endpoint=read_receipt(ckpt)
    model,c,p=SkinTrainingResume().load_model(ckpt,seq,'cuda')
    independent = bool(c.skins.position.get("background_slots"))
    if independent and (endpoint["identity"]["arm"] != "C" or c.train.warmup_steps or
                        "split" not in seq.index["metadata"]["joint_training"]):
        raise ValueError("Invalid independent C checkpoint")
    if p["step"] not in (15000,30000) or not c.train.v3_protocol or independent == bool(p.get("v3_warmup_sha256")):
        raise ValueError("Only frozen 15k or 30k V3 branch checkpoints are scoreable")
    active=model.appearance.active_sh_cap
    degree=active if readout is None else readout
    if degree not in (0,1,3) or degree>active:raise ValueError("Invalid SH readout")
    meta=json.loads((ckpt.parents[2]/"run_manifest.json").read_text())
    if (endpoint["step"]!=p["step"] or endpoint["cap"]!=active or endpoint["identity"]["recipe_sha"]!=procedure_identity(c)
            or any(meta.get(k)!=v for k,v in endpoint["identity"].items())):
        raise ValueError("Incorrect step/arm or incompatible immutable endpoint")
    if (meta["parent_joints"]!=seq.index_hash or meta.get("warmup_sha256")!=p["v3_warmup_sha256"]
            or (p["step"]==30000 and meta.get("checkpoint_sha256")!=file_hash(ckpt))):
        raise ValueError("Checkpoint not matched to parent/run")
    return model,seq,c,p["step"],degree,meta


def reference_identity(paths,fs):
    paths=[p.resolve() for p in paths]
    if paths[0]==paths[1]:raise ValueError("Need two distinct reference archives")
    hashes=[{str(f):file_hash(p/f"point_cloud_{f}.ply") for f in fs} for p in paths]
    if any(hashes[0][str(f)]==hashes[1][str(f)] for f in fs):
        raise ValueError("Dense reference pair is not independently distinct")
    return hashes


def write_rows(file,rows):
    if not rows: raise ValueError("No evidence rows")
    with file.open("x",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader();writer.writerows(rows)


@torch.no_grad()
def score(a):
    from DualRep_Dual.utils.config import DataConfig
    from DualRep_Dual.utils.data import StreamingDataset
    from gaussian_renderer import render
    from scene.gaussian_model import GaussianModel
    from utils import loss_utils
    if loss_utils.USE_FUSED_SSIM:raise ValueError("Protocol requires nonfused fast_ssim")
    seal=verify_seal(a.prepare,"dev");scene=seal["scene"];actor=scene=="Bass42";fs=frames(scene)
    ds=StreamingDataset(DataConfig(source_path=str(a.prepare/"dev"),frame_st=fs.start,frame_ed=fs.stop,
            resolution=2 if actor else 1,white_background=actor))
    expected=set(ACTOR_DEV) if actor else {f'cam{i:02d}' for i in range(21)}-set(N3_NAMES)
    train_seal=verify_seal(a.prepare,'train');match_splits(train_seal,seal)
    if set(ds.train_names)!={n+".png" for n in expected}:raise ValueError("Wrong evaluation camera inventory")
    if not a.external:
        model,seq,c,step,degree,meta=subject(a.checkpoint,a.joints,a.degree)
        if meta['scene']!=scene or meta['placement_fingerprint']!=train_seal['placement_fingerprint']:
            raise ValueError('Scene/training byte identity does not match local scoring placement')
        def at(f):return model.at(f,seq,degree)[0]
    else:
        if actor:raise ValueError("FTGS anchor only for N3DV")
        external=json.loads((a.external/"external_manifest.json").read_text())
        if external['scene']!=scene or external['step']!=30000 or external['placement_fingerprint']!=train_seal['placement_fingerprint']:raise ValueError("Invalid external schema")
        step,degree,meta=30000,3,external
        def at(f):
            path=a.external/"ply"/f"point_cloud_{f}.ply"
            if file_hash(path)!=external["files"][str(f)]:raise ValueError("External PLY hash")
            g=GaussianModel(3);g.load_ply(str(path),1.);return g
    references=None;reference_manifest_sha=None
    if actor:
        if not all([a.baseline,a.duogs_ref,a.ftgs_ref]): raise ValueError("Actor requires same-parent baseline and both dense references")
        from DualRep_Dual.v3.frozen_actor import canonical_references
        reference_manifest_sha,refs=canonical_references((a.duogs_ref,a.ftgs_ref),fs)
        references=[refs['duogs'],refs['ftgspp_dense']]
        b,bseq,_,bs,bd,bmeta=subject(a.baseline,a.joints,a.baseline_degree)
        if step!=bs or any(meta[k]!=bmeta[k] for k in ('parent_joints','warmup_sha256','host','scene','seed','placement_fingerprint','revision','code_sha')):
            raise ValueError("Unmatched geometry/common-state controls")
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    ev=baseline_module(2,"actor4_eval")
    perceptual,lp_hash=ev.optional_lpips(torch.device("cuda")); geo=baseline_module(1,"eval_v1_geometry") if actor else None
    pipe=SimpleNamespace(compute_cov3D_python=False,convert_SHs_python=False,separate_sh=True,debug=False)
    dp=SimpleNamespace(**{**vars(pipe),"separate_sh":False});zero=torch.zeros(3,device="cuda")
    bg=torch.full((3,),float(actor),device="cuda")
    rois={}
    if not actor:
        for name in ds.train_names:
            grays=np.stack([gray(ds.image(f,name).numpy()) for f in fs])
            rois[name]={t:roi(grays,t) for t in (5,10)}
    rows=[];previous={}
    for f in fs:
        current=at(f);cameras={};depths={};bdp={};refs={}
        for n in ds.train_names: cameras[n]=ds.camera(f,n,"cuda")[0]
        if actor:
            order,_=geo.angular_neighbors(cameras)
            base=b.at(f,bseq,bd)[0]
            objects=[]
            for i,path in enumerate((a.duogs_ref,a.ftgs_ref)):
                if file_hash(path/f'point_cloud_{f}.ply')!=references[i][str(f)]:raise ValueError('Reference changed')
                g=GaussianModel(3);g.load_ply(str(path/f"point_cloud_{f}.ply"),1.);objects.append(g)
            for n,cam in cameras.items():
                depths[n],bdp[n],*refs[n]=[geo.render_depth(cam,v,render,dp,zero) for v in (current,base,*objects)]
        for n,cam in cameras.items():
            target=ds.image(f,n).cuda()
            raw=render(cam,current,pipe,bg)["render"]
            if not torch.isfinite(raw).all():raise ValueError("Nonfinite RGB")
            pred=raw.clamp(0,1);diff=pred-target;err=diff.square().mean(0)
            row=dict(frame=f,camera=n,stage="early" if f<82 else "middle" if f<=102 else "late",psnr=db(err.mean()),
                ssim=float(loss_utils.fast_ssim(pred,target)),lpips=float(perceptual(pred[None]*2-1,target[None]*2-1).mean()))
            if n in previous:row["flicker_mae"]=float((diff.cpu()-previous[n]).abs().mean())
            previous[n]=diff.cpu()
            if actor:
                mask=(target.amin(0)<245/255);row["fg_psnr"]=db(err[mask].mean())
                for key,m in zip(("interior","inner","outer","far"),bands(mask.cpu().numpy())):
                    row[key+"_mse"]=float(err[torch.from_numpy(m).to(err.device)].sum()/err.numel())
                row.update(pair_depth(depths[n],bdp[n],refs[n],geo))
                geometry,_=geo.reprojection_metrics(depths[n],cam,[(cameras[k],depths[k]) for k in order[n]])
                row.update({k:geometry[k] for k in ("best2_med_cm","front_viol_2cm_pct","bg_ghost_pct")})
            else:
                row.pop("stage")
                for t,m in rois[n].items():
                    mask=torch.from_numpy(m).to(err.device)
                    if not mask.any() or mask.all():raise ValueError("Empty moving/static ROI")
                    row.update({f"motion{t}_psnr":db(err[mask].mean()),f"static{t}_psnr":db(err[~mask].mean())})
            if any(v is None or isinstance(v,float) and not math.isfinite(v) for v in row.values()):raise ValueError("Missing or nonfinite score")
            rows.append(row)
    if len({(r["frame"],r["camera"]) for r in rows})!=len(fs)*len(expected):raise ValueError("Incomplete score keys")
    path=a.output/"scores.csv";write_rows(path,rows)
    if a.external:
        endpoint_receipt=dict(step=30000,cap=3,identity=external,checkpoint_sha256=external['checkpoint_sha'],manifest_sha256=file_hash(a.external/'external_manifest.json'))
    else:endpoint_receipt=read_receipt(a.checkpoint)
    score_manifest=dict(subject=meta,endpoint_receipt=endpoint_receipt,step=step,degree=degree,dev_seal=seal["sha256"],
        file_sha=file_hash(path),lpips=lp_hash,torch=str(torch.__version__),ssim='nonfused',device=torch.cuda.get_device_name(),
        backend=ev.score_environment(True),score_code_sha=code_identity(),metric_protocol='V3-D001-R3-full-key/1',reference_hashes=references,reference_manifest_sha=reference_manifest_sha,dev_content=seal['placement_fingerprint'],train_content=train_seal['placement_fingerprint'],
        baseline_degree=bd if actor else None,decoder='Pillow RGBA resize Lanczos, full float32 RGB',roi_policy='gray .299/.587/.114 P95-P05 > 10/255 with 5/255 sensitivity',
        reference_status="two dense development-trained proxies, not ground truth" if actor else None,
        baseline_sha=file_hash(a.baseline) if actor else None,checkpoint_sha=file_hash(a.checkpoint) if not a.external else external['checkpoint_sha'])
    atomic_json(a.output/'score_manifest.json',dict(**score_manifest,sha256=object_hash(score_manifest)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("prepare",type=Path);p.add_argument("output",type=Path)
    subjects=p.add_mutually_exclusive_group(required=True);subjects.add_argument("--checkpoint",type=Path);subjects.add_argument("--external",type=Path)
    p.add_argument("--joints",type=Path);p.add_argument("--degree",type=int)
    p.add_argument("--baseline",type=Path);p.add_argument("--baseline-degree",type=int)
    p.add_argument("--duogs-ref",type=Path);p.add_argument("--ftgs-ref",type=Path)
    score(p.parse_args())


if __name__=="__main__":main()
