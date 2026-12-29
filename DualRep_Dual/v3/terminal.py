"""Read-only terminal capacity and cross-camera gradient diagnostics; no optimizer."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import math

import torch

from DualRep_Dual.v3.scoring import subject
from DualRep_Dual.v3.dataset import verify_train
from DualRep_Dual.v3.basis import upper_bounded
from DualRep_Dual.utils.io import atomic_json
from DualRep_Dual.utils.data import StreamingDataset
from DualRep_Dual.skins.trainer import reconstruction_losses


def camera_conflict(grad):
    # Calculate mutually consistent camera pair vectors, not agreement with a common mean.
    combos=[]
    for i in range(4):
        for j in range(i+1,4):
            first,second=grad[:,i],grad[:,j]
            positive=(first*second).sum(-1)>0
            combos.append((positive,(first+second)/2))
    out=torch.zeros(grad.shape[2],device=grad.device,dtype=torch.bool)
    for p,v in combos:
        out|=p[0]&p[1]&((v[0]*v[1]).sum(-1)<0)
    return out


def saturation(scale,live):
    if scale.ndim!=2 or scale.shape[0]!=len(live) or live.dtype!=torch.bool or not torch.isfinite(scale).all():
        raise ValueError("Invalid per-slot normalized scales or visibility mask")
    count=int(live.sum())
    axis=scale[live]>=.95
    hits=int(axis.any(-1).sum())
    return dict(live_scale_saturation_threshold=.95,live_scale_saturation_denominator=count,
                live_scale_saturation_count=hits,live_scale_saturation_rate=hits/count if count else None,
                live_scale_saturation_axis_fraction=float(axis.double().mean()) if count else None)


def main():
    p=argparse.ArgumentParser();p.add_argument("checkpoint",type=Path);p.add_argument("joints",type=Path);p.add_argument("prepare",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    seal=verify_train(a.prepare)
    model,sequence,cfg,step,degree,meta=subject(a.checkpoint,a.joints,None)
    if seal['placement_fingerprint']!=meta['placement_fingerprint']:raise ValueError("Mismatched training input")
    cfg.data.source_path=str(a.prepare/"train")
    ds=StreamingDataset(cfg.data,0);n=model.position.offset.shape[0]
    blend=torch.zeros(n,device="cuda",dtype=torch.float64)
    win=torch.zeros(n,dtype=torch.int32,device="cuda");longest=win.clone()
    area=torch.zeros_like(blend);grad=torch.zeros(2,4,n,3,device="cuda",dtype=torch.float64)
    from gaussian_renderer import render
    bg=torch.full((3,),float(cfg.data.white_background),device="cuda")
    pipe=SimpleNamespace(compute_cov3D_python=False,convert_SHs_python=False,separate_sh=True,debug=False)
    fs=sequence.frames
    active_count=torch.zeros(2,n,device='cuda',dtype=torch.int32)
    for i,f in enumerate(fs):
        frame_total=torch.zeros_like(blend)
        phase=0 if i<len(fs)//2 else 1
        for v,name in enumerate(ds.train_names):
            cam,target=ds.camera(f,name,'cuda');view,state=model.at(f,sequence,degree)
            weights=torch.ones_like(target[0]).contiguous()
            out=render(cam,view,pipe,bg,pixel_weights=weights)
            contrib=out["accum_blend"].detach().flatten()
            if contrib.numel()!=n or not torch.isfinite(contrib).all() or (contrib<0).any():raise ValueError("Invalid per-slot contribution")
            frame_total+=contrib
            area+=math.pi*out["radii"].detach().double().square()/weights.numel()
            if phase is not None:
                terms=reconstruction_losses(out["render"],target,cfg)
                loss=sum(cfg.train.losses[name]*value for name,value in terms.items())
                world_grad=torch.autograd.grad(loss,state.xyz)[0].detach()
                rotations=model.position.mapping.get(f).owner_rotations.to(world_grad.device)
                local_grad = torch.einsum('nji,nj->ni',rotations,world_grad)
                if hasattr(model.position, "background_mask"):
                    local_grad = torch.where(model.position.background_mask, world_grad, local_grad)
                grad[phase,v] += local_grad
        blend+=frame_total
        active_count[phase]+=(frame_total>0).int()
        win=torch.where(frame_total==0,win+1,0);longest=torch.maximum(longest,win)
    # The SAME mutually agreeing camera pair must reverse across temporal halves.
    # Comparing means of different camera pairs could mistake static parallax for temporal conflict.
    conflicts=camera_conflict(grad)
    both=(active_count>0).all(0)
    conflicts &= both
    long=(active_count[0]>=math.ceil(len(fs)//2*.5))&(active_count[1]>=math.ceil((len(fs)-len(fs)//2)*.5))
    # Exploratory thresholds only; preserve per-slot evidence and do not infer a V4 gate.
    gate=model.appearance.gate().detach().flatten()
    split = {}
    if hasattr(model.position, "background_mask"):
        static = model.position.background_mask.flatten()
        split = dict(background_slots=int(static.sum()), background_ids=static.nonzero().flatten().cpu().tolist(),
                     split_sha256=model.position.basis_digest, gate_population="all", scale_population="foreground only",
                     background_gradient_frame="world")
    bound=model.position.config.scale_upper_bound_scale
    scale=upper_bounded(model.position.scale.detach(),bound)/bound
    live=blend>0
    scale_live = live
    if split:
        scale, scale_live = scale[~static], live[~static]
    def quant(v):
        return torch.quantile(v.flatten().double(),torch.tensor([0.,.1,.5,.9,1.],device="cuda",dtype=torch.float64)).cpu().tolist()
    atomic_json(a.output,dict(step=step,arm=meta["arm"],parent=sequence.index_hash,train_views=len(fs)*4,
           zero_all=int((~live).sum()),live_fraction=float(live.double().mean()),max_zero_run_quantiles=quant(longest),
           sum_t_alpha_quantiles=quant(blend),gates=quant(gate),gate_over_half=float((gate>.5).double().mean()),
           **saturation(scale,scale_live), **split,
           positive_saturation=float((scale>.99).double().mean()),saturation_threshold=.99,
           projected_radius_disk_fraction_quantiles=quant(area/(len(fs)*4)),cross_camera_opposed_slots=int(conflicts.sum()),
           both_half_live_slots=int(both.sum()),conflict_ids=conflicts.nonzero().flatten().cpu().tolist(),
           exploratory_half50=dict(denominator=int(long.sum()),conflicts=int((long&conflicts).sum()),ratio=float((long&conflicts).sum()/long.sum()) if long.any() else None),
           per_slot=dict(sum_t_alpha=blend.cpu().tolist(),longest_zero_run=longest.cpu().tolist(),active_frames_per_half=active_count.cpu().tolist()),
           definition='Raster disk area/image area; gradient w.r.t. actual physical owner-local displacement; opposing mutually positive camera-pair means over full halves; no preregistered long-lifetime cutoff; no auto V4 gate'))


if __name__=="__main__":main()
