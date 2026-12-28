"""D010 real-model CUDA same-state forward/backward replay; never optimizer.step."""
import argparse
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import random
import sys
import subprocess
import threading
import gc
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[4]))

import torch
from DualRep_Dual.skins import trainer
from DualRep_Dual.utils.config import load_config
from DualRep_Dual.utils.data import StreamingDataset
from DualRep_Dual.v2.binding_runtime import BindingRuntime
from DualRep_Dual.v2.binding_evidence import array_hash
from DualRep_Dual.v2.intervention import parent_loader, warm_record
from DualRep_Dual.v2.inputs import sha
from DualRep_Dual.v2.trajectory import CachedTrajectory
from gaussian_renderer import render
from utils import loss_utils


def require(condition, why):
    if not condition:
        raise RuntimeError(why)


def piece(fn, times, tag):
    # Event is the GPU timeline interval across this synchronized scope. Since
    # the scope may include host waits, it is not a hardware utilization sample.
    torch.cuda.synchronize()
    t=time.perf_counter()
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start.record()
    result=fn()
    end.record()
    end.synchronize()
    times[tag]=dict(host_wall_s=time.perf_counter()-t,cuda_event_span_ms=start.elapsed_time(end))
    return result


def start_gpu_samples():
    # Optional telemetry, local physical GPU0 selected by launch command.
    # Sampling spans the whole replay, including CPU gaps, not kernel utilization.
    rows=[]
    try:
        proc=subprocess.Popen(["nvidia-smi","-i","0","--query-gpu=utilization.gpu,memory.used",
            "--format=csv,noheader,nounits","-lms","1000"],stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,text=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    except OSError as exc:
        return None,None,rows,str(exc)
    def read():
        for line in proc.stdout:
            col=line.strip().split(",")
            try:
                rows.append(dict(t=time.perf_counter(),gpu_util_percent=float(col[0]),
                                 device_memory_used_mib=float(col[1])))
            except (ValueError,IndexError):
                continue
    thread=threading.Thread(target=read,daemon=True)
    thread.start()
    return proc,thread,rows,None


def replay(root, samples, cache, field_hash):
    warm=root/"bind-A-safe-warm"
    record,sig,ck,seal=warm_record(warm)
    cfg=load_config(overrides=record["config"])
    dataset=StreamingDataset(cfg.data,cfg.memory.image_cache_views)
    traj=CachedTrajectory(root/"motion-A-safe/stage1/joints",record["cache_mib"]*1024**2,cfg.skins.keyframe_stride)
    traj.verify_integrity()
    device=torch.device("cuda:0")
    model,_,payload=parent_loader(sig,seal["sha256"]).load_training_model(ck,traj,device,cfg)
    del payload
    require(not cfg.train.losses["perceptual"],"Perceptual-loss recipe differs")
    pipe=SimpleNamespace(compute_cov3D_python=False,convert_SHs_python=False,separate_sh=True,debug=False)
    bg=torch.tensor([float(cfg.data.white_background)]*3,dtype=torch.float32,device=device)
    p=model.position
    # Identical deterministic nonzero raw offsets, so the real binding
    # mechanism and counterfactual gradients have an opportunity to trigger.
    with torch.no_grad():
        p.offset.copy_(torch.linspace(-.6,.6,p.offset.numel(),device=device,dtype=p.offset.dtype).reshape_as(p.offset))
    outputs=[]
    with tempfile.TemporaryDirectory(prefix="dualrep-d010-gpu-") as temp:
        rt=BindingRuntime(root/"bind-A-safe-field","D","strict",Path(temp),cfg,traj,
             inputs_hash=record["inputs"],warm_sha=seal["sha256"],expected_field_index=field_hash,
             cache_mib=2048 if cache else 0,mapping_frames=42 if cache else 0)
        rt.attach(model)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start_total=time.perf_counter()
        values=[]
        for i,(f,c) in enumerate(samples):
            metrics={}
            model.zero_grad(set_to_none=True)
            camera,target=piece(lambda:dataset.camera(f,c,device),metrics,"image_camera")
            view,state=piece(lambda:model.at(f,traj,sh_degree=0),metrics,"current_mapping_forward")
            pred=piece(lambda:render(camera,view,pipe,bg)["render"],metrics,"render")
            terms=piece(lambda:trainer.reconstruction_losses(pred,target,cfg),metrics,"reconstruction")
            neighbor=piece(lambda:p.evaluate(f-1 if f>traj.frames[0] else f+1),metrics,"neighbor_mapping_forward")
            terms.update(piece(lambda:rt.regularize(model,state,traj.time(f),neighbor,trainer.regularization_losses),
                               metrics,"binding_regularize_audit"))
            loss=trainer.weighted_loss(terms,cfg)
            require(bool(torch.isfinite(loss)),"Nonfinite replay loss")
            piece(loss.backward,metrics,"backward")
            # Separately measured SSIM call, not added to the actual loss.
            def ssim_detached():
                with torch.no_grad():
                    return loss_utils.fast_ssim(pred.detach(),target)
            val=piece(ssim_detached,metrics,"ssim_forward_extra")
            require(bool(torch.isfinite(val)),"Nonfinite SSIM")
            grads={}
            for name,param in model.named_parameters():
                if param.grad is not None:
                    g=param.grad.detach().cpu()
                    require(bool(torch.isfinite(g).all()),"Nonfinite gradient "+name)
                    grads[name]=g
            op=rt.cache[-1][0]
            require(rt.cache[0]==f,"Wrong cached frame")
            loss_terms={k:float(v.detach()) for k,v in terms.items()}
            values.append(dict(frame=f,camera=c,loss=float(loss.detach()),terms=loss_terms,
                    operator_hash=array_hash(*op),render=pred.detach().cpu(),grads=grads))
            outputs.append(dict(frame=f,camera=c,loss=float(loss.detach()),ssim=float(val),timing=metrics,
                    operator_hash=values[-1]["operator_hash"],allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                    reserved_peak_bytes=torch.cuda.max_memory_reserved()))
            print(f"{'new' if cache else 'old'} replay {i+1}/{len(samples)} {f}/{c}",flush=True)
            del camera, target, view, state, pred, neighbor, terms, loss, val
        report=dict(total_seconds=time.perf_counter()-start_total,cache=rt.cache_report(),
                    active_mapping_cache_frames=p.mapping.cache.capacity,samples=outputs)
        return report,values


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--threads",type=int,default=2)
    args=a.parse_args()
    require(not args.out.exists(),"Output already exists")
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,
            "Expose exactly one explicitly approved GPU")
    torch.cuda.set_device(0)
    torch.set_num_threads(args.threads)
    root=args.root.resolve(strict=True)
    base=json.loads((root/"bind-A-safe-A/run.json").read_text(encoding="utf8"))
    cfg=load_config(overrides=base["config"])
    ds=StreamingDataset(cfg.data,0)
    rng=random.Random(base["seed_record"]["camera_sampler_seed"])
    sequence=[(rng.choice(cfg.data.frames),rng.choice(ds.train_names)) for _ in range(30000)]
    rows=[json.loads(l) for l in (root/"bind-A-safe-A/stage2/train_log.jsonl").read_text().splitlines()]
    require(all(sequence[r["step"]-1]==(r["frame"],r["camera"]) for r in rows),"Sampler mismatch")
    first=[]
    for f,c in sequence[cfg.train.warmup_steps:]:
        if f not in [r[0] for r in first]:
            first.append((f,c))
        if len(first)==2:
            break
    samples=first*3
    field_hash=base["experiment"]["field_index"]
    require(sha(root/"bind-A-safe-field/index.json")==field_hash,"Signed field hash differs")
    smi,thread,util_rows,util_error=start_gpu_samples()
    try:
        old_start=time.perf_counter()
        old,a=replay(root,samples,False,field_hash)
        old_end=time.perf_counter()
        gc.collect()
        torch.cuda.empty_cache()
        new_start=time.perf_counter()
        new,b=replay(root,samples,True,field_hash)
        new_end=time.perf_counter()
    finally:
        if smi is not None:
            smi.terminate()
            try:
                smi.wait(timeout=5)
            except subprocess.TimeoutExpired:
                smi.kill()
                smi.wait()
            thread.join(timeout=2)
    for report,begin,end in ((old,old_start,old_end),(new,new_start,new_end)):
        rows=[r for r in util_rows if begin<=r["t"]<=end]
        report["device_samples_1s"]=[dict(seconds_since_start=r["t"]-begin,
            gpu_util_percent=r["gpu_util_percent"],device_memory_used_mib=r["device_memory_used_mib"]) for r in rows]
        report["device_sampling_error"]=util_error if util_error else (None if rows else "No samples received")
    # Bounds established before evaluation; same exact field/operator identity.
    # CUDA rasterization can be nondeterministic at the gradient level.
    bounds=dict(render_atol=2e-6,render_rtol=2e-5,grad_atol=1e-6,grad_rtol=1e-3,loss_atol=2e-6)
    checks=[]
    for x,y in zip(a,b):
        require(x["operator_hash"]==y["operator_hash"],"Operator bytes differ")
        require(x["grads"].keys()==y["grads"].keys(),"Gradient set differs")
        check=dict(frame=x["frame"],camera=x["camera"],loss_abs=abs(x["loss"]-y["loss"]),
                   terms_abs={k:abs(x["terms"][k]-y["terms"][k]) for k in x["terms"]},
                   render_abs=float((x["render"]-y["render"]).abs().max()),
                   render_close=bool(torch.allclose(x["render"],y["render"],rtol=bounds["render_rtol"],atol=bounds["render_atol"])),
                   operator_equal=True,grads={})
        for name,g in x["grads"].items():
            q=y["grads"][name]
            check["grads"][name]=dict(maxabs=float((g-q).abs().max()),close=bool(torch.allclose(
                g,q,rtol=bounds["grad_rtol"],atol=bounds["grad_atol"])))
        checks.append(check)
    passed=all(c["loss_abs"]<=bounds["loss_atol"] and all(v<=bounds["loss_atol"] for v in c["terms_abs"].values())
          and c["render_close"] and all(v["close"] for v in c["grads"].values()) for c in checks)
    result=dict(pass_equivalence=passed,torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
                numpy=__import__("numpy").__version__,ssim_fused_runtime=loss_utils.USE_FUSED_SSIM,
                samples=samples,bounds=bounds,checks=checks,old=old,new=new,threads=args.threads,
                openblas_threads=os.environ.get("OPENBLAS_NUM_THREADS"))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(dict(passed=passed,old_seconds=old["total_seconds"],new_seconds=new["total_seconds"],out=str(args.out))))
    require(passed,"Same-state GPU equivalence failed; do not enable optimized training")


if __name__=="__main__":
    main()
