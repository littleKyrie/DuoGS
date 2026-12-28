"""CPU-only D010 profile of the real frozen A-safe field. No renderer or training."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[4]))

import numpy as np
import torch

from DualRep_Dual.utils.config import load_config
from DualRep_Dual.utils.data import StreamingDataset
from DualRep_Dual.v2.binding import local_terms
from DualRep_Dual.v2.binding_runtime import BindingRuntime
from DualRep_Dual.v2.inputs import sha
from DualRep_Dual.v2.intervention import parent_loader, warm_record
from DualRep_Dual.v2.trajectory import CachedTrajectory


def require(ok, why):
    if not ok:
        raise ValueError(why)


def one(root, mode, samples, group, field_hash):
    warm=root/"bind-A-safe-warm"
    record,sig,ck,seal=warm_record(warm)
    cfg=load_config(overrides=record["config"])
    traj=CachedTrajectory(root/"motion-A-safe/stage1/joints",record["cache_mib"]*1024**2,cfg.skins.keyframe_stride)
    traj.verify_integrity()
    model,_,payload=parent_loader(sig,seal["sha256"]).load_training_model(ck,traj,"cpu",cfg)
    require(model.position.offset.device.type=="cpu","CPU-only replay")
    del payload
    with tempfile.TemporaryDirectory(prefix="dualrep-d010-cpu-") as temp:
        rt=BindingRuntime(root/"bind-A-safe-field",group,"strict",Path(temp),cfg,traj,
            inputs_hash=record["inputs"],warm_sha=seal["sha256"],expected_field_index=field_hash,
            cache_mib=0 if mode=="old" else 2048,mapping_frames=0 if mode=="old" else 42)
        rt.attach(model)
        pos=model.position
        evidence=[]
        mapper_time=0.
        total=time.perf_counter()
        for i,f in enumerate(samples):
            start=time.perf_counter()
            # Reproduce the mapping request order of model.at and temporal neighbor.
            pos.mapping.get(f)
            pos.mapping.get(f-1 if f>traj.frames[0] else f+1)
            mapper_time+=time.perf_counter()-start
            (b,k,g,t),stats=rt._frame(pos,f)
            # Compare the exact operators plus a real-sized deterministic
            # nonzero synthetic local offset, holding renderer/appearance fixed.
            z=torch.linspace(-.7,.7,pos.offset.numel()).reshape_as(pos.offset)
            z=(z*(i+1)/len(samples)).requires_grad_()
            lw=pos.config.loss_weights["local"]
            terms=local_terms(z,{"position/local":lw*(z.tanh()/math.sqrt(3)).square().sum(1).mean()},
                              group,k,b,g,t,lw,lw)
            loss=sum(terms.values())
            grad,=torch.autograd.grad(loss,z)
            from DualRep_Dual.v2.binding_evidence import array_hash
            evidence.append(dict(frame=f,operators=array_hash(b,k,g,t),gradient=array_hash(grad),
                                 loss=float(loss.detach()),stats=stats))
        elapsed=time.perf_counter()-total
        return dict(mode=mode,seconds=elapsed,mapping_pair_host_s=mapper_time,
                    mapping_cache_actual=pos.mapping.cache.capacity,
                    cache=rt.cache_report(),trajectory=traj.cache.read_seconds,values=evidence)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True,help="historical outputs directory (read only)")
    p.add_argument("--group",choices=("A","G","D","X","D-same"),default="D")
    p.add_argument("--unique",type=int,default=3)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--out",type=Path,help="optional new JSON receipt")
    a=p.parse_args()
    require(a.out is None or not a.out.exists(),"Output already exists")
    if not 2 <= a.unique<=6 or not 2<=a.repeats<=5:
        p.error("short replay only")
    torch.set_num_threads(a.threads)
    root=a.root.resolve(strict=True)
    original=json.loads((root/"bind-A-safe-A/run.json").read_text(encoding="utf8"))
    field_hash=original["experiment"]["field_index"]
    require(sha(root/"bind-A-safe-field/index.json")==field_hash,"Signed evidence index mismatch")
    cfg=load_config(overrides=original["config"])
    ds=StreamingDataset(cfg.data,0)
    rng=random.Random(original["seed_record"]["camera_sampler_seed"])
    seq=[(rng.choice(cfg.data.frames),rng.choice(ds.train_names)) for _ in range(30000)]
    rows=[json.loads(l) for l in (root/"bind-A-safe-A/stage2/train_log.jsonl").read_text().splitlines()]
    require(all(seq[r["step"]-1]==(r["frame"],r["camera"]) for r in rows),"Historical sampler replay mismatch")
    chosen=[]
    for f,c in seq[cfg.train.warmup_steps:]:
        if f not in [r[0] for r in chosen]:
            chosen.append((f,c))
        if len(chosen)==a.unique:
            break
    # Same real frames as historical draws, intentional reordering/repeats for
    # deterministic cache comparison. Not a measured full-training speedup.
    ordered=chosen*a.repeats
    images=[]
    for cap in (0,a.unique):
        reader=StreamingDataset(cfg.data,cap)
        start=time.perf_counter()
        from DualRep_Dual.v2.binding_evidence import array_hash
        dig=[array_hash(reader.image(f,c)) for f,c in ordered]
        images.append(dict(cap=cap,seconds=time.perf_counter()-start,hashes=dig))
    require(images[0]["hashes"]==images[1]["hashes"],"Image bytes differ")
    old=one(root,"old",[f for f,c in ordered],a.group,field_hash)
    new=one(root,"new",[f for f,c in ordered],a.group,field_hash)
    require(old.pop("values")==new.pop("values"),"Operator, gradient or statistics differs")
    receipt=dict(group=a.group,frames_camera=ordered,torch=torch.__version__,numpy=np.__version__,
         threads=a.threads,blas=os.environ.get("OPENBLAS_NUM_THREADS"),image_seconds=[{k:v for k,v in item.items() if k!="hashes"} for item in images],
         exact_image_hashes=True,exact_operators_gradients_stats=True,
         old=old,new=new,field_index_sha256=field_hash,source_root=str(root))
    if a.out is not None:
        a.out.parent.mkdir(parents=True,exist_ok=True)
        with a.out.open("x",encoding="utf8") as out:
            json.dump(receipt,out,indent=2,allow_nan=False)
            out.write("\n")
    print(json.dumps(receipt,ensure_ascii=True,indent=2),flush=True)

if __name__=="__main__":
    main()
