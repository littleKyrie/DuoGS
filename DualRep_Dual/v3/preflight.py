"""Local measurement and proof collection. Absence of evidence blocks a queue."""
import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path

from DualRep_Dual.utils.io import atomic_json,file_hash
from DualRep_Dual.v3.dataset import verify_train,require_current_initialization
from DualRep_Dual.v3.operations import recipe
from DualRep_Dual.v3.identity import procedure_identity,code_identity
from DualRep_Dual.v3.recovery import fork_warmup


def load_bound(ref):
    p=Path(ref["path"])
    if file_hash(p)!=ref["sha256"]:raise ValueError("Evidence changed: "+str(p))
    return json.loads(p.read_text("utf8"))


HARDWARE_SCHEMA="v3-hardware-admission/5"
SUBJECT=("scene","arm","seed","train_seal","placement_fingerprint","recipe_sha","code_sha","parent_sha256","warmup_sha256")
HOST=("host","revision","code_sha","machine_name")


def hardware():
    import platform,torch
    gpu=os.environ.get("CUDA_VISIBLE_DEVICES","")
    if not gpu.startswith("GPU-") or "," in gpu or torch.cuda.device_count()!=1:raise ValueError("Bind one physical GPU UUID")
    props=torch.cuda.get_device_properties(0);actual=str(props.uuid)
    if gpu.lower().removeprefix("gpu-")!=actual.lower().removeprefix("gpu-"):raise ValueError("Declared GPU disagrees with runtime "+actual)
    return dict(machine_name=platform.node(),device=props.name)


def evidence(q, *, check_host=True):
    if q.get("schema")!=HARDWARE_SCHEMA:raise ValueError("Regenerate hardware receipt")
    # Training speed, serializer replay and 5080 roundtrip are independent checks.
    data=verify_train(Path(q["prepare"]));require_current_initialization(data)
    if data["scene"]!=q["scene"] or data["sha256"]!=q["train_seal"]:raise ValueError("Different training data")
    names=('gpu','host','scene','arm','revision','train_seal','placement_fingerprint','seed','recipe_sha','code_sha','parent_sha256','warmup_sha256')
    if q['placement_fingerprint']!=data['placement_fingerprint'] or q['code_sha']!=code_identity():raise ValueError('Prepared placement or implementation identity changed')
    from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
    parent=load_joint_trajectory(Path(q['joints']));parent.verify_integrity()
    if parent.index_hash!=q['parent_sha256'] or file_hash(Path(q['warmup']))!=q['warmup_sha256']:raise ValueError('Changed parent/warmup')
    from DualRep_Dual.v3.identity import read_receipt
    r=read_receipt(Path(q['warmup']))
    jm=parent.index['metadata']['joint_training']
    if jm['joint_rng_seed']!=q['seed'] or jm['placement_fingerprint']!=q['placement_fingerprint'] or r['identity']['parent_joints']!=q['parent_sha256'] or r['step']!=500:
        raise ValueError('Preflight parent/warmup is not the declared seed/placement')
    if procedure_identity(recipe(q['scene'],q['seed'],Path(q['prepare']),q['arm']))!=q['recipe_sha']:raise ValueError('Wrong GPU sample recipe')
    for label in (('profile','resume','roundtrip') if check_host else ('profile',)):
        e=load_bound(q[label+"_ref"])
        if any(e[k]!=q[k] for k in (names+('machine_name',) if label=='profile' else HOST)):raise ValueError("Evidence provenance mismatch: "+label)
        if label=="profile":
            samples=e['seconds']
            rows=[json.loads(l) for l in Path(e['raw_log']).read_text().splitlines()]
            if file_hash(Path(e['raw_log']))!=e['raw_log_sha'] or [r['step'] for r in rows if 1001<=r['step']<=1500]!=list(range(1001,1501)) or [r['wall_seconds'] for r in rows if 1001<=r['step']<=1500]!=samples:raise ValueError('Measured log mismatch')
            if [r['step'] for r in rows]!=list(range(501,1501)) or any(not math.isfinite(r['wall_seconds']) or r['wall_seconds']<=0 for r in rows) or len(samples)!=500 or not all(math.isfinite(t) and t>0 for t in samples):raise ValueError("Need 500 measured hot steps")
            if q["hot_steps"]!=len(samples) or not math.isclose(q["sec_per_step"],sum(samples)/len(samples),rel_tol=1e-8):raise ValueError("Unmeasured step speed")
        elif label=='resume':
            from DualRep_Dual.v3.replay import verify_recovery
            recovery=e;verify_recovery(e)
        else:
            from DualRep_Dual.v3.replay import verify_roundtrip
            if any(e[k]!=recovery[k] for k in SUBJECT+('gpu',)) or e['recovery']['sha256']!=q['resume_ref']['sha256']:
                raise ValueError("Use exact same representative replay (including archive bytes) for roundtrip")
            verify_roundtrip(e)
    # Parent/warm timing derives from actual completed producer stage manifests, not arbitrary budget scalars.
    for label,expected in (('parent',q['parent_sha256']),('warmup',q['warmup_sha256'])):
        r=load_bound(q[label+'_manifest'])
        if (r['status']!='completed' or r['checkpoint_sha256']!=expected or r['seed']!=q['seed'] or r['host']!=q['host'] or r['placement_fingerprint']!=q['placement_fingerprint'] or not math.isclose(q[label+'_hours'],r['total_elapsed_seconds']/3600,rel_tol=1e-8)):
            raise ValueError('Unverified parent/warmup cost')
    if not math.isclose(q['startup_hours'],sum(r['wall_seconds'] for r in rows if r['step']<=1000)/3600,rel_tol=1e-8):raise ValueError('Unverified startup time')
    return True


def main():
    p=argparse.ArgumentParser();p.add_argument("scene");p.add_argument("arm");p.add_argument("prepare",type=Path)
    p.add_argument("joints",type=Path);p.add_argument("warmup",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--seed",type=int,default=17);p.add_argument("--host",choices="LWB",required=True);p.add_argument("--revision",required=True)
    p.add_argument("--warm-sha256",required=True);p.add_argument("--measure",action="store_true")
    a=p.parse_args()
    if not a.measure:print("Not running: explicit --measure performs 500 warm and 500 hot diagnostic updates in a temporary directory.");return
    from DualRep_Dual.v3.operations import fixed
    fixed(a.revision)
    from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
    from DualRep_Dual.skins.trainer import train_skins
    hw=hardware();seal=verify_train(a.prepare);require_current_initialization(seal);c=recipe(a.scene,a.seed,a.prepare,a.arm);c.train.log_every=1
    if seal["scene"]!=a.scene or a.output.exists():raise ValueError("Scene or output collision")
    seq=load_joint_trajectory(a.joints,c.memory.joint_cache_frames);seq.verify_integrity()
    with tempfile.TemporaryDirectory(prefix="dualrep_v3_profile_") as temp:
        out=Path(temp);fork=out/"fork.pt";fork_warmup(a.warmup,fork,c,seq,a.warm_sha256)
        train_skins(c,seq,out,resume_checkpoint=fork,stop_at=1500,record_vram=True)
        rows=[json.loads(l) for l in (out/"stage2/train_log.jsonl").read_text().splitlines()]
        hot=[r for r in rows if 1001<=r["step"]<=1500]
        if [r["step"] for r in hot]!=list(range(1001,1501)):raise ValueError("Incomplete heat window")
        raw=a.output.with_suffix('.jsonl')
        with raw.open('xb') as dst:dst.write((out/'stage2/train_log.jsonl').read_bytes())
        atomic_json(a.output,dict(**hw,scene=a.scene,arm=a.arm,seed=a.seed,gpu=os.environ['CUDA_VISIBLE_DEVICES'],host=a.host,
            revision=a.revision,train_seal=seal['sha256'],placement_fingerprint=seal['placement_fingerprint'],code_sha=code_identity(),recipe_sha=procedure_identity(c),
            seconds=[r['wall_seconds'] for r in hot],raw_log=str(raw.resolve()),raw_log_sha=file_hash(raw),
            peak_allocated=max(r['cuda_peak_allocated'] for r in hot),warmup_sha256=a.warm_sha256,parent_sha256=seq.index_hash))


if __name__=="__main__":main()
