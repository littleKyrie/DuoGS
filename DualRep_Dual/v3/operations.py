"""Single-task worker. Scheduler, score and recovery are independent operations."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from DualRep_Dual.utils.config import load_config
from DualRep_Dual.utils.io import atomic_json, file_hash, object_hash
from DualRep_Dual.v3.dataset import SCENES,frames,verify_train_paths,require_current_initialization
from DualRep_Dual.v3.identity import code_identity,procedure_identity
from DualRep_Dual.v3.recovery import fork_warmup, resume_point

ARMS={"A":(3,1,1,.001,"none"),"H":(1,1,1,.001,"none"),"H0":(0,1,1,.001,"none"),
      "C":(3,1,1,.001,"none"),
      "S":(3,1,2,.001,"none"),"HS":(1,1,2,.001,"none"),"P":(3,4,1,.001,"none"),"PS":(3,4,2,.001,"none"),
      "G":(1,1,1,0.,"none"),"T2":(1,1,1,.001,"t2"),"HST2":(1,1,2,.001,"t2"),
      "Tstat":(1,1,1,.001,"tstat"),"Tperm":(1,1,1,.001,"tperm"),"Tlin":(1,1,1,.001,"tlin"),
      "T_psd":(1,1,1,.001,"psd"),"Ttie":(1,1,1,.001,"ttie")}


def recipe(scene,seed,prepare,arm):
    cap,pos,scale,gate,time=ARMS[arm];fs=frames(scene);bass=scene=="Bass42"
    if arm == "C" and (bass or seed != 17):
        raise ValueError("C is registered only for N3DV seed 17")
    split = {"background_slots": 60000} if arm == "C" else {}
    return load_config(overrides=dict(data=dict(source_path=str(prepare/"train"),ply_path=str(prepare/"train/points3d.ply"),
        format="colmap" if bass else "transforms",frame_st=fs.start,frame_ed=fs.stop,allow_random_init=False,
        white_background=bass,resolution=2 if bass else 1),
        skins=dict(active_sh_cap=cap,position=dict(position_bound_scale=pos,scale_upper_bound_scale=scale,temporal_offset_mode=time,temporal_basis_seed=seed,**split)),
        train=dict(v3_protocol=True,warmup_steps=0 if split else 500,seed=seed,losses=dict(gate=gate)),memory=dict(joint_cache_frames=len(fs),mapping_cache_frames=len(fs),image_cache_views=4*len(fs))))


def git(*args):
    from DualRep_Dual.utils.io import PROJECT_ROOT
    return subprocess.check_output(["git","-c","safe.directory="+PROJECT_ROOT.as_posix(),"-C",str(PROJECT_ROOT),*args],text=True).strip()


def fixed(revision):
    from DualRep_Dual.utils.io import PROJECT_ROOT
    common=Path(git("rev-parse","--path-format=absolute","--git-common-dir")).resolve().parent
    if (not revision or len(revision)!=40 or git("rev-parse","HEAD")!=revision or git("rev-parse","--abbrev-ref","HEAD")!="HEAD"
            or git("status","--porcelain","--untracked-files=all") or common==PROJECT_ROOT):
        raise ValueError("Formal run requires a clean detached worktree at the specified full commit")
    if Path(sys.executable).absolute().parent.parent.resolve() != (common/".venv").resolve():
        raise ValueError("Use the main repository's shared .venv")
    return common/"output/DualRep_Dual/v3"


def seal_config(path,c):
    text=yaml.safe_dump(c.state(),sort_keys=True,allow_unicode=True)
    if path.exists():
        if path.read_text("utf8")!=text:raise ValueError("Resolved configuration changed")
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x",encoding="utf8",newline="\n") as f:f.write(text)


def mark_run(path,meta,resume):
    if path.exists():
        previous=json.loads(path.read_text())
        if not resume or any(previous.get(k)!=v for k,v in meta.items()):
            raise ValueError("Run identity mismatch or --resume required")
        if previous.get("status")=="completed":raise ValueError("Completed run is immutable")
    elif resume:raise ValueError("No run identity to resume")
    old=json.loads(path.read_text()) if path.exists() else {}
    started=time.time();elapsed=float(old.get('elapsed_before_attempt',0.))+max(0.,started-float(old.get('attempt_started',started)))
    atomic_json(path,dict(**meta,status='running',attempt_started=started,elapsed_before_attempt=elapsed))


def finish_run(path,artifact,meta):
    if meta['arm']!='joints':
        from DualRep_Dual.v3.recovery import validate_terminal
        if artifact!=validate_terminal(path.parent):raise ValueError('Wrong terminal endpoint')
    prior=json.loads(path.read_text());now=time.time();start=prior['attempt_started'];elapsed=prior['elapsed_before_attempt']
    atomic_json(path,dict(**meta,status='completed',artifact=str(artifact.relative_to(path.parent)),checkpoint_sha256=file_hash(artifact),
        attempt_started=start,attempt_finished=now,elapsed_before_attempt=elapsed,total_elapsed_seconds=elapsed+now-start))


def stage1_resume_args(resume,latest):
    return ["--resume",str(latest)] if resume and latest.is_file() else []


def run(scene,seed,stage,arm,revision,resume,host):
    root=fixed(revision);prepare=root/SCENES[scene]/"prepare";base=prepare.parent/f"seed_{seed}"
    if arm == "C":
        if stage == "warmup" or host != "W":
            raise ValueError("C is a W-only independent run without warmup")
        base = base.with_name(base.name + "_C")
    run=base/("joints" if stage=="joints" else "warmup" if stage=="warmup" else "skins/"+arm)
    cfg=recipe(scene,seed,prepare,arm if stage=="skins" or arm=="C" else "A")
    seal=verify_train_paths(prepare,cfg.data)
    require_current_initialization(seal)
    if seal["scene"]!=scene:raise ValueError("Scene and prepared seal mismatch")
    devices=os.environ.get("CUDA_VISIBLE_DEVICES","")
    if not devices.startswith("GPU-") or "," in devices:raise ValueError("Bind worker to exactly one physical GPU UUID")
    conf=run/"config_resolved.yaml";seal_config(conf,cfg)
    meta=dict(scene=scene,seed=seed,arm=arm if stage=="skins" else stage,host=host,gpu=devices,
              revision=revision,train_seal=seal['sha256'],placement_fingerprint=seal['placement_fingerprint'],config_sha256=file_hash(conf),code_sha=code_identity(),recipe_sha=procedure_identity(cfg))
    signature=run/"run_manifest.json"
    joints=base/"joints/stage1/joints"
    if stage=="joints":
        stage1=run/"stage1/checkpoints/latest.pt"
        command=[sys.executable,"-m","DualRep_Dual.v3.stage1",str(conf),str(run)]
        command+=stage1_resume_args(resume,stage1)
    else:
        from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
        from DualRep_Dual.skins.trainer import train_skins
        seq=load_joint_trajectory(joints,cfg.memory.joint_cache_frames)
        seq.verify_integrity()
        jm=json.loads((base/"joints/stage1/manifest.json").read_text())
        if jm["seed"]!=seed or jm["joint_rng_seed"]!=seed or jm["training_seal"]!=seal["sha256"] or jm['placement_fingerprint']!=seal['placement_fingerprint']:
            raise ValueError("Parent training data or RNG seed mismatch")
        meta["parent_joints"]=seq.index_hash
        if arm == "C":
            if seq.index["metadata"]["joint_training"] != jm:
                raise ValueError("C parent manifest and archive disagree")
            from DualRep_Dual.v3.static_split import background_file
            background_file(seq)
        if ("split" in jm) != (arm == "C"):
            raise ValueError("Wrong foreground/full-scene parent")
        if stage=="skins" and arm != "C":
            warm=base/"warmup/stage2/checkpoints/step_000500.pt"
            wmeta=json.loads((base/"warmup/run_manifest.json").read_text())
            if wmeta.get("status")!="completed" or wmeta["parent_joints"]!=seq.index_hash or wmeta["checkpoint_sha256"]!=file_hash(warm):
                raise ValueError("Missing common warmup or invalid SHA")
            from DualRep_Dual.v3.identity import read_receipt
            wr=read_receipt(warm)
            if wr['identity']['parent_joints']!=seq.index_hash or wr['identity']['placement_fingerprint']!=seal['placement_fingerprint'] or wr['step']!=500:raise ValueError('Wrong warmup receipt')
            meta['warmup_sha256']=wmeta['checkpoint_sha256']
    if signature.exists():
        previous=json.loads(signature.read_text())
        if any(previous.get(k)!=v for k,v in meta.items() if k!="gpu" or previous["status"]!="completed"):raise ValueError("Changed stage dependencies or output collision")
        if previous["status"]=="completed":
            artifact=run/previous["artifact"]
            if file_hash(artifact)!=previous["checkpoint_sha256"]: raise ValueError("Completed artifact hash mismatch")
            if stage=='joints':
                from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
                load_joint_trajectory(joints).verify_integrity()
            else:
                from DualRep_Dual.v3.recovery import validate_terminal
                validate_terminal(run)
            return
        if not resume:raise FileExistsError("Unfinished output requires --resume")
    elif resume:raise ValueError("No registered run to resume")
    started=time.time();elapsed=0.
    if signature.exists():
        old=json.loads(signature.read_text())
        elapsed=float(old.get('elapsed_before_attempt',0.)) + max(0.,started-float(old.get('attempt_started',started)))
    atomic_json(signature,dict(**meta,status='running',attempt_started=started,elapsed_before_attempt=elapsed))
    if stage=="joints":
        subprocess.run(command,check=True);artifact=joints/"index.json"
    else:
        start=None
        if resume:
            checkpoints=run/"stage2/checkpoints"
            if checkpoints.exists() and any((checkpoints/n).exists() for n in ("latest_resume.pt","prev_resume.pt")):
                start=resume_point(checkpoints)
            elif stage=="skins" and arm != "C" and (run/"fork_000500.pt").is_file():
                start=run/"fork_000500.pt"
            elif (run/"stage2/init_skins.pt").is_file():
                start=run/"stage2/init_skins.pt"
            else:raise ValueError("No valid in-place recovery boundary")
        elif stage=="skins" and arm != "C":
            start=run/"fork_000500.pt"
            fork_warmup(warm,start,cfg,seq,meta["warmup_sha256"])
        train_skins(cfg,seq,run,resume_checkpoint=start,stop_at=500 if stage=='warmup' else None,record_vram=True)
        artifact=run/"stage2/checkpoints"/("step_000500.pt" if stage=="warmup" else "step_030000.pt")
    finish_run(signature,artifact,meta)


def main():
    p=argparse.ArgumentParser();p.add_argument("scene",choices=SCENES);p.add_argument("stage",choices=["joints","warmup","skins"])
    p.add_argument("--arm",choices=ARMS,default="A");p.add_argument("--seed",type=int,choices=[17,41],default=17)
    p.add_argument("--revision",required=True);p.add_argument("--host",choices="LWB",required=True)
    p.add_argument("--resume",action="store_true");p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    if not a.execute:
        print(json.dumps(recipe(a.scene,a.seed,Path("PREPARE"),a.arm).state(),indent=2));return
    run(a.scene,a.seed,a.stage,a.arm,a.revision,a.resume,a.host)


if __name__=="__main__":main()
