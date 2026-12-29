"""Run one resolved config without Git, a dispatcher, or admission receipts."""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from DualRep_Dual.utils.config import load_config
from DualRep_Dual.utils.io import file_hash,object_hash,atomic_json
from DualRep_Dual.v3.dataset import verify_train_paths,ACTOR_TRAIN,N3_NAMES,require_current_initialization
from DualRep_Dual.v3.identity import code_identity,procedure_identity
from DualRep_Dual.v3.recovery import fork_warmup,resume_point


def main():
    p=argparse.ArgumentParser();p.add_argument("--config",required=True,type=Path);p.add_argument("--stage",choices=("joints","warmup","skins"),required=True)
    p.add_argument("--output",type=Path);p.add_argument("--joints",type=Path);p.add_argument("--warmup",type=Path)
    p.add_argument('--host',choices='LWB');p.add_argument('--revision',default='standalone-content-addressed');p.add_argument("--warm-sha256");p.add_argument("--resume",action="store_true");p.add_argument("--dry-run",action="store_true")
    p.add_argument("--smoke-steps",type=int,help="Development only: fresh temporary output, no formal checkpoint or admission")
    a=p.parse_args();cfg=load_config(a.config)
    if not cfg.train.v3_protocol:raise ValueError("Expected resolved V3 config")
    if a.dry_run:
        print(json.dumps(dict(stage=a.stage,resolved=cfg.state(),output=str(a.output),joints=str(a.joints),warmup=str(a.warmup),resume=a.resume),indent=2));return
    seal=verify_train_paths(Path(cfg.data.source_path).parent,cfg.data)
    if a.smoke_steps is not None:
        if (a.output or a.stage!="skins" or a.resume or a.warmup or a.warm_sha256 or not a.joints or not 5<=a.smoke_steps<=50):
            raise ValueError("Smoke requires --stage skins, --joints, 5..50 steps and automatic temporary output")
        from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
        from DualRep_Dual.skins.trainer import train_skins
        from DualRep_Dual.utils.data import StreamingDataset
        seq=load_joint_trajectory(a.joints,cfg.memory.joint_cache_frames)
        names={Path(n).stem for n in StreamingDataset(cfg.data).train_names}
        if names not in (set(N3_NAMES),set(ACTOR_TRAIN)):raise ValueError("Smoke requires the physical four-camera training tree")
        with tempfile.TemporaryDirectory(prefix="dualrep_v3_single_smoke_") as tmp:
            train_skins(cfg,seq,tmp,stop_at=a.smoke_steps,record_vram=True)
            print(json.dumps(dict(purpose="engineering_only",steps=a.smoke_steps,latest_sha=file_hash(Path(tmp)/"stage2/checkpoints/latest_resume.pt"))))
        return
    require_current_initialization(seal)
    if not a.output:raise ValueError("Specify the same output on every recovery")
    if not a.host:raise ValueError('Give explicit L/W/B producer host for formal checkpoint receipts')
    gpu=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not gpu.startswith('GPU-') or ',' in gpu:raise ValueError('Bind a single GPU UUID')
    if cfg.train.iterations!=30000 or cfg.train.warmup_steps!=(0 if cfg.skins.position.get("background_slots") else 500) or cfg.skins.budget!=120000 or cfg.train.losses["perceptual"]!=0:
        raise ValueError("Wrong formal V3 budget/recipe")
    from DualRep_Dual.v3.operations import seal_config,recipe,ARMS
    allowed=[arm for arm in ARMS if (arm != "C" or (seal["scene"] != "Bass42" and cfg.train.seed == 17))
             and procedure_identity(recipe(seal['scene'],cfg.train.seed,Path(cfg.data.source_path).parent,arm))==procedure_identity(cfg)]
    if len(allowed)!=1 or (a.stage=='warmup' and allowed[0]!='A') or (a.stage=='joints' and allowed[0] not in ('A','C')):raise ValueError('Config differs from frozen arm')
    arm=allowed[0]
    if arm == "C" and (a.host != "W" or a.warmup or a.warm_sha256):
        raise ValueError("C requires W without warmup")
    out=a.output.resolve();seal_config(out/'config_resolved.yaml',cfg)
    meta=dict(scene=seal['scene'],seed=cfg.train.seed,arm=arm if a.stage=='skins' else a.stage,host=a.host,gpu=gpu,revision=a.revision,
              train_seal=seal['sha256'],placement_fingerprint=seal['placement_fingerprint'],code_sha=code_identity(),recipe_sha=procedure_identity(cfg),config_sha256=file_hash(out/'config_resolved.yaml'))
    manifest_path=out/'run_manifest.json'
    if a.stage=="joints":
        if a.joints or a.warmup:raise ValueError("Stage1 cannot consume stage2/frozen-parent inputs")
        from DualRep_Dual.v3.stage1 import main as joints
        from DualRep_Dual.v3.operations import mark_run,finish_run,stage1_resume_args
        mark_run(manifest_path,meta,a.resume)
        joints([str(a.config),str(out)]+stage1_resume_args(a.resume,out/'stage1/checkpoints/latest.pt'))
        artifact=out/'stage1/joints/index.json'
        finish_run(manifest_path,artifact,meta);return
    if not a.joints:raise ValueError("Stage2 needs its frozen joint archive")
    from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
    from DualRep_Dual.skins.trainer import train_skins
    seq=load_joint_trajectory(a.joints,cfg.memory.joint_cache_frames);seq.verify_integrity()
    manifest=seq.index["metadata"]["joint_training"]
    if (manifest["joint_rng_seed"]!=cfg.train.seed or manifest['training_seal']!=seal['sha256'] or manifest['placement_fingerprint']!=seal['placement_fingerprint']):raise ValueError("Parent training source/seed mismatch")
    if arm == "C":
        from DualRep_Dual.v3.static_split import background_file
        background_file(seq)
    if ("split" in manifest) != (arm == "C"):
        raise ValueError("Wrong joint parent type")
    meta['parent_joints']=seq.index_hash
    if a.stage=='skins' and arm != "C":
        if not a.warmup or not a.warm_sha256 or file_hash(a.warmup)!=a.warm_sha256:raise ValueError('Missing or changed common warmup')
        from DualRep_Dual.v3.identity import read_receipt
        warm=read_receipt(a.warmup)
        if warm['identity']['arm']!='warmup' or warm['identity']['parent_joints']!=seq.index_hash or warm['identity']['placement_fingerprint']!=seal['placement_fingerprint']:
            raise ValueError('Warmup endpoint does not belong to the claimed parent/data')
        meta['warmup_sha256']=a.warm_sha256
    from DualRep_Dual.v3.operations import mark_run,finish_run
    mark_run(manifest_path,meta,a.resume)
    start=None
    if a.stage=="skins" and arm != "C":
        if not a.warmup or not a.warm_sha256 or file_hash(a.warmup)!=a.warm_sha256:raise ValueError("Provide immutable common warmup and SHA")
        if not a.resume:
            start=out/"fork_000500.pt";fork_warmup(a.warmup,start,cfg,seq,a.warm_sha256)
    elif a.warmup or a.warm_sha256:raise ValueError("Warmup cannot consume itself")
    if a.resume:
        cp=out/'stage2/checkpoints'
        if any((cp/n).is_file() for n in ('latest_resume.pt','prev_resume.pt')):start=resume_point(cp)
        else:
            start=out/'fork_000500.pt' if a.stage=='skins' and arm != "C" else out/'stage2/init_skins.pt'
            if not start.is_file():raise ValueError('Missing initial recovery boundary')
    train_skins(cfg,seq,out,resume_checkpoint=start,stop_at=500 if a.stage=='warmup' else None,record_vram=True)
    artifact=out/'stage2/checkpoints'/('step_000500.pt' if a.stage=='warmup' else 'step_030000.pt')
    finish_run(manifest_path,artifact,meta)


if __name__=="__main__":main()
