"""DualRep M0/M1 user entry. No subprocess, data reads or device access for --help/preview."""
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT))
from DualRep_Dual.v2.inputs import load,plan


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.set_defaults(func=None)
    sub=p.add_subparsers(dest="action",required=True)
    def cmd(name,**args):
        child=sub.add_parser(name,allow_abbrev=False)
        for flag,options in args.items():
            child.add_argument("--"+flag.replace("_","-"),**options)
        return child
    required=dict(required=True,type=Path)
    frames=dict(required=True,nargs="+",type=int)
    cmd("preview",spec=required)
    cmd("prepare",spec=required,source=required,out=required)
    cmd("actor4-prepare",source=required,consumer=required,out=required,frames=frames,split=dict(choices=["ring4","ring8"],required=True),seed=dict(type=int,default=0))
    k=cmd("kubric-prepare",trial=required,out=required,views=dict(nargs="+",required=True),frames=frames,
        seed=dict(type=int,default=0),random_points=dict(type=int,default=100000),random_extent=dict(type=float,default=1.15))
    cadence=k.add_mutually_exclusive_group(required=True)
    cadence.add_argument("--fps",type=float,help="verified physical frame rate, not the number of frames")
    cadence.add_argument("--frame-time",action="store_true",help="use original frame indices; physical FPS unknown")
    cmd("audit",inputs=required)
    cmd("archive",archive=required)
    cmd("train",inputs=required,config=required,out=required,stage=dict(choices=("joints","skins"),required=True),
        mode=dict(choices=("A","A-safe"),default="A-safe"),archive=dict(type=Path),resume=dict(type=Path),cache_mib=dict(type=int,default=256),keep_boundary=dict(type=str),resume_in_place=dict(action="store_true"),resume_checkpoint=dict(type=Path))
    route=dict(choices=("F_M","F_H"),default="F_M")
    train_io=dict(inputs=required,config=required,out=required)
    resume_flag=dict(action="store_true")
    bind_io=dict(**train_io,archive=required)
    cmd("motion-train",**train_io,resume_in_place=resume_flag,resume_checkpoint=dict(type=Path),group=dict(choices=("A-safe","Robust","V+res","G","D","X"),required=True),route=dict(choices=("F_M","F_H","F_H+q_count"),default="F_M"))
    cmd("binding-warmup",**bind_io,resume_in_place=resume_flag,resume_checkpoint=dict(type=Path),warmup_step=dict(type=int,required=True))
    cmd("binding-field",**bind_io,warmup=required,route=route)
    cmd("binding-train",**bind_io,resume_in_place=resume_flag,resume_checkpoint=dict(type=Path),warmup=required,field=required,
        group=dict(choices=("A","G","D","X","D-same","U","Add"),required=True),
        route=route,gate=dict(choices=("strict","valid","hybrid"),default="strict"),
        conservative=dict(action="store_true"))
    cmd("actor4-plan",source=required,python=required,out_root=required,plan_file=required,
        profile=dict(choices=("smoke","development","full"),required=True),eval_source=dict(type=Path),seed=dict(type=int,default=17))
    cmd("kernel-check")
    cmd("inspect-training",out=required)
    cmd("extract",inputs=required,archive=required,out=required,frames=frames,sh_degree=dict(type=int),depth_max=dict(type=float),alpha_min=dict(type=float,default=0.5),
        resolution=dict(type=int,required=True),field_spec=dict(type=Path),legacy_source=dict(type=Path))
    cmd("visualize",observations=required,frame=dict(type=int,required=True),out=required)
    cmd("h4a",observations=required,trial=required,out=required,radius=dict(type=float,required=True),
        bandwidth=dict(type=float,required=True),depth_atol=dict(type=float,required=True),verify_trial_copy=dict(action="store_true"))
    cmd("depth-eval",inputs=required,trial=required,archive=required,out=required,frames=frames,
        views=dict(nargs="+",required=True),depth_atol=dict(type=float,required=True))
    cmd("summary",cohort=dict(type=Path),strata=dict(type=Path),scores=dict(type=Path,nargs="+",required=True),out=required)
    a=p.parse_args(argv)
    if a.action=="preview":
        print(json.dumps(plan(load(a.spec)),indent=2));return
    if a.action in ("prepare","actor4-prepare","kubric-prepare","audit"):
        if a.action=="prepare":
            from DualRep_Dual.v2.inputs import prepare
            m=prepare(a.spec,a.source,a.out)
        elif a.action=="actor4-prepare":
            from prep import actor4
            m=actor4(a.source,a.consumer,a.out,a.frames,a.split,a.seed)
        elif a.action=="kubric-prepare":
            from prep import kubric
            m=kubric(a.trial,a.out,a.views,a.frames,1.0 if a.frame_time else a.fps,a.seed,a.random_points,frame_time=a.frame_time,random_extent=a.random_extent)
        else:
            from DualRep_Dual.v2.inputs import verify
            m=verify(a.inputs)
        print(json.dumps(dict(scene=m["spec"]["scene"],training=m["train_files"],files=len(m["files"]),normalization=m["normalization"],sha256=m["files"]["points3d.ply"])))
    elif a.action=="archive":
        from DualRep_Dual.joints.joint_trajectory import FrozenJointTrajectory
        tr=FrozenJointTrajectory(a.archive);tr.verify_integrity()
        print(json.dumps(dict(format=tr.index["format"],version=tr.index["version"],count=tr.count,frames=tr.frames,fps=tr.fps,hash=tr.index_hash,
            **{k:v for k,v in tr.index.get("metadata",{}).get("v2",{}).items() if k=="time_basis"})))
    elif a.action=="train":
        from DualRep_Dual.v2.training import execute
        execute(a.inputs,a.config,a.out,a.stage,a.mode,a.archive,a.resume,a.cache_mib,a.keep_boundary,**({"resume_in_place":True} if a.resume_in_place else {}), **({"resume_checkpoint":a.resume_checkpoint} if a.resume_checkpoint else {}))
    elif a.action=="actor4-plan":
        from actor4_plan import create
        create(a)
    elif a.action in ("motion-train","binding-warmup","binding-field","binding-train"):
        from DualRep_Dual.v2.training import execute
        required_paths=[(a.inputs/"v2_inputs.json","v2.py actor4-prepare --source RING4/data --consumer RING4/run/stage1/manifest.json --frames FRAMES --split ring4 --seed 17 --out PREP"),
                        (a.config,"choose configs/actor4_direction_dev.yaml or actor4_direction_smoke.yaml")]
        if hasattr(a,"archive"):
            required_paths.append((a.archive/"index.json","v2.py motion-train --inputs PREP/train --config CFG --group A-safe --out JOINT_RUN; --archive is JOINT_RUN/stage1/joints"))
        if hasattr(a,"warmup"):
            required_paths.append((a.warmup/"warmup.json","v2.py binding-warmup --inputs PREP/train --config CFG --archive JOINTS --warmup-step N --out W"))
        if hasattr(a,"field"):
            required_paths.append((a.field/"binding_receipt.json","v2.py binding-field --inputs PREP/train --config CFG --archive JOINTS --warmup W --out F"))
        missing=[f"{path}: {how}" for path,how in required_paths if not path.is_file()]
        if missing:
            p.error("Missing dependency (prepare manually, no automatic training):\n"+"\n".join(missing))
        if a.action=="motion-train":
            execute(a.inputs,a.config,a.out,"joints",experiment=dict(kind="motion",group=a.group,route=a.route),**({"resume_in_place":True} if a.resume_in_place else {}), **({"resume_checkpoint":a.resume_checkpoint} if a.resume_checkpoint else {}))
        elif a.action=="binding-warmup":
            execute(a.inputs,a.config,a.out,"skins",archive=a.archive,
                    experiment=dict(kind=a.action,group="A",warmup_step=a.warmup_step),**({"resume_in_place":True} if a.resume_in_place else {}), **({"resume_checkpoint":a.resume_checkpoint} if a.resume_checkpoint else {}))
        elif a.action=="binding-field":
            from DualRep_Dual.v2.intervention import collect_field
            collect_field(a.inputs,a.config,a.archive,a.warmup,a.out,a.route)
        else:
            execute(a.inputs,a.config,a.out,"skins",archive=a.archive,warmup=a.warmup,field=a.field,
                    experiment=dict(kind="binding-child",group=a.group,gate=a.gate,route=a.route,conservative=a.conservative),**({"resume_in_place":True} if a.resume_in_place else {}), **({"resume_checkpoint":a.resume_checkpoint} if a.resume_checkpoint else {}))
    elif a.action=="inspect-training":
        from DualRep_Dual.v2.resume import inspect
        print(json.dumps(inspect(a.out),ensure_ascii=False))
    elif a.action=="kernel-check":
        from DualRep_Dual.v2.observe import kernel_check
        print(json.dumps(kernel_check()))
    elif a.action=="extract":
        from DualRep_Dual.v2.observe import extract
        from DualRep_Dual.v2.field import FieldSpec
        spec=FieldSpec(**load(a.field_spec)) if a.field_spec else FieldSpec()
        m=extract(a.inputs,a.archive,a.out,a.frames,a.sh_degree,a.resolution,spec,a.legacy_source,a.depth_max,a.alpha_min)
        print(json.dumps(dict(frames=m["frames"],peak_vram=m["peak_vram"],bytes=m["bytes"])))
    elif a.action=="visualize":
        from results import visualize
        visualize(a.observations,a.frame,a.out)
    elif a.action=="h4a":
        from h4a import score
        score(a.observations,a.trial,a.out,radius=a.radius,bandwidth=a.bandwidth,depth_atol=a.depth_atol,verify_trial_copy=a.verify_trial_copy)
    elif a.action=="depth-eval":
        from depth_eval import evaluate
        evaluate(a.inputs,a.trial,a.archive,a.out,a.frames,a.views,a.depth_atol)
    elif a.action=="summary":
        from results import summarize
        summarize(a.scores,a.out,a.strata,a.cohort)


if __name__=="__main__":
    main()
