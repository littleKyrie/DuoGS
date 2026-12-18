"""Isolated V2 run: share V1 loops via private function namespaces, not process-global patches."""
import argparse
import copy
import json
import random
import sys
from pathlib import Path
from types import FunctionType

import numpy as np
from .inputs import digest,dump,load,output_path,provenance,sha,verify


def bind(fn,**dependencies):
    # Signature-protected V1 sources and imported modules stay untouched.
    cfg=dict(fn.__globals__,**dependencies)
    f=FunctionType(fn.__code__,cfg,fn.__name__,fn.__defaults__,fn.__closure__)
    f.__kwdefaults__=fn.__kwdefaults__
    return f


def environment():
    import importlib
    import torch
    modules={}
    for name in ("diff_gaussian_rasterization._C","simple_knn._C"):
        lib=Path(importlib.import_module(name).__file__)
        modules[name]=sha(lib)
    return dict(torch=str(torch.__version__),cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(),extensions=modules)


def header(kind,signature,payload):
    if payload.get("format")!="DualRep_Dual-v2-"+kind or type(payload.get("version"))is not int or payload["version"]!=2 or payload.get("v2_signature")!=signature:
        raise ValueError("V2 checkpoint version, stage or signed inputs differ")


def signed_payload(cls,kind,signature,run_root):
    class Signed(cls):
        def capture_state(self,ctx):
            payload=super().capture_state(ctx)
            payload.update(format="DualRep_Dual-v2-"+kind,version=2,v2_signature=signature,
                           v2_run_root=str(Path(run_root).resolve()))
            return payload
        def validate_header(self,payload):
            header(kind,signature,payload)
    return Signed


def load_state(path):
    import torch
    return torch.load(path,map_location="cpu",weights_only=False)


def joints_camera_info(spec,path,uid):
    """Match V1 CameraInfo + loadCam recipe; both training and extraction share this."""
    from PIL import Image
    from scene.dataset_readers import CameraInfo
    from utils.graphics_utils import focal2fov
    with Image.open(path) as image:
        if image.mode!="RGB" or image.size!=(spec.width,spec.height):
            raise ValueError("Expected prepared RGB with calibrated size")
        pixels=image.copy()
    return CameraInfo(uid=uid,R=spec.w2c[:3,:3].T,T=spec.w2c[:3,3],
        FovY=focal2fov(spec.fy,spec.height),FovX=focal2fov(spec.fx,spec.width),image=pixels,
        image_path=str(path),image_name=Path(spec.name).stem,width=spec.width,height=spec.height)


def stage1(config,m,run,signature,mode,resume,keep_boundary=None,experiment=None):
    import torch
    from arguments import ModelParams,OptimizationParams,PipelineParams,LossParamsS1
    from DualRep_Dual.joints import training_loop as base
    from DualRep_Dual.joints.trainer import build_joint_training_command
    from DualRep_Dual.training_resume.joint_resume import JointTrainingResume,validate_completed
    from DualRep_Dual.joints.joint_archive import build_joint_archive
    from DualRep_Dual.v2.graph import graph_type
    # Use V1's protected CLI construction without inheriting its white-only flag.
    temp=copy.deepcopy(config)
    temp.data.white_background=True
    ply=Path(config.data.source_path)/"points3d.ply"
    cmd=build_joint_training_command(temp,run,ply)
    if config.joints.extra_args:
        raise ValueError("V2 controls the joints argument surface; extra_args must be empty")
    p=argparse.ArgumentParser(allow_abbrev=False)
    lp,op,pp,loss=ModelParams(p),OptimizationParams(p),PipelineParams(p),LossParamsS1(p)
    for key in ("frame_st","frame_ed","frame_step","subseq_iters","training_mode"):
        p.add_argument("--"+key,type=int,required=True)
    for key in ("ply_path","motion_folder"):
        p.add_argument("--"+key,required=True)
    args=p.parse_args(cmd[cmd.index("--")+1:])
    args.white_background=config.data.white_background
    args.debug_from=-1;args.quiet=False;args.parallel_load=False;args.test_iterations=[]
    run_dir=run/"stage1"
    run_dir.mkdir()
    (run_dir/"track").mkdir()
    observed_sh={}
    motion=None
    if experiment:
        from .motion_runtime import MotionRuntime
        motion=MotionRuntime(experiment["group"],experiment["route"],run,m,config)
    class Recovery(signed_payload(JointTrainingResume,"joints",signature,run)):
        def begin_frame(self,model,scene,opt,pipe,graph,warp,frame):
            saved=super().begin_frame(model,scene,opt,pipe,graph,warp,frame)
            if motion is not None:
                if frame==motion.frames[0]:
                    from .motion_controls import prefix_state
                    motion.prefix_states["initial"]=prefix_state(model,graph,warp,scene,pipe)
                motion.probe(model,scene,saved[0],opt.iterations,frame,pipe=pipe)
            return saved

        def after_iteration(self,model,scene,opt,pipe,graph,warp,frame,iteration,stack,ema):
            if motion is not None:
                motion.probe(model,scene,iteration,opt.iterations,frame,pipe=pipe)
            return super().after_iteration(model,scene,opt,pipe,graph,warp,frame,iteration,stack,ema)

        def complete_frame(self,model,scene,opt,pipe,graph,warp,frame):
            # Native ARAP has already captured its targets. Change only the
            # inherited displacement, before serializing the completed frame.
            if motion is not None:
                motion.complete(model,scene,graph,warp,frame,pipe=pipe)
            return super().complete_frame(model,scene,opt,pipe,graph,warp,frame)

        def _save(self,model,scene,opt,pipe,graph,warp,frame,iteration,stack,ema,phase):
            super()._save(model,scene,opt,pipe,graph,warp,frame,iteration,stack,ema,phase)
            if phase=="frame_complete":
                observed_sh[str(frame)]=dict(active=int(model.active_sh_degree),iteration=int(iteration))
            if keep_boundary==f"{frame}:{iteration}:{phase}":
                import shutil
                shutil.copyfile(self.directory/"latest.pt",self.directory/"retained.pt")
    ck=Recovery(args,run_dir/"checkpoints",config.joints.checkpoint_every)
    if resume:
        saved=load_state(resume)
        header("joints",signature,saved)
        validate_completed(saved,args.motion_folder,copy_prefix=True)
        ck.validate_state(saved,args)
        ck.payload,ck.completed=saved,list(saved["completed"])
    from scene import Scene
    from DualRep_Dual.utils.io import read_gaussian_ply
    expected=sorted(Path(x).stem for x in m["train_files"])
    actual=[]
    from scene.dataset_readers import SceneInfo,fetchPly,getNerfppNorm
    from DualRep_Dual.utils.data import StreamingDataset
    dsinfo=StreamingDataset(config.data)
    def audited_scene_info(path,white_background,eval,load_frame_id,ply_path,no_image=False):
        if eval or no_image or Path(ply_path).resolve()!=ply.resolve():
            raise ValueError("Unexpected A-safe Scene input")
        cams=[]
        for i,name in enumerate(dsinfo.train_names):
            cams.append(joints_camera_info(dsinfo.by_name[name],Path(path)/str(load_frame_id)/name,i))
        return SceneInfo(point_cloud=fetchPly(str(ply)),train_cameras=cams,test_cameras=[],
                         nerf_normalization=getNerfppNorm(cams),ply_path=str(ply))
    scene_init=bind(Scene.__init__,sceneLoadTypeCallbacks={"Blender":audited_scene_info})
    class CheckedScene(Scene):
        def __init__(self,ds,model,**kw):
            f=kw["load_frame_id"]
            prior=next((c for c in ck.completed if c["frame"]==f-args.frame_step),None)
            prev=Path(args.motion_folder)/"ckt"/f"point_cloud_{f-args.frame_step}.ply"
            if f!=args.frame_st and (not prior or sha(prev)!=prior["sha256"]):
                raise ValueError("Invalid previous tracked PLY before Scene inheritance")
            scene_init(self,ds,model,**kw)
            names=sorted(c.image_name for c in self.getTrainCameras())
            if names!=expected or self.getTestCameras() or not np.isclose(self.cameras_extent,m["normalization"]["radius"],rtol=1e-5,atol=1e-7) or sha(Path(ds.model_path)/"input.ply")!=sha(ply):
                raise ValueError("Actual Scene camera/normalization/initialization contract mismatch")
            if f!=args.frame_st:
                frame=read_gaussian_ply(prev)
                want=frame.xyz.to(model.get_xyz.device)+kw["warpDQB"].xyz_velocity
                if not torch.equal(model.get_xyz,want):
                    raise ValueError("Scene fallback/reordered or double-applied inherited displacement")
            actual.append(dict(frame=f,cameras=names,extent=self.cameras_extent))
    from utils.general_utils import safe_state
    safe_state(False)
    # safe_state resets to 0; override before any camera shuffling.
    seed=m["streams"]["joints"]
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    graph=graph_type()() if mode=="A-safe" else base.node_graph()
    warp=base.Warpper(args.frame_st,args.frame_ed,args.frame_step)
    ck.restore_context(graph,warp,"cuda")
    train=bind(base.train_joint_frame,Scene=CheckedScene)
    for frame in config.data.frames:
        if ck.skip_frame(frame):
            continue
        args.model_path=args.motion_folder
        train(lp.extract(args),op.extract(args),pp.extract(args),loss.extract(args),[],-1,
              frame==args.frame_st,frame,args=args,joint_graph=graph,warpDQB=warp,joint_checkpoint=ck)
    manifest=dict(args=vars(args),seed=seed,scene=actual,graph=mode,spec=digest(m),per_frame_sh=observed_sh,
                  empty_rows=getattr(graph,"empty_rows",None),v1_underflow=getattr(graph,"v1_underflow",None))
    if experiment:
        from .motion_controls import control_manifest
        manifest["experiment"]=experiment
        manifest["motion_controls"]=control_manifest(motion.path,motion.frames,motion.prefix_states)
    if "time_basis" in m["spec"]:
        manifest["time_basis"]=m["spec"]["time_basis"]
    dump(run_dir/"manifest.json",manifest)
    build_joint_archive(run_dir/"track"/"ckt",run_dir/"joints",config.data.frames,config.data.fps,
                        config.joints.graph_k,metadata={"v2":manifest,"input":digest(m)})


def stage2(config,m,run,signature,archive,budget,resume,experiment=None,parents=None):
    from DualRep_Dual.skins import trainer
    from DualRep_Dual.training_resume import skin_resume
    from DualRep_Dual.v2.trajectory import CachedTrajectory
    from DualRep_Dual.utils.data import StreamingDataset
    traj=CachedTrajectory(archive,budget,config.skins.keyframe_stride)
    if traj.index.get("metadata",{}).get("input")!=digest(m):
        raise ValueError("M0 Skins training requires a Joints archive bound to these inputs")
    class Dataset(StreamingDataset):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            if self.train_names!=m["train_files"] or self.eval_names:
                raise ValueError("Skins consumed a different train/eval split")
    # V1 saves standard Python RNG in its state. Isolate optional operators in other streams;
    # only camera draws use Python global RNG inside this dedicated stage process.
    def init_rng(_seed):
        trainer.seed_rng(m["streams"]["skins_seed"])
        random.seed(m["streams"]["skins_camera"])
    Signed=signed_payload(skin_resume.SkinTrainingResume,"skins",signature,run)
    def read_v2(path):
        val=load_state(path)
        header("skins",signature,val)
        return None,val
    class Recovery(Signed):
        _load=bind(skin_resume.SkinTrainingResume._load,read_resume=read_v2)
    if experiment:
        from .intervention import skins_dispatch
        return skins_dispatch(config,m,run,signature,archive,traj,Dataset,init_rng,Recovery,experiment,parents)
    train=bind(trainer.train_skins,StreamingDataset=Dataset,SkinTrainingResume=Recovery,seed_rng=init_rng)
    train(config,traj,run,resume_checkpoint=resume,record_vram=True)
    dump(run/"cache.json",dict(hits=traj.cache.hits,disk_reads=traj.cache.reads,peak_frame_bytes=traj.cache.peak,
                               verified_read_seconds=traj.cache.read_seconds))


def config_chain(path):
    import yaml
    files=[]
    while path:
        path=Path(path).resolve(strict=True)
        if path in files:raise ValueError("Configuration inheritance cycle")
        files.append(path)
        values=yaml.safe_load(path.read_text(encoding="utf8")) or {}
        if not isinstance(values,dict):raise ValueError("Configuration must be a mapping")
        path=path.parent/values["extends"] if values.get("extends") else None
    return files


def execute(root,cfg_path,out,stage,mode="A-safe",archive=None,resume=None,cache_mib=256,keep_boundary=None,*,experiment=None,warmup=None,field=None):
    from DualRep_Dual.utils.config import load_config
    import torch
    if stage not in ("joints","skins") or mode not in ("A","A-safe") or type(cache_mib)is not int or cache_mib<=0:
        raise ValueError("Invalid V2 stage/mode/cache")
    if keep_boundary and (stage!="joints" or not __import__("re").fullmatch(r"\d+:\d+:(in_frame|frame_complete)",keep_boundary)):
        raise ValueError("Use FRAME:ITER:in_frame or FRAME:ITER:frame_complete for Joints only")
    if stage=="skins" and not archive or stage=="joints" and archive:
        raise ValueError("Provide --archive for skins only")
    extra_protection=()
    if experiment:
        from .actor4_contract import protected_paths, verified
        extra_protection=protected_paths(root)
        out=output_path(out,root,*extra_protection)
        m=verified(root)
        if protected_paths(root,m)!=extra_protection:
            raise ValueError("Actor4 protected roots changed during verification")
    else:
        m=verify(root)
    s=m["spec"];frames=s["frames"];step=(frames[1]-frames[0] if len(frames)>1 else 1)
    if stage=="skins" and s.get("time_basis")=="original_frame_index":
        raise ValueError("Frame-index cadence is enabled only for position-only Joints experiments")
    if m["normalization"]["radius"]<=0:
        raise ValueError("Training requires a nondegenerate train camera normalization radius")
    overrides=dict(data=dict(source_path=str(Path(root).resolve()),format="transforms",frame_st=frames[0],
        frame_step=step,frame_ed=frames[-1]+step,fps=s["fps"],white_background=s["background"]=="white",
        eval=False,ply_path=str(Path(root).resolve()/"points3d.ply"),allow_random_init=False))
    config_files=config_chain(cfg_path)
    config=load_config(cfg_path,overrides)
    if config.train.relocation or config.train.losses["perceptual"] or config.joints.extra_args:
        raise ValueError("Only M0/M1; no relocation, perceptual changes or unmanaged CLI options")
    config.memory.mapping_cache_frames=max(2,config.memory.mapping_cache_frames)
    if config.train.device not in ("cuda","cuda:0"):
        raise ValueError("V2 GPU entry currently supports cuda:0 only")
    if experiment:
        from .intervention import validate
        validate(experiment,stage,mode,s,config,resume,keep_boundary)
    protected=[root,*extra_protection,*config_files,archive,resume,warmup,field]
    out=output_path(out,*protected)
    torch.cuda.set_device(0)
    if archive:
        meta=load(Path(archive)/"index.json").get("metadata",{}).get("v2",{})
        if meta.get("graph")!=mode:
            raise ValueError("Skins mode must match the actual archive's Joints graph mode")
    requested_seed=config.train.seed
    if stage=="skins":
        config.train.seed=m["streams"]["skins_seed"]
    signed=dict(stage=stage,mode=mode,pixel_recipe=("Joints: original loadCam, round/PIL resize" if stage=="joints"
                else "Skins: original StreamingDataset, floor/LANCZOS resize"),baseline_kind='A-staged' if mode=='A' else 'A-safe',inputs=digest(m),config=config.state(),configuration_files={str(p):sha(p) for p in config_files},streams=m["streams"],code=provenance(),
                env=environment(),cache_mib=cache_mib,archive=sha(Path(archive)/"index.json") if archive else None)
    if stage=="skins":
        signed["seed_record"]=dict(requested_train_seed=requested_seed,effective_train_seed=config.train.seed,
                                   camera_sampler_seed=m["streams"]["skins_camera"])
    parents=None
    if experiment:
        from .intervention import branch_parents
        signed["experiment"],parents=branch_parents(experiment,signed,warmup,field,archive)
    sig=digest(signed)
    if resume:
        payload=load_state(resume);header(stage,sig,payload)
        origin=Path(payload["v2_run_root"]).resolve(strict=True)
        origin_record=load(origin/"run.json")
        origin_sig=origin_record.pop("signature")
        if origin_sig!=sig or digest(origin_record)!=sig:
            raise ValueError("Resume source run is missing or has inconsistent provenance")
        if stage=="joints":
            track=Path(payload["motion_folder"]).resolve(strict=True)
            if track!=(origin/"stage1"/"track").resolve(strict=True):
                raise ValueError("Joint resume track does not match the protected source run")
        out=output_path(out,origin)
    out.mkdir(parents=True,exist_ok=False)
    dump(out/"run.json",dict(signature=sig,**signed))
    if stage=="joints":
        stage1(config,m,out,sig,mode,resume,keep_boundary,signed.get("experiment"))
        if keep_boundary and not (out/'stage1/checkpoints/retained.pt').is_file():
            raise ValueError('Requested boundary did not occur at a saved checkpoint')
    else:
        stage2(config,m,out,sig,archive,cache_mib*1024**2,resume,signed.get("experiment"),parents)
