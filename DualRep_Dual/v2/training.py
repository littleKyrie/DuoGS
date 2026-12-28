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
from . import resume as inplace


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


def numeric_environment():
    import ctypes
    import importlib
    import importlib.metadata
    import os
    import torch
    from utils import loss_utils
    lib=ctypes.WinDLL("nvcuda.dll") if os.name=="nt" else ctypes.CDLL("libcuda.so.1")
    driver=ctypes.c_int()
    if lib.cuDriverGetVersion(ctypes.byref(driver))!=0:
        raise RuntimeError("Cannot identify CUDA driver API version")
    devices=[dict(name=torch.cuda.get_device_name(i),capability=list(torch.cuda.get_device_capability(i)))
             for i in range(torch.cuda.device_count())]
    if loss_utils.USE_FUSED_SSIM:
        extension=Path(importlib.import_module("fused_ssim_cuda").__file__)
        ssim_ext=sha(extension)
    else:
        ssim_ext=None
    return dict(driver_api=driver.value,devices=devices,cudnn=torch.backends.cudnn.version(),
        cudnn_enabled=torch.backends.cudnn.enabled,cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,cudnn_tf32=torch.backends.cudnn.allow_tf32,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,deterministic=torch.are_deterministic_algorithms_enabled(),
        float32_precision=torch.get_float32_matmul_precision(),cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        ssim="fused" if loss_utils.USE_FUSED_SSIM else "torch",ssim_extension=ssim_ext,
        packages={k:importlib.metadata.version(k) for k in ("numpy","Pillow","scikit-learn","scipy","PyYAML")})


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

        def save(self,path,ctx):
            path=Path(path)
            for dest in (path,path.with_suffix(path.suffix+".tmp")):
                inplace.owned(run_root,dest.relative_to(run_root))
            payload=self.capture_state(ctx)
            self.validate_header(payload)
            inplace.atom_checkpoint(path,plain_scalars(payload))
    return Signed


def plain_scalars(value):
    # Legacy Gaussian capture stores NumPy scalars (e.g. spatial_lr_scale).
    # Preserve their numerical values without serializing NumPy constructors.
    if isinstance(value,np.generic):
        return value.item()
    if isinstance(value,dict):
        return {plain_scalars(k):plain_scalars(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):
        return type(value)(plain_scalars(v) for v in value)
    return value


def load_state(path):
    import torch
    # Compatibility with old V2 locally generated Joint checkpoints that
    # serialize primitive NumPy numbers; no unrestricted pickle fallback.
    scalar_types=[np.float64,np.float32,np.int64,np.int32,np.bool_]
    if not hasattr(torch.serialization,"safe_globals"):
        # Older Torch can still read the new protocol's primitive/tensor-only
        # snapshots. Never fall back to arbitrary pickle for a historical one.
        return torch.load(path,map_location="cpu",weights_only=True)
    safe=[np.core.multiarray.scalar,np.dtype,*{type(np.dtype(v)) for v in scalar_types}]
    with torch.serialization.safe_globals(safe):
        return torch.load(path,map_location="cpu",weights_only=True)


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


def stage1(config,m,run,signature,mode,resume,keep_boundary=None,experiment=None, same_run=False):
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
    run_dir.mkdir(exist_ok=same_run)
    (run_dir/"track").mkdir(exist_ok=same_run)
    observed_sh={}
    actual=[]
    motion=None
    if experiment:
        from .motion_runtime import MotionRuntime
        motion=MotionRuntime(experiment["group"],experiment["route"],run,m,config,resume=same_run)
    class Recovery(signed_payload(JointTrainingResume,"joints",signature,run)):
        def begin_frame(self,model,scene,opt,pipe,graph,warp,frame):
            if (self.payload is not None and self.payload["phase"]=="in_frame"
                    and frame==self.payload["frame"]):
                return super().begin_frame(model,scene,opt,pipe,graph,warp,frame)
            self.payload=None
            if motion is not None:
                if frame==motion.frames[0]:
                    from .motion_controls import prefix_state
                    motion.prefix_states["initial"]=prefix_state(model,graph,warp,scene,pipe)
                motion.probe(model,scene,0,opt.iterations,frame,pipe=pipe)
            self._save(model,scene,opt,pipe,graph,warp,frame,0,None,0.0,"in_frame")
            return 0,None,0.0

        def capture_state(self,ctx):
            payload=super().capture_state(ctx)
            payload["stage1_state"]=dict(scene=list(actual),per_frame_sh=dict(observed_sh),
                                         motion=motion.capture() if motion is not None else None)
            names=[r["frame"] for r in payload["completed"]]
            files=inplace.sidecars(run,names,motion.has_kernel_gate) if motion is not None else {}
            payload["resume_state"]=inplace.recovery_payload(run,inplace.MOTION_LOGS if motion else (),files)
            return payload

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
            if phase=="frame_complete":
                observed_sh[str(frame)]=dict(active=int(model.active_sh_degree),iteration=int(iteration))
            inplace.backup_joint_checkpoint(self.directory)
            super()._save(model,scene,opt,pipe,graph,warp,frame,iteration,stack,ema,phase)
            if keep_boundary==f"{frame}:{iteration}:{phase}":
                import shutil
                shutil.copyfile(self.directory/"latest.pt",self.directory/"retained.pt")
    ck=Recovery(args,run_dir/"checkpoints",config.joints.checkpoint_every)
    if resume:
        saved=load_state(resume)
        header("joints",signature,saved)
        validate_completed(saved,args.motion_folder,copy_prefix=not same_run)
        ck.validate_state(saved,args)
        state=saved.get("stage1_state")
        if same_run:
            inplace.verify_identity(run,saved,signature)
            if state is None or bool(state["motion"]) != bool(motion):
                raise ValueError("Checkpoint lacks the corresponding Joints/Motion runtime state")
            complete=[r["frame"] for r in saved["completed"]]
            want_scene=complete+([saved["frame"]] if saved["phase"]=="in_frame" else [])
            if ([q["frame"] for q in state["scene"]]!=want_scene or
                    set(state["per_frame_sh"])!={str(f) for f in complete}):
                raise ValueError("Joints metadata prefix inconsistent with progress")
            tails=[]
            expected=[]
            if motion:
                motion.restore(state["motion"],saved)
                expected=[f"motion/frame_{f}.json" for f in complete]
                if motion.has_kernel_gate:
                    expected.append("motion/kernel_gate.json")
                tails += ["motion/kernel_gate.json"] if not motion.has_kernel_gate else []
                if saved["phase"]=="in_frame":
                    tails.append(f"motion/frame_{saved['frame']}.json")
                allowed={*expected,*tails,"motion/curve.jsonl"}
                for p in motion.path.iterdir():
                    if p.relative_to(run).as_posix() not in allowed:
                        raise ValueError("Unknown Motion output outside checkpoint prefix: "+str(p))
            if saved["phase"]=="in_frame":
                tails.append(f"stage1/track/ckt/point_cloud_{saved['frame']}.ply")
            inplace.reconcile(run,saved["resume_state"],inplace.MOTION_LOGS if motion else (),
                              expected_files=expected,allowed_tail_files=tails)
        if state is not None:
            actual.extend(state["scene"])
            observed_sh.update(state["per_frame_sh"])
        ck.payload,ck.completed=saved,list(saved["completed"])
    from scene import Scene
    from DualRep_Dual.utils.io import read_gaussian_ply
    expected=sorted(Path(x).stem for x in m["train_files"])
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
            current=dict(frame=f,cameras=names,extent=self.cameras_extent)
            recorded=next((q for q in actual if q["frame"]==f),None)
            if recorded is None:
                actual.append(current)
            elif current!=recorded:
                raise ValueError("Scene metadata differs from committed frame")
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
    args.model_path=args.motion_folder
    manifest=dict(args=vars(args),seed=seed,scene=actual,graph=mode,spec=digest(m),per_frame_sh=observed_sh,
                  empty_rows=getattr(graph,"empty_rows",None),v1_underflow=getattr(graph,"v1_underflow",None))
    if experiment:
        from .motion_controls import control_manifest
        manifest["experiment"]=experiment
        manifest["motion_controls"]=control_manifest(motion.path,motion.frames,motion.prefix_states)
    if "time_basis" in m["spec"]:
        manifest["time_basis"]=m["spec"]["time_basis"]
    manifest_path=run_dir/"manifest.json"
    if same_run and manifest_path.is_file():
        if load(manifest_path)!=json.loads(json.dumps(manifest)):
            raise ValueError("Existing finalized Joints manifest differs from checkpoint state")
    else:
        inplace.atom_json(manifest_path,manifest)
    build_joint_archive(run_dir/"track"/"ckt",run_dir/"joints",config.data.frames,config.data.fps,
                        config.joints.graph_k,metadata={"v2":manifest,"input":digest(m)},
                        existing_archive_policy="reuse_or_rebuild" if same_run else "error")
    if load(run_dir/"joints"/"index.json").get("metadata")!={"v2":load(manifest_path),"input":digest(m)}:
        raise ValueError("Final archive metadata differs from committed manifest")


def stage2(config,m,run,signature,archive,budget,resume,experiment=None,parents=None,same_run=False):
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
    skin_logs=inplace.SKIN_LOGS if experiment and experiment["kind"]=="binding-child" else inplace.SKIN_LOGS[:1]
    class Recovery(Signed):
        _load=bind(skin_resume.SkinTrainingResume._load,read_resume=read_v2)

        def capture_state(self,ctx):
            payload=super().capture_state(ctx)
            payload["resume_state"]=inplace.recovery_payload(run,skin_logs)
            payload["trajectory_cache_stats"]={k:getattr(traj.cache,k) for k in ("hits","reads","peak","read_seconds")}
            return payload
    if same_run:
        if resume is not None:
            saved=load_state(resume)
            header("skins",signature,saved)
            inplace.verify_identity(run,saved,signature)
            # Validate model state and schedule before modifying any log.
            Recovery().validate_state(saved,skin_resume.SkinLoadContext(traj,config,True))
            step=saved["step"]
            expected_name=f"step_{step:06d}.pt" if step else "init_skins.pt"
            if resume.name!=expected_name:
                raise ValueError("Checkpoint name and signed Skins step disagree")
            journal=saved["resume_state"]
            counters=saved.get("trajectory_cache_stats",{})
            if counters:
                for k in ("hits","reads","peak","read_seconds"):
                    v=counters[k]
                    if not isinstance(v,(int,float)) or v<0 or not np.isfinite(v):
                        raise ValueError("Invalid committed cache counter")
                    if k=="peak":
                        traj.cache.peak=max(traj.cache.peak,v)
                    else:
                        setattr(traj.cache,k,getattr(traj.cache,k)+v)
            del saved
        elif experiment and experiment["kind"]=="binding-child":
            journal=dict(format=inplace.PROTOCOL,logs={n:dict(bytes=0,sha256=inplace.fp(b"")) for n in skin_logs},files={})
        else:
            raise ValueError("No committed Skins recovery state")
        inplace.reconcile(run,journal,skin_logs)
    if experiment:
        from .intervention import skins_dispatch
        return skins_dispatch(config,m,run,signature,archive,traj,Dataset,init_rng,Recovery,experiment,parents,resume=resume,same_run=same_run)
    train=bind(trainer.train_skins,StreamingDataset=Dataset,SkinTrainingResume=Recovery,seed_rng=init_rng)
    train(config,traj,run,resume_checkpoint=resume,record_vram=True)
    if not (same_run and (run/"cache.json").is_file()):
        inplace.atom_json(run/"cache.json",dict(hits=traj.cache.hits,disk_reads=traj.cache.reads,peak_frame_bytes=traj.cache.peak,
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


def execute(root,cfg_path,out,stage,mode="A-safe",archive=None,resume=None,cache_mib=256,keep_boundary=None,*,experiment=None,warmup=None,field=None,resume_in_place=False,resume_checkpoint=None):
    from DualRep_Dual.utils.config import load_config
    import torch
    if stage not in ("joints","skins") or mode not in ("A","A-safe") or type(cache_mib)is not int or cache_mib<=0:
        raise ValueError("Invalid V2 stage/mode/cache")
    if resume_checkpoint is not None and not resume_in_place:
        raise ValueError("Explicit recovery checkpoint requires --resume-in-place")
    if resume_in_place and (resume is not None or keep_boundary is not None):
        raise ValueError("In-place resume selects its own latest checkpoint; no legacy --resume or --keep-boundary")
    if keep_boundary and (stage!="joints" or not __import__("re").fullmatch(r"\d+:\d+:(in_frame|frame_complete)",keep_boundary)):
        raise ValueError("Use FRAME:ITER:in_frame or FRAME:ITER:frame_complete for Joints only")
    if stage=="skins" and not archive or stage=="joints" and archive:
        raise ValueError("Provide --archive for skins only")
    extra_protection=()
    if experiment:
        from .actor4_contract import protected_paths, verified
        extra_protection=protected_paths(root)
        out= (inplace.existing_root(out,(root,*extra_protection)) if resume_in_place else
              output_path(out,root,*extra_protection))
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
    out=inplace.existing_root(out,protected) if resume_in_place else output_path(out,*protected)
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
    if resume is None or load_state(resume).get("resume_state",{}).get("format")==inplace.PROTOCOL:
        signed["recovery_protocol"]=inplace.PROTOCOL
        signed["numeric_environment"]=numeric_environment()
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
    if not resume_in_place:
        out.mkdir(parents=True,exist_ok=False)
    with inplace.lock(out):
        if resume_in_place:
            inplace.validate_tree(out)
            origin_record=load(out/"run.json")
            original_sig=origin_record.pop("signature")
            if digest(origin_record)!=original_sig or origin_record.get("recovery_protocol")!=inplace.PROTOCOL:
                raise ValueError("In-place resume requires valid original run signature and recovery protocol")
            inplace.check_recipe(origin_record,signed)
            current=signed
            signed,sig=origin_record,original_sig
            # The original run and checkpoint signature remain unchanged.
            # Benign code/HEAD/path changes remain separately traceable.
            inplace.record_recipe_delta(out,origin_record,current,sig)
            if (out/"training_complete.json").exists():
                state=inplace.inspect(out)
                if state["state"]!="complete":
                    raise ValueError("Completion marker is invalid: "+str(state))
                return
            kind=(experiment or {}).get("kind")
            if resume_checkpoint is not None:
                resume=inplace.explicit_checkpoint(out,stage,kind,config.train.warmup_steps,sig,resume_checkpoint)
            else:
                try:
                    resume=inplace.latest(out,stage,kind,config.train.warmup_steps)
                    if resume is not None:
                        inplace._validate_checkpoint(out,resume,sig,stage,kind)
                except Exception as exc:
                    previous=inplace.previous_valid(out,signed,sig,stage,kind,config.train.warmup_steps)
                    raise ValueError(f"Newest commit cannot be recovered: {exc}. Explicit fallback candidate: {previous}") from exc
            if resume is not None:
                inplace._validate_checkpoint(out,resume,sig,stage,kind)
            # A child without a committed checkpoint restarts from its verified,
            # immutable warmup. A historical output without the protocol never does.
        else:
            inplace.atom_json(out/"run.json",dict(signature=sig,**signed))
        if stage=="joints":
            stage1(config,m,out,sig,mode,resume,keep_boundary,signed.get("experiment"),same_run=resume_in_place)
            if keep_boundary and not (out/'stage1/checkpoints/retained.pt').is_file():
                raise ValueError('Requested boundary did not occur at a saved checkpoint')
        else:
            stage2(config,m,out,sig,archive,cache_mib*1024**2,resume,signed.get("experiment"),parents,
                   same_run=resume_in_place)
        if signed.get("recovery_protocol")==inplace.PROTOCOL:
            inplace.seal(out,stage,(experiment or {}).get("kind"),config.train.warmup_steps,sig)
