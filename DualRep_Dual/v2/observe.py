"""No-grad, standalone CUDA observation from frozen Joints, never a training callback."""
import math
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .field import FieldSpec,field
from .inputs import digest,dump,load,output_path,provenance,sha,verify


def view(frame,degree):
    from DualRep_Dual.skins.render_adapter import GaussianView
    if not 0<=degree<=round(frame.features.shape[1]**.5)-1:
        raise ValueError("Specify the actual active SH degree of the frozen snapshot")
    spatial=SimpleNamespace(xyz=frame.xyz.cuda(),rotations=frame.rotations.cuda(),scales=frame.log_scales.exp().cuda())
    return GaussianView(spatial,frame.opacity_logits.sigmoid().cuda(),frame.features.cuda(),degree)


def pipe(separate):
    return SimpleNamespace(compute_cov3D_python=False,convert_SHs_python=False,separate_sh=separate,debug=False)


def kernel_check():
    """Independent colored silhouettes: integrate each point's color channel to recover C_i."""
    import torch
    from scene.cameras import Camera
    from gaussian_renderer import render
    from DualRep_Dual.skins.render_adapter import GaussianView
    with torch.no_grad():
        cam=Camera(0,np.eye(3),np.zeros(3),1.,1.,torch.zeros(3,32,32),None,"check",0,data_device="cpu")
        bg=torch.zeros(3,device="cuda")
        xyz=torch.tensor([[0.,0.,2.],[0.,0.,2.08],[0.,0.,-2.]],device="cuda")
        points=SimpleNamespace(xyz=xyz,rotations=torch.tensor([[1.,0.,0.,0.]],device="cuda").repeat(3,1),
                               scales=torch.full_like(xyz,.12))
        alpha=torch.tensor([[.9],[.9],[.9]],device="cuda")
        g=GaussianView(points,alpha,torch.zeros(3,1,3,device="cuda"),0)
        weights=torch.ones(32,32,device="cuda")
        colors=torch.eye(3,device="cuda")
        def draw(clear):
            return render(cam,g,pipe(False),clear,override_color=colors,pixel_weights=weights)
        black=draw(bg);white=draw(bg+1)
        C=black["accum_blend"].reshape(-1)
        expected=black["render"].sum((1,2))
        if C.shape!=(3,) or not torch.allclose(C,expected,rtol=3e-5,atol=3e-5) or not (C[0]>C[1]>0 and C[2]==0):
            raise RuntimeError(f"CUDA contribution validation failed: {C} vs {expected}")
        coverage=black["render"].sum(0)
        if not torch.allclose(white["render"]-black["render"],(1-coverage)[None].expand(3,-1,-1),atol=2e-5,rtol=2e-5):
            raise RuntimeError("Black/white transmittance check failed")
        alpha[0]=0
        solo=draw(bg)["accum_blend"].reshape(-1)
        if not (solo[1]>C[1] and solo[0]==0):
            raise RuntimeError("Occlusion/single point check failed")
        return dict(contribution=C.tolist(),isolated=solo.tolist(),integrated=expected.tolist())


def local_errors(image,target,xyz,cam,spec,w,h,ref_size):
    """Pixel index 0 is the first center; match renderer ndc2Pix and centered intrinsics."""
    import torch
    import torch.nn.functional as F
    rgb=image.to(torch.float32)
    if rgb.shape!=target.shape or not torch.isfinite(rgb).all() or not torch.isfinite(target).all():
        raise ValueError("Nonfinite render / target or resolution mismatch")
    if (target<0).any() or (target>1).any():
        raise ValueError("Target outside [0,1]")
    # Compare display-range RGB; preserve clipping counts as a diagnostic, never clip geometry.
    error=(rgb.clamp(0,1)-target).abs().mean(0)
    camxyz=xyz@spec.w2c[:3,:3].T+spec.w2c[:3,3]
    z=camxyz[:,2]
    good=z>0
    uv=np.zeros((len(z),2))
    uv[good,0]=spec.fx*(w/spec.width)*camxyz[good,0]/z[good]+(w-1)/2
    uv[good,1]=spec.fy*(h/spec.height)*camxyz[good,1]/z[good]+(h-1)/2
    good &= np.isfinite(uv).all(1) & (uv[:,0]>=-.5)&(uv[:,0]<w-.5)&(uv[:,1]>=-.5)&(uv[:,1]<h-.5)
    ix=np.floor(uv[good]+.5).astype(int)
    rx=max(0,int(round(2*w/ref_size[0])));ry=max(0,int(round(2*h/ref_size[1])))
    summed=F.pad(error.cumsum(0,dtype=torch.float64).cumsum(1),(1,0,1,0))
    x0=np.maximum(ix[:,0]-rx,0);x1=np.minimum(ix[:,0]+rx+1,w)
    y0=np.maximum(ix[:,1]-ry,0);y1=np.minimum(ix[:,1]+ry+1,h)
    clipped=(x1-x0<2*rx+1)|(y1-y0<2*ry+1)
    arr=np.full(len(z),np.nan)
    arr[good]=((summed[y1,x1]-summed[y0,x1]-summed[y1,x0]+summed[y0,x0]).cpu().numpy()/((x1-x0)*(y1-y0)))
    arr[good]=np.clip(arr[good],0,1)
    edge=np.zeros(len(z),bool);edge[good]=clipped
    lum=target.mean(0)
    grad=torch.zeros_like(lum)
    grad[:,1:]+=(lum[:,1:]-lum[:,:-1]).abs()
    grad[1:]+=(lum[1:]-lum[:-1]).abs()
    gs=F.pad(grad.cumsum(0,dtype=torch.float64).cumsum(1),(1,0,1,0))
    texture=np.full(len(z),np.nan)
    texture[good]=((gs[y1,x1]-gs[y0,x1]-gs[y1,x0]+gs[y0,x0]).cpu().numpy()/((x1-x0)*(y1-y0)))
    return arr,good,edge,z,(rgb<0).sum().item()+(rgb>1).sum().item(),texture,uv


def sampled_depth(cam,g,uv,z,valid,depth_max,alpha_min):
    """Bilinearly sample premultiplied z and alpha separately; never treat absent depth as zero."""
    import torch
    from torch.nn.functional import grid_sample
    from gaussian_renderer import render
    w,h=cam.image_width,cam.image_height
    limit=depth_max if depth_max is not None else max(1.,float(np.max(z))*1.01)
    if not np.isfinite(limit) or limit<=0 or not np.isfinite(alpha_min) or not 0<alpha_min<=1:
        raise ValueError("Invalid optical depth limit or alpha cutoff")
    cz=torch.as_tensor(z,device="cuda",dtype=torch.float32)
    color=torch.stack((cz.clamp(0,limit)/limit,torch.ones_like(cz),torch.zeros_like(cz)),1)
    im=render(cam,g,pipe(False),torch.zeros(3,device="cuda"),override_color=color)["render"]
    if not torch.isfinite(im).all():raise ValueError("Nonfinite premultiplied depth")
    grid=(torch.as_tensor(uv,device="cuda",dtype=im.dtype)+.5)*im.new_tensor([2/w,2/h])-1
    ch=grid_sample(im[:2][None],grid[None,None],mode="bilinear",padding_mode="zeros",align_corners=False)[0,:,0].cpu().numpy()
    alpha=ch[1];ad=ch[0]*limit;mask=valid & (alpha>=alpha_min)
    dep=np.divide(ad,alpha,out=np.full_like(alpha,np.nan),where=mask)
    return ad,alpha,dep,mask,z>limit,limit


def active_degree(index,f):
    meta=index["metadata"]; rec=meta.get("v2",{}).get("per_frame_sh",{}).get(str(f))
    if rec:return int(rec["active"]),int(rec["iteration"])
    if "v2" in meta:
        args=meta["v2"]["args"]
    else:
        cmd=meta["joint_training"]["command"]
        def get(flag):
            if cmd.count("--"+flag)!=1:raise ValueError("Cannot verify legacy SH schedule: "+flag)
            return int(cmd[cmd.index("--"+flag)+1])
        args={key:get(key) for key in ("frame_st","sh_degree","iterations","subseq_iters")}
    first=f==int(args["frame_st"])
    # First frame starts at zero. Subsequent frames inherit load_ply's max_sh_degree.
    return (min(int(args["sh_degree"]),int(args["iterations"])//1000) if first else int(args["sh_degree"]),
            int(args["iterations"] if first else args["subseq_iters"] or args["iterations"]//2))


def check_depth_cap(z,contribution,cap):
    if cap is not None and (not np.isfinite(cap) or cap<=0 or np.any((z>cap)&(contribution>0))):
        raise ValueError("Optical depth cap clips at least one contributing layer or is invalid")


def extract(root,archive,out,frames,degree,resolution,spec=FieldSpec(),legacy_source=None,depth_max=None,alpha_min=.5):
    import torch
    from gaussian_renderer import render
    from DualRep_Dual.utils.data import StreamingDataset
    from DualRep_Dual.utils.config import DataConfig
    from DualRep_Dual.joints.joint_trajectory import FrozenJointTrajectory
    from .training import environment,joints_camera_info
    from utils.camera_utils import loadCam
    root,archive=map(lambda x:Path(x).resolve(),(root,archive))
    out=output_path(out,root,archive,legacy_source)
    m=verify(root);s=m["spec"]; tr=FrozenJointTrajectory(archive);tr.verify_integrity()
    meta=tr.index.get("metadata",{})
    legacy=meta.get("input")!=digest(m)
    if not legacy:
        if "v2" not in meta or meta["v2"]["args"]["resolution"]!=resolution:
            raise ValueError("Observation resolution differs from the actual V2 Joints training")
    if legacy:
        if legacy_source is None:
            raise ValueError("Unbound V1 input; supply verified original stage1 manifest")
        v=load(legacy_source);stored=tr.index.get("metadata",{}).get("joint_training")
        if v!=stored or v["initialization"]["sha256"]!=m["files"]["points3d.ply"] or Path(v["data"]["source_path"]).resolve()!=Path(m["source"]).resolve():
            raise ValueError("External archive stage1 provenance differs")
        from .inputs import calibration_rows
        rows=calibration_rows(Path(m["source"]),s)
        if [i["file_path"] for i in rows]!=s["train"]:
            raise ValueError("Legacy source camera mismatch")
        old=StreamingDataset(DataConfig(**v["data"]))
        if set(old.train_names)!=set(s["train"]) or old.eval_names:
            raise ValueError("Legacy archive used different cameras")
        if v["data"]["resolution"]!=resolution or v["data"]["white_background"]!=(s["background"]=="white"):
            raise ValueError("Legacy render recipe differs")
    if not frames or sorted(set(frames))!=list(frames) or not set(frames)<=set(tr.frames)&set(s["frames"]) or tr.fps!=s["fps"] or resolution not in (1,2,4,8):
        raise ValueError("Invalid frame selection/fps/resolution")
    d=DataConfig(source_path=str(root),format="transforms",frame_st=frames[0],frame_ed=frames[-1]+1,
                 fps=s["fps"],resolution=resolution,white_background=s["background"]=="white",eval=False)
    data=StreamingDataset(d)
    if data.train_names!=m["train_files"] or data.eval_names:
        raise ValueError("Observed cameras differ from train-only manifest")
    out.mkdir(parents=True,exist_ok=False)
    gate=kernel_check()
    bg=torch.full((3,),float(d.white_background),device="cuda")
    ref=s["reference_size"]; records=[]
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for f in frames:
            tic=time.perf_counter()
            active,iteration=active_degree(tr.index,f)
            if degree is not None and degree!=active:raise ValueError("Requested SH degree does not match snapshot")
            a=tr.frame(f);g=view(a,active);x=a.xyz.numpy()
            ads=[];alphas=[];depths=[];dv=[];dc=[];limits=[]
            c=[];err=[];ok=[];edges=[];depth=[];area=[];cent=[];pix=[];radii=[];counts=[];textures=[]
            for uid,name in enumerate(data.train_names):
                camera_info=joints_camera_info(data.by_name[name],root/str(f)/name,uid)
                cam=loadCam(SimpleNamespace(resolution=resolution,data_device="cuda"),uid,camera_info,1)
                target=cam.original_image
                h,w=target.shape[1:]
                if h<2:
                    raise ValueError("Rasterizer requires H>1 for contribution buffer")
                stats=render(cam,g,pipe(True),bg,pixel_weights=torch.ones((h,w),device="cuda",dtype=torch.float32))
                blend=stats["accum_blend"].reshape(-1).detach().cpu().numpy()
                if blend.shape!=(len(x),) or not np.isfinite(blend).all() or (blend<0).any():
                    raise ValueError(f"Bad accum_blend frame={f} view={name}")
                e,good,edge,z,clipped,texture,uv=local_errors(stats["render"],target,x,cam,data.by_name[name],w,h,ref)
                check_depth_cap(z,blend,depth_max)
                ad,alpha,dep,dvalid,clip,limit=sampled_depth(cam,g,uv,z,good,depth_max,alpha_min)
                ads.append(ad);alphas.append(alpha);depths.append(dep);dv.append(dvalid);dc.append(clip);limits.append(limit)
                if np.any((z<=0)&(blend>0)):
                    raise ValueError("Blend for point behind camera")
                textures.append(texture);c.append(blend); err.append(e);ok.append(good);edges.append(edge);depth.append(z)
                area.append(w*h/(ref[0]*ref[1]));cent.append(cam.camera_center.cpu().numpy())
                pix.append(clipped);radii.append(stats["radii"].reshape(-1).cpu().numpy());counts.append(stats["accum_count"].reshape(-1).cpu().numpy())
                del stats,cam,target
            result=field(x,cent,c,err,ok,data.train_names,area_ratio=area,spec=spec)
            leaf=f"frame_{f}.npz"
            tmp=out/(leaf+".tmp")
            with tmp.open("xb") as stream:
                np.savez_compressed(stream,frame_id=f,xyz=x,rotations=a.rotations.numpy(),ids=a.ids.numpy(),
                    premultiplied_z=ads,coverage_alpha=alphas,predicted_z=depths,depth_valid=dv,center_depth_clipped=dc,encoding_limits=limits,
                    contribution=c,residual=err,residual_valid=ok,residual_edge=edges,axis_depth=depth,texture=textures,
                    distance=np.linalg.norm(x[None]-np.asarray(cent)[:,None],axis=-1),footprint_radius_px=radii,
                    contributing_pixel_count=counts,area_ratio=area,camera_center=cent,**result)
            with np.load(tmp,allow_pickle=False) as check:
                for key in check.files:
                    _=check[key]
            tmp.rename(out/leaf)
            records.append(dict(frame=f,time=tr.time(f),file=leaf,sha256=sha(out/leaf),seconds=time.perf_counter()-tic,
                                clipped_rgb_values=pix,active_sh_degree=active,snapshot_iteration=iteration))
    tr.verify_integrity()
    excluded_paths={"source_path","model_path","motion_folder","ply_path"}
    joint_recipe=(None if legacy else dict(graph=meta["v2"]["graph"],
        args={k:v for k,v in meta["v2"]["args"].items() if k not in excluded_paths},
        seed=meta["v2"]["seed"],root_seed=s["root_seed"],streams=m["streams"],
        background=s["background"],initialization={k:v for k,v in s["initialization"].items() if k in ("kind","count","extent")},
        training_split={k:s[k] for k in ("train","development","heldout","frames","fps")}))
    if joint_recipe is not None and "time_basis" in s:
        if meta["v2"].get("time_basis")!=s["time_basis"]:
            raise ValueError("Archive has a different time unit than its inputs")
        joint_recipe["training_split"]["time_basis"]=s["time_basis"]
    index=dict(format="dualrep-readonly-joints/2",joint_recipe=joint_recipe,frames=records,stage="joints",ids="persistent PLY row",
               depth_alpha_min=alpha_min,depth_encoding="optical-z black background; sample AD,A then normalize",
               calibration_rows=load(root/"transforms.json")["frames"],fps=tr.fps,unit=s["unit"],world="archive world / OpenCV w2c",
               rotation="unit wxyz, active world rotation",thresholds=asdict(spec),camera_names=data.train_names,
               input_hash=digest(m),calibration_hash=m["files"]["transforms.json"],trajectory_hash=tr.index_hash,
               snapshot="post-frame frozen; association only",matrix_order="xx xy xz yy yz zz",
               weights="accum_blend=sum(T*alpha)",resolution=resolution,kernel_gate=gate,reference_size=ref,
               original_trial=m["source"] if s["unit"]=="kubric_scene_unit" else None,
               original_trial_identity=m["source_identity"] if s["unit"]=="kubric_scene_unit" else None,
               source_verified=not legacy,source_provenance=("V1 current bytes; training-time RGB/calibration hashes unavailable; diagnostic only" if legacy else "V2 archive bound to prepared inputs"),
               renderer_recipe="V1 Joints loadCam/PILtoTorch; centered perspective; round(original/resolution)",
               bytes=sum((out/r["file"]).stat().st_size for r in records),peak_vram=torch.cuda.max_memory_allocated(),
               code=provenance(),environment=environment(),scene=s["scene"])
    dump(out/"index.json",index)
    return index
