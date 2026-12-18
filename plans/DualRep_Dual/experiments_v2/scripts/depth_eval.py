"""MV-Kubric val-only held-out depth endpoint. Never imported by training."""
import csv
from pathlib import Path

import numpy as np

from DualRep_Dual.v2.inputs import child,digest,directory_identity,dump,load,output_path,sha,verify


def errors(z,pred,covered):
    z,pred=map(lambda x:np.asarray(x,float),(z,pred))
    covered=np.asarray(covered,bool)
    if z.shape!=pred.shape or z.shape!=covered.shape or not np.isfinite(z).all() or (z<=0).any():
        raise ValueError("Invalid fixed depth denominator")
    if not np.isfinite(pred[covered]).all() or (pred[covered]<=0).any():
        raise ValueError("Nonfinite/nonpositive depth in covered predictions")
    raw=np.full_like(z,np.nan)
    raw[covered]=np.abs(pred[covered]-z[covered])/z[covered]
    total=np.ones_like(z);total[covered]=np.minimum(raw[covered],1.)
    return total,raw


def evaluate(inputs,trial,archive,out,frames,views,depth_atol):
    import torch,yaml
    from scene.cameras import Camera
    from utils.graphics_utils import focal2fov
    from DualRep_Dual.joints.joint_trajectory import FrozenJointTrajectory
    from DualRep_Dual.v2.inputs import calibration_rows
    from DualRep_Dual.v2.observe import active_degree,kernel_check,sampled_depth,view
    from h4a import check_projection,read_gt
    trial=Path(trial).resolve();out=output_path(out,inputs,trial,archive)
    m=verify(inputs);s=m["spec"]
    tr=FrozenJointTrajectory(archive);tr.verify_integrity()
    if (s["unit"]!="kubric_scene_unit" or tr.index["metadata"].get("input")!=digest(m) or
        trial!=Path(m["source"]).resolve() or directory_identity(trial)!=m["source_identity"] or trial.name!="trial" or trial.parent.parent.name!="val"):
        raise ValueError("Independent development depth requires the original prepared val trial and bound archive")
    if not views or len(set(views))!=len(views) or not set(views)<=set(s["development"]):
        raise ValueError("Only explicitly reserved development cameras may be depth-scored")
    if not frames or sorted(set(frames))!=frames or not set(frames)<=set(tr.frames):
        raise ValueError("Invalid depth evaluation frames")
    args=tr.index["metadata"]["v2"]["args"];resolution=args["resolution"]
    if resolution not in (1,2,4,8):raise ValueError("Unsupported Joints render resolution")
    check=calibration_rows(trial,s)
    for row in check:row["file_path"]+=".png"
    if digest({"frames":check})!=digest(load(Path(inputs)/"transforms.json")):
        raise ValueError("Original GT metadata and training calibration differ")
    X,keys,mask,_,cameras,proj=read_gt(trial,views,frames,depth_atol)
    meta=yaml.safe_load((trial/"metadata.yaml").read_text(encoding="utf8"))
    out.mkdir(parents=True,exist_ok=False)
    dump(out/"projection.json",proj)
    proof=check_projection(proj);dump(out/"projection_gate.json",proof)
    if not proof["verified"]:
        raise ValueError("GT projection/depth unverified; no model endpoint; see projection_gate.json")
    gate=kernel_check();total=[];valid=[]
    with torch.no_grad(),(out/"depth_tracks.csv").open("x",encoding="utf8",newline="") as stream:
        writer=csv.writer(stream);writer.writerow(("frame","view","track","coverage","alpha","gt_z","pred_z","relative_error","clipped_error"))
        for t,f in enumerate(frames):
            a=tr.frame(f);g=view(a,active_degree(tr.index,f)[0]);x=a.xyz.numpy()
            for j,(name,(K,E)) in enumerate(zip(views,cameras,strict=True)):
                natw,nath=(meta["camera_widths"][name],meta["camera_heights"][name])
                if not np.allclose([K[0,2],K[1,2]],[natw/2,nath/2],rtol=0,atol=1e-6) or not np.allclose(K,[[K[0,0],0,natw/2],[0,K[1,1],nath/2],[0,0,1]]):
                    raise ValueError("Held-out projection requires the renderer's centered pinhole camera")
                ids=np.flatnonzero(mask[t,:,j])
                if not len(ids):continue
                w,h=round(natw/resolution),round(nath/resolution)
                if min(w,h)<=0:raise ValueError("Invalid resolution")
                cam=Camera(j,E[:3,:3].T,E[:3,3],focal2fov(K[0,0],natw),focal2fov(K[1,1],nath),None,None,name,j,no_image=True,w=w,h=h)
                point=X[t,ids]@E[:3,:3].T+E[:3,3];z=point[:,2]
                uv=(point@K.T)[:,:2]/z[:,None]*[w/natw,h/nath]-.5
                center_z=x@E[2,:3]+E[2,3]
                _,alpha,pred,has,_,_=sampled_depth(cam,g,uv,center_z,np.ones(len(ids),bool),None,.5)
                e,raw=errors(z,pred,has)
                total.extend(e.tolist());valid.extend(raw[has].tolist())
                for k,i in enumerate(ids):
                    writer.writerow((f,name,keys[i],bool(has[k]),alpha[k],z[k],pred[k] if has[k] else None,raw[k] if has[k] else None,e[k]))
    gt=["metadata.yaml","pose3d.npz",*[f"depth/{v}/depth{f:06d}.png" for v in views for f in frames]]
    tr.verify_integrity()
    dump(out/"depth_score.json",dict(scene=s["scene"],status="diagnostic_development_only",unit=s["unit"],frames=frames,
        cameras=views,coverage_cutoff=.5,depth_atol=depth_atol,n_fixed=len(total),n_covered=len(valid),
        coverage=len(valid)/len(total) if total else None,e90=float(np.percentile(total,90)) if total else None,
        mean=float(np.mean(total)) if total else None,valid_percentiles=np.percentile(valid,[50,90,99]).tolist() if valid else None,
        gt_files={k:sha(child(trial,k)) for k in gt},archive=tr.index_hash,rows=sha(out/"depth_tracks.csv"),kernel=gate,
        note="Frozen Joints only; no final hold-out cameras, background-only endpoints or cross-model support intersection"))
