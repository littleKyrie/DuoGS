"""Offline, train-only RoMa worker and triangulation/leave-one-camera checks."""
import argparse
import itertools
import json
import os
import subprocess
import tempfile
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from DualRep_Dual.utils.io import atomic_json, file_hash, object_hash, write_point_ply
from DualRep_Dual.v3.dataset import N3_NAMES, write_seal, verify_train


CHECKPOINTS=Path(r"E:\3dgs-exp\checkpoints")


def batch(repo, directory, model, pairs, out, dense):
    modules = None
    if repo is None:
        if not dense or model != "indoor":
            raise ValueError("Standalone RoMa supports indoor common-grid only")
        from DualRep_Dual.v3.roma_setup import provision
        modules = str(provision(directory.resolve()))
        exe = Path(sys.executable)
    else:
        exe=repo/".venv"/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    if not exe.is_file():raise FileNotFoundError(exe)
    for name in ("roma_"+model+".pth","dinov2_vitl14_pretrain.pth"):
        if not (directory/name).is_file():raise FileNotFoundError(directory/name)
    spec=out/"requests.json"
    spec.write_text(json.dumps(dict(repo=str(repo.resolve()) if repo else None,modules=modules,out=str(out.resolve()),model=model,
       checkpoints_dir=str(directory.resolve()),pairs=[(str(a.resolve()),str(b.resolve())) for a,b in pairs],dense=dense)),encoding="utf8")
    subprocess.run([str(exe.absolute()),"-I","-B",str(Path(__file__).with_name("roma_worker.py").resolve()),str(spec.resolve())],check=True)
    return json.loads((out/"worker.json").read_text("utf8"))


def project(P,xyz):
    h=xyz@P[:,:3].T+P[:,3]
    return h[:,:2]/np.where(abs(h[:,2:])>1e-10,h[:,2:],np.nan),h[:,2]


def triangulate(P,uv):
    P=np.asarray(P);uv=np.asarray(uv)
    A=(uv[:,:,:,None]*P[None,:,2:3,:]-P[None,:,:2,:]).reshape(len(uv),-1,4)
    _,_,v=np.linalg.svd(A,full_matrices=False)
    return v[:,-1,:3]/np.where(abs(v[:,-1,3:])>1e-10,v[:,-1,3:],np.nan)


def projs(data):
    matrices=[];centers=[]
    for n in data.train_names:
        c=data.by_name[n]
        K=np.array([[c.fx,0,c.width/2],[0,c.fy,c.height/2],[0,0,1.]])
        matrices.append(K@c.w2c[:3]);centers.append(np.linalg.inv(c.w2c)[:3,3])
    return np.stack(matrices),np.stack(centers)


def initialize(path,repo,checkpoints_dir=CHECKPOINTS,track_mode="common-grid"):
    from DualRep_Dual.utils.data import StreamingDataset
    from DualRep_Dual.utils.config import DataConfig
    info=json.loads((path/"train_extracted.json").read_text("utf8"))
    source=path/"train"
    if (source/"points3d.ply").exists() or (path/"train_seal.json").exists(): raise FileExistsError("Initial evidence already exists")
    allowed={'transforms.json'}|{f'{f}/{n}.png' for f in range(50) for n in N3_NAMES}
    actual={p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file()}
    if actual!=allowed or any(p.is_symlink() for p in source.rglob('*')):raise ValueError('Extracted train tree whitelist mismatch')
    cams=json.loads((source/'transforms.json').read_text())['frames']
    if len(cams)!=4 or {c['file_path'] for c in cams}!={n+'.png' for n in N3_NAMES}:raise ValueError('Metadata has prohibited camera')
    ds=StreamingDataset(DataConfig(source_path=str(source),frame_ed=50,white_background=False))
    if set(ds.train_names)!={n+".png" for n in N3_NAMES}:raise ValueError("Not four training cameras")
    P,centers=projs(ds);ims=[source/"0"/n for n in ds.train_names]
    dense=track_mode=="common-grid"
    pairs=(list(itertools.combinations(range(4),2)) if dense else [(i,j) for i in range(4) for j in range(4) if j!=i])
    optical={};support={}
    with tempfile.TemporaryDirectory(prefix="dualrep_roma_") as tmp:
        td=Path(tmp); worker=batch(repo,checkpoints_dir,"indoor",[(ims[i],ims[j]) for i,j in pairs],td,dense)
        for k,(i,j) in enumerate(pairs):
            if not dense:
                with np.load(td/f"{k}.npz",allow_pickle=False) as z:optical[i,j]=(z["src"],z["dst"],None)
                continue
            for side,(a,b) in enumerate(((i,j),(j,i))):
                with np.load(td/f"{k}_{side}.npz",allow_pickle=False) as z:
                    optical[a,b]=(z["src"],z["dst"],z["valid"])
    xyz_all=[];rgb_all=[];errors=[[] for _ in range(4)]; held_oob=np.zeros(4,dtype=int);fit_oob=np.zeros((4,4),dtype=int)
    for pivot in range(4):
        others=[j for j in range(4) if j!=pivot]
        x=optical[pivot,others[0]][0];aligned=np.zeros((len(x),4,2));aligned[:,pivot]=x
        valid=np.ones(len(x),dtype=bool)
        for j in others:
            s,t,mask=optical[pivot,j]
            if dense:
                if not np.array_equal(s,x):raise ValueError("Unaligned pivot lattice")
                valid &= mask;aligned[:,j]=t
            else:
                dist,idx=cKDTree(s).query(x);valid &= dist<=1.5;aligned[:,j]=t[idx]
        obs=aligned[valid];support[ds.train_names[pivot]]=dict(total=len(x),optical_tracks=len(obs))
        if len(obs)==0:continue
        for held in range(4):
            fit=[j for j in range(4) if j!=held]
            pred=triangulate(P[fit],obs[:,fit])
            target,z=project(P[held],pred)
            ok=np.isfinite(target).all(1)&(z>0)
            def out_of_bounds(uv):
                return np.isfinite(uv).all(1)&((uv[:,0]<0)|(uv[:,0]>=1352)|(uv[:,1]<0)|(uv[:,1]>=1014))
            held_oob[held]+=int(out_of_bounds(target).sum())
            for fitted in fit:
                uv,pz=project(P[fitted],pred);ok&=(pz>0)&np.isfinite(uv).all(1)
                fit_oob[held,fitted]+=int(out_of_bounds(uv).sum())
            # Invalid geometry is a failed observation, never filtered out of LOO.
            err=np.linalg.norm(target-obs[:,held],axis=1)
            errors[held].extend(np.where(ok,err,np.inf).tolist())
        pts=triangulate(P,obs)
        valid=np.isfinite(pts).all(1)
        rays=(pts[:,None,:]-centers)
        rays/=np.linalg.norm(rays,axis=2,keepdims=True).clip(1e-12)
        valid &= np.min(rays@rays.transpose(0,2,1),axis=(1,2))<np.cos(np.deg2rad(1.))
        for j in range(4):
            uv,z=project(P[j],pts)
            valid &= (z>0)&(np.linalg.norm(uv-obs[:,j],axis=1)<=3)&(uv[:,0]>=0)&(uv[:,0]<1352)&(uv[:,1]>=0)&(uv[:,1]<1014)
        with Image.open(ims[pivot]) as img:
            px=np.floor(obs[valid,pivot]).astype(int).clip([0,0],[1351,1013])
            xyz_all.append(pts[valid]);rgb_all.append(np.asarray(img.convert("RGB"))[px[:,1],px[:,0]])
    if min(map(len,errors))<100 or not xyz_all or not sum(len(x) for x in xyz_all):
        atomic_json(path/"initialization_qc.json",dict(accepted=False,reason="Insufficient fourth-view support or no triangulated points",
            worker=worker,track_mode=track_mode,optical_support=support,per_fold_counts=list(map(len,errors))))
        raise ValueError("Insufficient independent fourth-view evidence/triangulated points")
    # Invalid observations stay in the denominator. Avoid NumPy's 0 * inf
    # interpolation at exact quantile positions; serialize unbounded errors as null.
    def quantile(values, q):
        vals=np.sort(np.asarray(values,dtype=np.float64)); pos=q*(len(vals)-1)
        lo=int(np.floor(pos)); hi=int(np.ceil(pos))
        if not np.isfinite(vals[hi]):return None
        return float(vals[lo]+(vals[hi]-vals[lo])*(pos-lo))
    all_errors=np.concatenate(errors); med=quantile(all_errors,.5); p90=quantile(all_errors,.9)
    invalid=[int((~np.isfinite(e)).sum()) for e in errors]
    pts=np.concatenate(xyz_all);rgb=np.concatenate(rgb_all)
    _,ids=np.unique(np.round(pts,5),axis=0,return_index=True);pts,rgb=pts[ids],rgb[ids]
    coverage={}
    for j in range(4):
        uv,z=project(P[j],pts)
        valid=(z>0)&(uv[:,0]>=0)&(uv[:,0]<1352)&(uv[:,1]>=0)&(uv[:,1]<1014)
        cells=np.histogram2d(uv[valid,1],uv[valid,0],bins=(8,8),range=((0,1014),(0,1352)))[0].astype(int)
        coverage[ds.train_names[j]]=dict(grid8x8=cells.tolist(),occupied_cells=int((cells>0).sum()),depth_quantiles=np.quantile(z[valid],[0,.1,.5,.9,1]).tolist())
    report=dict(initialization_protocol="v3-common-grid-indoor/1" if dense else "v3-r3-independent-indoor/1",grid_depth_evidence=coverage,coverage_threshold_registered=False,algorithm="RoMa-v1-indoor CPU-DLT four-train-only",track_mode=track_mode,worker=worker,optical_support=support,invalid_loo_by_fold=invalid,per_fold_counts=list(map(len,errors)),
                loo_median_px=med,loo_p90_px=p90,points=len(pts),accepted=bool(not any(invalid) and med is not None and p90 is not None and med<=2 and p90<=5 and len(pts)>=15000),
                first_frames={p.name:file_hash(p) for p in ims}, per_camera_median=[quantile(e,.5) for e in errors],per_camera_p90=[quantile(e,.9) for e in errors],camera_order=ds.train_names,held_out_of_image=held_oob.tolist(),fit_out_of_image=fit_oob.tolist(),fit_counts=[[len(e) if j!=i else 0 for j in range(4)] for i,e in enumerate(errors)])
    atomic_json(path/"initialization_qc.json",report)
    if not report['accepted']: raise ValueError("RoMa initialization failed; do not admit scene")
    write_point_ply(source/"points3d.ply",pts,rgb)
    scene=info.pop("scene");write_seal(path,scene,"train",dict(**info,initialization=report))


def crossframe(path,joints,repo,output,weak_file,checkpoints_dir=CHECKPOINTS):
    from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
    from DualRep_Dual.utils.config import DataConfig
    from DualRep_Dual.utils.data import StreamingDataset
    if output.exists():raise FileExistsError(output)
    seal=verify_train(path)
    if seal["scene"]!="Bass42":raise ValueError("Cross-frame diagnostic registered for Bass42")
    seq=load_joint_trajectory(joints);seq.verify_integrity()
    source=path/"train"
    data=StreamingDataset(DataConfig(source_path=str(source),frame_st=74,frame_ed=116))
    weak=json.loads(weak_file.read_text());seq.verify_integrity()
    if weak['parent']!=seq.index_hash or weak['train_content']!=seal['placement_fingerprint'] or weak['camera_names']!=data.train_names:raise ValueError('Weak labels belong to different frame/camera/parent')
    P,_=projs(data);rows=[]
    pairs=[(source/str(f1)/n,source/str(f2)/n) for f in np.linspace(74,114,12,dtype=int)
           for n in data.train_names for f1,f2 in ((int(f),int(f)+1),(int(f)+1,int(f)))]
    with tempfile.TemporaryDirectory(prefix="dualrep_roma_cross_") as tmp:
        td=Path(tmp); worker=batch(repo,checkpoints_dir,"indoor",pairs,td,False);matched={}
        for i,key in enumerate(pairs):
            with np.load(td/f"{i}.npz",allow_pickle=False) as z:matched[key]=z["src"],z["dst"]
    for f in np.linspace(74,114,12,dtype=int):
        obs=[];ok=[]
        base=seq.frame(int(f)+1).xyz.numpy()
        for c,name in enumerate(data.train_names):
            a,b=source/str(f)/name,source/str(f+1)/name
            src,tgt=matched[a,b];rs,rt=matched[b,a]
            pp,z=project(P[c],seq.frame(int(f)).xyz.numpy())
            dist,ids=cKDTree(src).query(pp)
            rd,ri=cKDTree(rs).query(tgt[ids])
            obs.append(tgt[ids]);ok.append((z>0)&(dist<=2)&(rd<=2)&(np.linalg.norm(rt[ri]-pp,axis=1)<=3))
        obs=np.stack(obs,axis=1)
        mask=np.asarray(weak['ids'][str(int(f))],dtype=int)
        if len(mask)!=len(set(mask)) or (mask<0).any() or (mask>=seq.count).any():raise ValueError('Invalid weak ID set')
        ids=mask[np.stack(ok).all(0)[mask]]
        for held in range(4):
            fit=[i for i in range(4) if i!=held]
            if not len(ids):continue
            proposed=triangulate(P[fit],obs[ids][:,fit])
            for camera in range(4):
                uv,depth=project(P[camera],proposed)
                if not np.isfinite(uv).all() or (depth<=0).any():raise ValueError('Proposal violates four-camera cheirality')
            for j,id_ in enumerate(ids):
                results=[]
                for v in (base[id_],proposed[j],2*base[id_]-proposed[j]):
                    uv,z=project(P[held],v[None])
                    if z[0]<=0 or not np.isfinite(uv).all():raise ValueError("Invalid diagnostic proposal")
                    results.append(float(np.linalg.norm(uv[0]-obs[id_,held])))
                rows.append([int(f),held,int(id_),*results])
    out=dict(worker=worker,columns=["frame","held_train_cam","joint","unchanged","forward","reverse"],rows=rows,
             parent=seq.index_hash,training_seal=seal['sha256'],weak_label_sha=file_hash(weak_file),matched_pairs=len({r[0] for r in rows}),
             distinct_joints=len({r[2] for r in rows}))
    if rows:
        q=np.quantile(np.array(rows)[:,3:],[.5,.9],axis=0)
        out.update(median=q[0].tolist(),p90=q[1].tolist(),forward_vs_reverse_wins=int((np.array(rows)[:,4]<np.array(rows)[:,5]).sum()),
                   meets_numeric_screen=bool(out['matched_pairs']>=6 and out['distinct_joints']>=100 and q[0,1]<=.90*q[0,0] and q[1,1]<=q[1,0] and q[0,1]<q[0,2]))
        out['decision']='No automatic scientific promotion: report same-ID forward/reverse samples; significance threshold not frozen'
    else:out["meets_diagnostic"]=False
    atomic_json(output,out)


def weak_marks(path,joints,output):
    import torch
    from DualRep_Dual.utils.data import StreamingDataset
    from DualRep_Dual.utils.config import DataConfig
    from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
    from DualRep_Dual.v2.observe import view
    from DualRep_Dual.v2.binding_evidence import _render_field
    from DualRep_Dual.v2.field import FieldSpec,unpacked
    if output.exists():raise FileExistsError(output)
    seal=verify_train(path)
    if seal['scene']!='Bass42':raise ValueError('Weak labels are registered only for Bass42')
    seq=load_joint_trajectory(joints);seq.verify_integrity()
    ds=StreamingDataset(DataConfig(source_path=str(path/'train'),frame_st=74,frame_ed=116,resolution=2))
    ids={};response={}
    with torch.no_grad():
        for f in np.linspace(74,114,12,dtype=int):
            f=int(f);joint=seq.frame(f);degree=3
            result=_render_field(view(joint,degree),ds.train_names,ds,f,'cuda',torch.ones(3,device='cuda'),(2048,1080),FieldSpec(),'F_M')
            eig=np.linalg.eigvalsh(unpacked(result['F_M']))[:,0]
            mask=result['valid']&(eig<.3)
            ids[str(f)]=np.flatnonzero(mask).tolist();response[str(f)]=eig[mask].tolist()
    atomic_json(output,dict(parent=seq.index_hash,train_content=seal['placement_fingerprint'],camera_names=ds.train_names,ids=ids,response=response,cutoff=.3,method='V2 F_M min eigen response, valid only, current four train renders'))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=('initialize','crossframe','weak-marks'));p.add_argument("prepare",type=Path);p.add_argument("ftgs_repo",type=Path,nargs="?")
    p.add_argument('--joints',type=Path);p.add_argument('--output',type=Path);p.add_argument('--weak-file',type=Path)
    p.add_argument('--checkpoints-dir',type=Path,default=CHECKPOINTS)
    p.add_argument('--track-mode',choices=('r3-independent','common-grid'),default='common-grid',help='N3DV only: original independent 32k samples or dense aligned pivots')
    a=p.parse_args()
    if a.action=="initialize":initialize(a.prepare,a.ftgs_repo,a.checkpoints_dir,a.track_mode)
    elif a.action=='weak-marks' and a.joints and a.output:weak_marks(a.prepare,a.joints,a.output)
    elif a.joints and a.output and a.weak_file:crossframe(a.prepare,a.joints,a.ftgs_repo,a.output,a.weak_file,a.checkpoints_dir)
    else:p.error("crossframe requires --joints and --output")

if __name__=='__main__':
    main()
