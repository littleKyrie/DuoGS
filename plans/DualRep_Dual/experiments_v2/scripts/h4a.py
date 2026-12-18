"""Evaluator only. This module is never imported by a training entry point."""
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from DualRep_Dual.v2.field import unpacked,weak_subspace
from DualRep_Dual.v2.inputs import child,digest,directory_identity,dump,load,output_path,sha


def rotations(q):
    q=np.asarray(q,float)
    if q.shape[-1]!=4 or not np.isfinite(q).all() or not np.allclose(np.linalg.norm(q,axis=-1),1,atol=1e-4):
        raise ValueError("Expected normalized wxyz quaternion")
    return Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()


def predict(query,x0,xt,r0,rt,w,mode):
    if mode=="translation":
        return query+w@(xt-x0)
    if mode=="joint":
        Q=rt@r0.transpose(0,2,1)
        return w@(xt+np.einsum("nij,nj->ni",Q,query-x0))
    if mode!="rigid":
        raise ValueError("Unknown scoring mode")
    a=w@x0;b=w@xt
    U,s,Vt=np.linalg.svd(((x0-a)*w[:,None]).T@(xt-b))
    if len(w)<3 or s[0]<=0 or s[1]<=s[0]*1e-7:
        return None
    V=Vt.T
    Q=V@np.diag([1,1,np.sign(np.linalg.det(V@U.T))])@U.T
    return b+Q@(query-a)


def read_gt(trial,train,frames,z_tolerance):
    import yaml
    from PIL import Image
    if not np.isfinite(z_tolerance) or z_tolerance<=0:
        raise ValueError("Depth tolerance must be a positive scene-unit distance")
    trial=Path(trial)
    meta=yaml.safe_load((trial/"metadata.yaml").read_text(encoding="utf8"))
    cams=sorted(meta["intrinsic_matrices"])
    if not set(train)<={f"view_{i}" for i in range(4)} or len(set(train))!=len(train) or not train:
        raise ValueError("Only unique developmental input cameras may define first visibility")
    with np.load(trial/"pose3d.npz",allow_pickle=False) as gt:
        pose=gt["pose"];vis=gt["vis"];keys=gt["keypoints"]
    if pose.ndim!=4 or pose.shape[0]!=1 or pose.shape[-1]!=3 or vis.shape!=(*pose.shape[:-1],len(cams)) or vis.dtype!=bool or keys.shape!=(pose.shape[2],) or len(np.unique(keys))!=len(keys) or not np.isfinite(pose).all():
        raise ValueError("Invalid full pose3d tracks, visibility or IDs")
    if min(frames)<0 or max(frames)>=pose.shape[1]:
        raise ValueError("Requested frame outside GT")
    X=pose[0,frames];vis=vis[0,frames]
    cal=[]
    project_ok=np.zeros((len(frames),len(keys),len(train)),bool)
    measured=np.full_like(project_ok,np.nan,dtype=float)
    diagnostics=[]
    sc=float(meta["depth"]["scale"]);invalid=meta["depth"]["invalid_value"]
    if not np.isfinite(sc) or sc<=0: raise ValueError("Invalid depth scale")
    for v,name in enumerate(train):
        K=np.array(meta["intrinsic_matrices"][name],float);E=np.array(meta["extrinsic_matrices"][name],float)
        if K.shape!=(3,3) or E.shape!=(4,4) or not np.isfinite(K).all() or not np.isfinite(E).all() or not np.allclose(E[3],[0,0,0,1]) or not np.allclose(E[:3,:3].T@E[:3,:3],np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(E[:3,:3]),1) or np.any(meta["distortion_matrices"][name]):
            raise ValueError("Bad OpenCV calibration")
        cal.append((K,E))
        for t,f in enumerate(frames):
            zcam=X[t]@E[:3,:3].T+E[:3,3]; z=zcam[:,2]
            with Image.open(trial/"depth"/name/f"depth{f:06d}.png") as im:
                raw=np.asarray(im)
            if raw.ndim!=2 or raw.dtype!=np.uint16:
                raise ValueError("Expected uint16 optical-axis z-depth PNG")
            if (raw.shape[1],raw.shape[0])!=(meta["camera_widths"][name],meta["camera_heights"][name]):
                raise ValueError("Depth/calibration size mismatch")
            uv=zcam@K.T; select=vis[t,:,cams.index(name)] & (z>0)
            ids=np.flatnonzero(select)
            # OpenCV boundary-origin coordinates; pixel centers are at k+0.5.
            px=np.floor(uv[ids,:2]/z[ids,None]).astype(int)
            ok=(px>=0).all(1)&(px[:,0]<raw.shape[1])&(px[:,1]<raw.shape[0])
            ids,px=ids[ok],px[ok]
            sample=raw[px[:,1],px[:,0]]
            project_ok[t,ids,v]=True
            usable=sample!=invalid
            measured[t,ids[usable],v]=sample[usable]/sc
            err=np.abs(sample[usable]/sc-z[ids[usable]])
            diagnostics.append(dict(frame=f,view=name,eligible=len(ids),valid_depth=int(usable.sum()),
                 missing_depth=int(len(ids)-usable.sum()),gt_visible=int(vis[t,:,cams.index(name)].sum()),
                 status="checked" if len(err) else ("no_visible" if not len(ids) else "no_depth"),
                 median_abs_error=float(np.median(err)) if len(err) else None,
                 fraction_within_tolerance=float(np.mean(err<=z_tolerance)) if len(err) else None,
                 max_abs_error=float(np.max(err)) if len(err) else None,outside_tolerance=int((err>z_tolerance).sum())))
    return X,keys,project_ok,measured,cal,diagnostics


def check_projection(diagnostics):
    """D002 requires verified projection, not an empty or median-only witness.

    Existing caller-supplied depth_atol is the tolerance. No new outlier rate
    is silently accepted. Without a frozen outlier policy, report and stop.
    Zero eligible points in an individual frame/view is ordinary missingness.
    """
    cameras={r["view"] for r in diagnostics}
    no_evidence=sorted(cameras-{r["view"] for r in diagnostics if r["valid_depth"]})
    missing=[(r["frame"],r["view"]) for r in diagnostics if r["eligible"] and not r["valid_depth"]]
    disagrees=[(r["frame"],r["view"]) for r in diagnostics if r["outside_tolerance"]]
    verdict=dict(verified=bool(cameras) and not (no_evidence or missing or disagrees),
                 no_camera_witness=no_evidence,eligible_without_valid_depth=missing,
                 outside_declared_tolerance=disagrees)
    return verdict


def wrong_projector(H,dim,tie):
    """Only reverse eigen-rank when the complementary boundary is identifiable.

    A repeated root has no individual axis. Its arbitrary eigenvectors must
    not define a control, nor can that control remove the trajectory endpoint.
    tie is in normalized M units at the caller, independent of support.
    """
    if dim not in (1,2):return None
    eig,V=np.linalg.eigh(H)
    if (eig[3-dim]-eig[2-dim])<=tie:return None
    wrong=V[:,3-dim:]
    return wrong@wrong.T


def rows_for_scene(snap,gt,*,radius,bandwidth,depth_atol,scene):
    X,keys,visible,depth,cal,_=gt
    if any(not np.isfinite(x) or x<=0 for x in (radius,bandwidth,depth_atol)):
        raise ValueError("Invalid association radius, bandwidth or depth tolerance")
    T,P,_=X.shape
    if T!=len(snap):raise ValueError("Snapshot/GT frame mismatch")
    initial=np.where(visible.any(axis=2).any(0),visible.any(2).argmax(0),-1)
    binds={}; failures={}
    for t,s in enumerate(snap):
        track_ids=np.flatnonzero(initial==t)
        if not len(track_ids):continue
        ids=s["ids"]
        if len(set(ids.tolist()))!=len(ids):raise ValueError("Duplicate persistent ID")
        tree=cKDTree(s["xyz"]); vis_pts=np.flatnonzero(visible[t].any(1))
        # Mutual: this query must be the closest currently visible GT query for the Joint.
        reverse=vis_pts[cKDTree(X[t,vis_pts]).query(s["xyz"])[1]]
        for j in track_ids:
            cand=np.asarray(tree.query_ball_point(X[t,j],radius),int)
            if not len(cand):failures[j]="no_joint_in_radius";continue
            depth_ok=np.zeros(len(cand),bool)
            for v,(_,E) in enumerate(cal):
                if visible[t,j,v] and np.isfinite(depth[t,j,v]):
                    z=(s["xyz"][cand]@E[:3,:3].T+E[:3,3])[:,2]
                    gt_z=(E[:3,:3]@X[t,j]+E[:3,3])[2]
                    depth_ok |= (z>0)&(np.abs(z-depth[t,j,v])<=depth_atol)&(abs(gt_z-depth[t,j,v])<=depth_atol)&(s["contribution"][v,cand]>0)
            mutual=reverse[cand]==j
            has_depth=(visible[t,j]&np.isfinite(depth[t,j])).any()
            if not np.any(mutual&depth_ok):
                failures[j]="no_mutual_joint" if not mutual.any() else ("no_witness_depth" if not has_depth else "depth_or_contribution_gate")
                continue
            cand=cand[depth_ok&mutual]
            dist=np.linalg.norm(s["xyz"][cand]-X[t,j],axis=1)
            order=np.lexsort((ids[cand],dist))[:4];cand=cand[order]
            logw=-(dist[order]/bandwidth)**2/2
            w=np.exp(logw-logw.max());w/=w.sum()
            binds[j]=(t,ids[cand].copy(),w,s["xyz"][cand].copy(),rotations(s["rotations"][cand]))
    for t,s in enumerate(snap):
        byid={int(x):k for k,x in enumerate(s["ids"])}
        if len(byid)!=len(s["ids"]):raise ValueError("Duplicate persistent ID")
        for j in range(P):
            base=dict(scene=scene,frame=int(s["frame_id"]),track=str(keys[j]),gt_input_projectable=int(visible[t,j].sum()),t0=(int(snap[initial[j]]["frame_id"]) if initial[j]>=0 else None))
            if initial[j]<0:yield dict(base,status="never_visible");continue
            if t<initial[j]:yield dict(base,status="before_first_visibility");continue
            if j not in binds:yield dict(base,status="unmatched",binding_reason=failures[j]);continue
            if t==initial[j]:yield dict(base,status="origin_excluded");continue
            t0,ids,w,x0,r0=binds[j]
            if not all(i in byid for i in ids):yield dict(base,status="lost_id",binding_reason="persistent_id_absent");continue
            k=np.array([byid[i] for i in ids]);xt=s["xyz"][k];rt=rotations(s["rotations"][k])
            H=unpacked(w@s["H"][k]);S=float(w@s["S"][k])
            eig,gap,d,Pweak=weak_subspace(H/S if S>s["s_min"] else np.zeros((3,3)),np.asarray(S>s["s_min"]),s["gap"],s["tie"])
            # Swap weak and strong eigendirections, preserving spectrum and multiplicity.
            Pwrong=wrong_projector(H/S,int(d),s["tie"]) if d else None
            cid=s["contribution"][:,k]
            perview=w@np.asarray(cid/ (cid+ s["c0"]*s["area_ratio"][:,None])).T
            valid_res=np.isfinite(s["e"][k])
            # Missing covariates remain missing; do not treat unavailable residual as zero.
            vw=(cid/(cid+s["c0"]*s["area_ratio"][:,None]))*w[None]
            tex=s["texture"][:,k];za=s["axis_depth"][:,k]
            tv=np.isfinite(tex)&(vw>0);dv=np.isfinite(za)&(za>0)&(vw>0)
            primary=dict(texture=float(np.average(tex[tv],weights=vw[tv])) if tv.any() else None,
                         depth=float(np.average(za[dv],weights=vw[dv])) if dv.any() else None,S=S,n=int((perview>s["w_min"]).sum()),raw_contribution=float(w@cid.sum(0)),
                         residual=float(w@s["e"][k]) if valid_res.all() else None,weak_dim=int(d),
                         lambda_min=float(eig[0]),layout_gap=float(max(gap)),neighbors=len(ids),
                         query_speed=float(np.linalg.norm(X[t,j]-X[t-1,j])/(s["time"]-snap[t-1]["time"])),
                         occluded_inputs=int((~visible[t,j]).sum()),ids=";".join(map(str,ids)),weights=";".join(map(str,w)))
            for mode in ("joint","translation","rigid"):
                pred=predict(X[t0,j],x0,xt,r0,rt,w,mode)
                if pred is None:yield dict(base,**primary,status="rigid_degenerate",mode=mode);continue
                e=pred-X[t,j];v2=float(e@e)
                row=dict(base,**primary,status="ok" if d else "weak_unresolved",mode=mode,
                         epe=float(np.sqrt(v2)),ex=float(e[0]),ey=float(e[1]),ez=float(e[2]))
                if d:
                    wk=float(e@Pweak@e)
                    row.update(weak_per_dim=wk/int(d),strong_per_dim=max(0.,v2-wk)/(3-int(d)),
                               wrong_status="resolved" if Pwrong is not None else "repeated_wrong_boundary")
                    if Pwrong is not None:
                        row.update(wrong_per_dim=float(e@Pwrong@e)/int(d),
                                   wrong_axis_separation=float(np.linalg.norm(Pweak-Pwrong)))
                yield row


def bind_trial(original,trial,views,frames,verify_copy=False,identity=None):
    """Binding is independent of matching scene names/cameras or after-the-fact archives."""
    original=Path(original).resolve(strict=True);trial=Path(trial).resolve(strict=True)
    if identity is not None and directory_identity(original)!=identity:
        raise ValueError("Original prepared trial directory identity changed")
    if original.samefile(trial):return original,"same_trial"
    if not verify_copy:
        raise ValueError("Trial is not the original prepared source; explicitly verify an evaluation copy")
    names=["pose3d.npz","metadata.yaml"]+[f"depth/{Path(v).stem}/depth{f:06d}.png" for v in views for f in frames]
    if any(sha(child(original,n))!=sha(child(trial,n)) for n in names):
        raise ValueError("Evaluation copy differs from the original trial's GT files")
    return original,"byte_verified_copy"


def score(index_dir,trial,out,*,radius,bandwidth,depth_atol,verify_trial_copy=False):
    index_dir=Path(index_dir);idx=load(index_dir/"index.json")
    if idx.get("format")!="dualrep-readonly-joints/2" or idx.get("unit")!="kubric_scene_unit" or not idx.get("source_verified"):

        raise ValueError("Expected world-space Kubric-unit observation archive")
    if idx.get("joint_recipe",{}).get("graph")!="A-safe":
        raise ValueError("H4a requires the frozen A-safe Joints baseline")
    trial=Path(trial).resolve()
    if trial.name!="trial" or trial.parent.parent.name!="val":
        raise ValueError("Development evaluator accepts only val scene/trial")
    if trial.parent.name!=idx["scene"]:
        raise ValueError("Scene identity mismatch")
    snaps=[]
    for r in idx["frames"]:
        from DualRep_Dual.v2.inputs import child
        path=child(index_dir,r["file"])
        if sha(path)!=r["sha256"]:raise ValueError("Observation shard hash mismatch")
        with np.load(path,allow_pickle=False) as a:
            s={k:a[k] for k in ("frame_id","ids","xyz","rotations","H","S","e","contribution","area_ratio","texture","axis_depth")}
        s.update(idx["thresholds"]);s["time"]=r["time"]
        if int(s["frame_id"])!=r["frame"]:raise ValueError("Observation frame ID mismatch")
        snaps.append(s)
    frames=[int(s["frame_id"]) for s in snaps]
    if not frames or sorted(set(frames))!=frames:raise ValueError("Bad frozen frames")
    original,trial_binding=bind_trial(idx["original_trial"],trial,idx["camera_names"],frames,verify_trial_copy,idx["original_trial_identity"])
    gt=read_gt(trial,[Path(n).stem for n in idx["camera_names"]],frames,depth_atol)
    fps=idx["fps"];times=np.array([s["time"] for s in snaps],float)
    training_split=idx["joint_recipe"]["training_split"]
    if not np.isfinite(fps) or fps<=0 or fps!=training_split["fps"] or not set(frames)<=set(training_split["frames"]) or not np.isfinite(times).all() or not np.allclose(np.diff(times),np.diff(frames)/fps,rtol=0,atol=1e-9):
        raise ValueError("Observation timeline does not match the frozen Joints cadence")
    # Cross-check the coordinate frames independently of agreeing scene names.
    if len(idx["calibration_rows"])!=len(gt[4]):raise ValueError("GT/training calibration count differs")
    for row,(K,E),name in zip(idx["calibration_rows"],gt[4],idx["camera_names"],strict=True):
        Etrain=np.linalg.inv(np.array(row["transform_matrix"])@np.diag([1.,-1.,-1.,1.]))
        Ktrain=np.array([[row["fl_x"],0,row["cx"]],[0,row["fl_y"],row["cy"]],[0,0,1.]])
        if row["file_path"]!=name or not np.allclose(E,Etrain,rtol=1e-7,atol=1e-7) or not np.allclose(K,Ktrain,rtol=1e-7,atol=1e-7):
            raise ValueError("GT and frozen training camera frames/intrinsics differ")
    out=output_path(out,index_dir,trial,original);out.mkdir(parents=True,exist_ok=False)
    dump(out/"projection.json",gt[-1])
    proof=check_projection(gt[-1]);dump(out/"projection_gate.json",proof)
    if not proof["verified"]:
        raise ValueError("GT projection/depth unverified; see projection_gate.json and projection.json")
    cols="scene frame track t0 status mode binding_reason gt_input_projectable ids weights neighbors S n raw_contribution residual weak_dim lambda_min layout_gap query_speed occluded_inputs depth texture epe ex ey ez weak_per_dim strong_per_dim wrong_per_dim wrong_status wrong_axis_separation".split()
    counts={}
    with (out/"tracks.csv").open("x",newline="",encoding="utf8") as f:
        wr=csv.DictWriter(f,cols);wr.writeheader()
        for row in rows_for_scene(snaps,gt,radius=radius,bandwidth=bandwidth,depth_atol=depth_atol,scene=idx["scene"]):
            wr.writerow(row);k=row["status"];counts[k]=counts.get(k,0)+1
    gt_files=["pose3d.npz","metadata.yaml"]+[f"depth/{Path(n).stem}/depth{f:06d}.png" for f in frames for n in idx["camera_names"]]
    gt_files={k:sha(child(trial,k)) for k in gt_files}
    # Scene-specific geometry, numeric intrinsics and source bytes belong to
    # provenance, not the shared comparison recipe. Selection and units do.
    obs_code={k:v for k,v in idx["code"]["files"].items()
              if k in ("DualRep_Dual/v2/observe.py","DualRep_Dual/v2/field.py","DualRep_Dual/v2/training.py",
                       "gaussian_renderer/__init__.py")}
    protocol=dict(radius=radius,bandwidth=bandwidth,depth_atol=depth_atol,
                  observation={k:idx[k] for k in ("format","unit","thresholds","camera_names","resolution",
                                     "renderer_recipe","reference_size","depth_alpha_min","depth_encoding")},
                  upstream=idx["joint_recipe"],fps=fps,score_frames=frames,score_times=times.tolist(),
                  code=obs_code,scorer_sha256=sha(__file__),extensions=idx["environment"]["extensions"])
    dump(out/"score.json",dict(scene=idx["scene"],status_rows=counts,unit=idx["unit"],input_index=sha(index_dir/"index.json"),
        gt_files=gt_files,gt_hash=digest(gt_files),protocol=protocol,recipe_sha256=digest(protocol),
        trial_binding=trial_binding,analysis_scope="frozen position-error association; no pre-update velocity evidence",
        scene_binding=dict(inputs=idx["input_hash"],calibration=idx["calibration_hash"],trajectory=idx["trajectory_hash"],gt=digest(gt_files)),
        rows_hash=sha(out/"tracks.csv"),total_candidate_tracks=len(gt[1]),frames=frames))
