"""Read-only evidence instrumentation; no scoring, model or evaluator changes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import yaml

REPO = Path(__file__).resolve().parents[4]
SCRIPTS = REPO / "plans/DualRep_Dual/experiments_v2/scripts"
sys.path[:0] = [str(SCRIPTS), str(REPO)]
from h4a import read_gt, check_projection
from DualRep_Dual.v2.inputs import output_path, dump

FRAMES = list(range(24))
SCENES = ("90068", "90094")
Q = [0, .5, .9, .95, .99, 1]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def qnt(a):
    a = np.asarray(a)
    a = a[np.isfinite(a)]
    return np.quantile(a, Q).tolist() if len(a) else None


def emit(fp, obj):
    fp.write(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")


def exact_path(root, leaf, *, directory=False):
    """Best-effort defense against file-system redirection in the scoped data tree."""
    root = Path(root)
    expected = root / leaf
    actual = expected.resolve(strict=True)
    if actual != expected or (not actual.is_dir() if directory else not actual.is_file()):
        raise ValueError(f"Unexpected redirection or file type: {expected}")
    return expected


def checked_trial(data, scene, names):
    if scene not in SCENES or names not in (["view_3"], ["view_0","view_1","view_2"]):
        raise ValueError("Only exact C004 val camera partitions are allowed")
    trial = exact_path(data, Path("val") / scene / "trial", directory=True)
    for leaf in ("metadata.yaml", "pose3d.npz"):
        exact_path(trial, leaf)
    for name in names:
        for frame in FRAMES:
            exact_path(trial, Path("depth") / name / f"depth{frame:06d}.png")
    return trial


def worker_support(camera_xyz):
    z = camera_xyz[..., 2]
    ray = np.linalg.norm(camera_xyz, axis=-1)
    positive_bounded_z = np.isfinite(z) & (z > 0) & (z <= 1000)
    bounded_ray = np.isfinite(ray) & (ray <= 1000)
    return positive_bounded_z, bounded_ray, ray


def ray_classes(n2, worker_eligible, gap):
    """Missing depths may hide a farther corner; only full support can contradict."""
    full = worker_eligible & (n2 == 4)
    partial = worker_eligible & (n2 > 0) & (n2 < 4)
    return full & (gap > 0), partial, partial & (gap > 0)


def measure(cell_fp, flags_fp, names, root, out):
    for scene in SCENES:
        trial = checked_trial(root, scene, names)
        sums={k:[] for k in ("err","signed","ratio")}
        totals={k:0 for k in ("eligible","declared","valid_center","center_error_gt1","center_gt1_and_range3_gt1",
                              "strict_smooth_gt_01","full_nbr_quant_contradictions")}
        mp, pp = trial / "metadata.yaml", trial / "pose3d.npz"
        meta = yaml.safe_load(mp.read_text(encoding="utf-8"))
        scale = float(meta["depth"]["scale"])
        invalid = int(meta["depth"]["invalid_value"])
        if (scale, invalid) != (1000, 0):
            raise ValueError("Evidence assumes the documented uint16 encoding")
        X, keys, ok, measured, cal, legacy = read_gt(trial, names, FRAMES, .01)
        with np.load(pp, allow_pickle=False) as data:
            visibility = data["vis"][0]
        # Metadata and pose3d.npz are shared scene files; no raster is opened
        # under any camera other than the selected task partition.
        emit(cell_fp, dict(kind="provenance", scene=scene, views=names,
                           h4a_sha256=digest(SCRIPTS / "h4a.py"), metadata_sha256=digest(mp),
                           pose3d_sha256=digest(pp), depth_scale=scale, depth_invalid=invalid,
                           quantiles=Q, legacy_gate=check_projection(legacy),
                           diagnostic_constants=dict(legacy_center_atol=.01,large_tail=1.,range3_edge=1.,
                               strict_smooth_span=.020,strict_smooth_center_abs=.1,worker_ray_fraction=.99,
                               worker_range_max=1000.),
                           bracket_notes="Four sampled slots; clamped coordinates may repeat. Low/high spans are descriptive, not semantic segmentation.",
                           incomplete_support="Partial-known positive gap is heuristic; farther missing corners are unknown.",
                           audit_only=True,points_excluded_from_score=0,official_score_emitted=False))
        legacy = {(r["view"], r["frame"]): r for r in legacy}
        cams = sorted(meta["intrinsic_matrices"])
        for j, view in enumerate(names):
            K, E = cal[j]
            zcam = X @ E[:3, :3].T + E[:3, 3]
            cam = zcam @ K.T
            if K[0, 1] != 0 or K[1, 0] != 0 or not np.allclose(K[2], (0, 0, 1)):
                raise ValueError("Pixel-center ray factor assumes zero skew and pinhole intrinsics")
            for frame in FRAMES:
                fp = trial / "depth" / view / f"depth{frame:06d}.png"
                with Image.open(fp) as im:
                    raw = np.asarray(im)
                if raw.shape != (512, 512) or raw.dtype != np.uint16:
                    raise ValueError(f"Unexpected depth raster: {fp}")
                h, w = raw.shape
                declared = visibility[frame, :, cams.index(view)]
                za = zcam[frame, :, 2]
                with np.errstate(divide="ignore", invalid="ignore"):
                    uva = cam[frame, :, :2] / za[:, None]
                wnd = (np.isfinite(uva).all(1) & (uva >= 0).all(1) &
                       (uva[:, 0] <= w-1) & (uva[:, 1] <= h-1))
                pos, bounded_ray, ray = worker_support(zcam[frame])
                worker_eligible = wnd & pos & bounded_ray
                ids = np.flatnonzero(ok[frame, :, j])
                uv, z = uva[ids], za[ids]
                center = measured[frame, ids, j]
                px, py = np.floor(uv).astype(int).T
                def fetch(x, y):
                    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                    r = raw[np.clip(y, 0, h-1), np.clip(x, 0, w-1)]
                    return np.where(valid & (r != invalid), r/scale, np.nan)

                d3 = np.stack([fetch(px+dx, py+dy)
                               for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 1)
                assert np.allclose(d3[:, 4], center, equal_nan=True)
                pmin = lambda a: np.min(np.where(np.isfinite(a), a, np.inf), axis=1)
                pmax = lambda a: np.max(np.where(np.isfinite(a), a, -np.inf), axis=1)
                spread3 = np.where(np.isfinite(d3).any(1), pmax(d3)-pmin(d3), np.nan)
                x, y = np.floor(uv-.5).astype(int).T
                clamped = (x < 0) | (x >= w-1) | (y < 0) | (y >= h-1)
                ds, fac = [], []
                for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    a, b = np.clip(x+dx, 0, w-1), np.clip(y+dy, 0, h-1)
                    ds.append(fetch(a,b))
                    fac.append(np.sqrt(1 + ((a+.5-K[0,2])/K[0,0])**2 +
                                       ((b+.5-K[1,2])/K[1,1])**2))
                d2, ray_fac = np.stack(ds,1), np.stack(fac,1)
                n2 = np.isfinite(d2).sum(1)
                spread2 = np.where(n2 > 0, pmax(d2)-pmin(d2), np.nan)
                rr = .99*ray[ids]
                rmax = pmax(d2*ray_fac)
                lower_half = pmax((d2+.5/scale)*ray_fac)
                lower_step = pmax((d2+1/scale)*ray_fac)
                signed = center-z
                e = np.abs(signed)
                ratio = center/z
                high = e > 1
                eligible = worker_eligible[ids]
                known = n2 > 0
                gap_raw = np.where(known, rr-rmax, np.nan)
                gap_half = np.where(known, rr-lower_half, np.nan)
                gap_step = np.where(known, rr-lower_step, np.nan)
                raw_bad, partial, partial_raw = ray_classes(n2, eligible, gap_raw)
                half_bad, _, partial_half = ray_classes(n2, eligible, gap_half)
                step_bad, _, partial_step = ray_classes(n2, eligible, gap_step)
                n = lambda mask: int(np.count_nonzero(mask))
                row = dict(kind="frame_view", scene=scene, view=view, frame=frame,
                           input_file=str(fp.relative_to(trial)), depth_sha256=digest(fp),
                           total_tracks=len(keys), visible_declared=n(declared),
                           legal_visible=n(declared & worker_eligible),
                           nonpositive_nonfinite_or_gt1000_z_visible=n(declared & ~pos),
                           nonfinite_or_gt1000_ray_visible=n(declared & pos & ~bounded_ray),
                           out_of_worker_bounds_visible=n(declared & ~wnd & pos & bounded_ray),
                           legacy=legacy[(view,frame)],
                           raw_center_abs_quantiles=qnt(e), raw_center_signed_quantiles=qnt(signed),
                           raw_center_depth_ratio_quantiles=qnt(ratio),
                           center_error_gt1=n(high), span_3x3_gt1=n(spread3>1),
                           center_error_gt1_span_3x3_gt1=n(high & (spread3>1)),
                           span_2x2_gt1=n(spread2>1),
                           center_error_gt1_span_2x2_gt1=n(high & (spread2>1)),
                           span_2x2_le_1_center_abs_quantiles=qnt(e[spread2<=1]),
                           span_2x2_le_1_center_signed_quantiles=qnt(signed[spread2<=1]),
                           span_2x2_gt_1_center_abs_quantiles=qnt(e[spread2>1]),
                           bracket_valid_sample_slots_0_to_4=np.bincount(n2, minlength=5).tolist(),
                           bracket_clamped=n(clamped), bracket_unclamped=n(~clamped),
                           ray_only_full_support_raw_contradictions=n(raw_bad),
                           ray_only_full_support_half_step_contradictions=n(half_bad),
                           ray_only_full_support_full_step_contradictions=n(step_bad),
                           ray_only_full_support_gap_quantiles=qnt(gap_raw[eligible & (n2==4)]),
                           ray_only_partial_unknown=n(partial), ray_only_no_valid_depth=n(eligible & (n2==0)),
                           partial_known_positive_gap_raw=n(partial_raw),
                           partial_known_positive_gap_half_step=n(partial_half),
                           partial_known_positive_gap_full_step=n(partial_step),
                           segmentation_reconstructable=False)
                # Preserve all declared track IDs and projectability; keep every legacy-eligible
                # row (including invalid depths) with signed residuals and complete ray/footprint strata.
                # Numeric code arrays avoid pickled GT identifiers.
                if keys.dtype.hasobject:
                    raise ValueError("Track IDs must not require pickle")
                np.savez_compressed(out/f"{scene}_{view}_{frame:02d}.npz",
                    track_ids=keys,declared=declared,eligible=ok[frame,:,j],worker_window=wnd,positive_bounded_z=pos,
                    worker_eligible=worker_eligible,bounded_ray=bounded_ray,ray_distance=ray,
                    eligible_index=ids,uv=uv,z=z,center=center,signed_center_error=signed,bracket_depth=d2,
                    bracket_valid_count=n2,bracket_clamped=clamped,range_2x2=spread2,range_3x3=spread3,
                    ray_gap_raw=gap_raw,ray_gap_half_step=gap_half,ray_gap_step=gap_step,
                    ray_partial_unknown=partial,ray_full_support_step_contradiction=step_bad)
                flat=(n2==4)&~clamped&(spread2<=.020)
                row["full_nonborder_span_le_020"]=dict(n=n(flat),center_abs_gt_010=n(flat&(e>.1)),
                    signed_quantiles=qnt(signed[flat]),positive_gt_010=n(flat&(signed>.1)),
                    negative_lt_minus_010=n(flat&(signed<-.1)))
                row["valid_center_count"]=n(np.isfinite(center))
                sums["err"].append(e);sums["signed"].append(signed);sums["ratio"].append(ratio)
                totals["eligible"]+=len(ids);totals["declared"]+=n(declared);totals["valid_center"]+=n(np.isfinite(center))
                totals["center_error_gt1"]+=n(high);totals["center_gt1_and_range3_gt1"]+=n(high&(spread3>1))
                totals["strict_smooth_gt_01"]+=n(flat&(e>.1));totals["full_nbr_quant_contradictions"]+=n(step_bad)
                emit(cell_fp, row)
                finite = lambda v: float(v) if np.isfinite(v) else None
                missing_ids = np.flatnonzero(declared & ~worker_eligible & ~ok[frame,:,j])
                for ii in missing_ids:
                    emit(flags_fp, dict(scene=scene, view=view, frame=frame, point_index=int(ii),
                                        point_id=keys[ii].item(), projection_invalid=True,
                                        u=finite(uva[ii,0]), v=finite(uva[ii,1]), z=finite(za[ii])))
                for i in np.flatnonzero(high | raw_bad | (n2<4) | ~np.isfinite(center) |
                                         ~eligible):
                    ii = ids[i]
                    emit(flags_fp, dict(scene=scene, view=view, frame=frame, point_index=int(ii),
                        point_id=keys[ii].item(), u=float(uv[i,0]), v=float(uv[i,1]),
                        z=float(z[i]), center_z=finite(center[i]), center_error=finite(e[i]),
                        legacy_center_error_gt1=bool(high[i]), span_z_3x3=finite(spread3[i]),
                        span_z_2x2=finite(spread2[i]), bracket_depths_z=[finite(a) for a in d2[i]],
                        bracket_clamped=bool(clamped[i]), outside_worker_bounds=bool(~wnd[ii]),
                        positive_bounded_camera_z=bool(pos[ii]), center_valid=bool(np.isfinite(center[i])),
                        range_bounded_ray=bool(bounded_ray[ii]), ray_distance=finite(ray[ii]),
                        ray_only_gap=finite(gap_raw[i]), ray_only_full_support_raw_contradiction=bool(raw_bad[i]),
                        ray_only_full_support_half_step_contradiction=bool(half_bad[i]),
                        ray_only_full_support_full_step_contradiction=bool(step_bad[i]),
                        ray_partial_unknown=bool(partial[i]), partial_known_positive_gap_raw=bool(partial_raw[i]),
                        partial_known_positive_gap_full_step=bool(partial_step[i])))



        result=dict(schema="kubric-gt-audit/1",scene=scene,partition=names,
            totals=totals,raw_quantiles={k:qnt(np.concatenate(v)) for k,v in sums.items()},
            q_levels=Q,controls=controls(X,visibility,names,cams,cal,trial),
            production_gate_unchanged=True,scientific_release=False,
            explanation="Depth-only test is necessary, never sufficient; segment IDs unavailable. No model scores read. All eligible samples retained in NPZ.")
        dump(out/f"{scene}_summary.json",result)

def controls(X,vis,names,cams,cal,trial):
    """Train cameras only, preserving each independent control's changed denominator."""
    if names!=["view_0","view_1","view_2"]:
        return []
    result=[]
    for key in ("identity","camera_swapped","inverse_E","zscale_1.10","u+2_v-2","fx_1.1","center_u+.5_v+.5"):
        ratios=[];errors=[];st=dict(declared=0,retained_center=0,outside_worker_window=0,
            in_legacy_window=0,invalid_center=0,full_bracket=0,partial_or_no_bracket=0,
            ray_positive_gap_full_step_full_bracket=0)
        scale=1.1 if key=="zscale_1.10" else 1.
        for j,name in enumerate(names):
            K,E=cal[j];K=K.copy()
            if key=="camera_swapped":E=cal[(j+1)%len(cal)][1]
            if key=="inverse_E":E=np.linalg.inv(E)
            if key=="fx_1.1":K[0,0]*=1.1
            if key=="u+2_v-2":K[0,2]+=2;K[1,2]-=2
            if key=="center_u+.5_v+.5":K[:2,2]+=.5
            q=X @ E[:3,:3].T + E[:3,3]
            for f in FRAMES:
                with Image.open(trial/"depth"/name/f"depth{f:06d}.png") as im:a=np.asarray(im)
                h,w=a.shape
                xyz=q[f,vis[f,:,cams.index(name)]]
                st["declared"]+=len(xyz)
                z=xyz[:,2];uvw=xyz@K.T
                with np.errstate(divide="ignore",invalid="ignore"):uv=uvw[:,:2]/z[:,None]
                valid=(z>0)&np.isfinite(uv).all(1)&(uv>=0).all(1)
                pos,bounded,ray=worker_support(xyz)
                vendor_eligible=valid & pos & bounded & (uv<=[w-1,h-1]).all(1)
                st["outside_worker_window"]+=int((~vendor_eligible).sum())
                valid=valid&(uv<[w,h]).all(1);st["in_legacy_window"]+=int(valid.sum())
                uv,z=uv[valid],z[valid]
                ray,vendor_eligible=ray[valid],vendor_eligible[valid]
                ij=np.floor(uv).astype(int);raw=a[ij[:,1],ij[:,0]]
                st["invalid_center"]+=int((raw==0).sum()); usable=raw!=0
                errors.extend(abs(raw[usable]/1000*scale-z[usable]));ratios.extend(raw[usable]/1000*scale/z[usable])
                st["retained_center"]+=int(usable.sum())
                base=np.floor(uv-.5).astype(int);rays=[]
                for off in ((0,0),(1,0),(0,1),(1,1)):
                    u,v=np.clip(base+off,[0,0],[w-1,h-1]).T
                    depth=a[v,u]
                    fac=np.sqrt(1+((u+.5-K[0,2])/K[0,0])**2+((v+.5-K[1,2])/K[1,1])**2)
                    rays.append(np.where(depth>0,(depth.astype(float)+1)/1000*scale*fac,np.nan))
                rays=np.stack(rays,axis=1);full=np.isfinite(rays).all(1)
                st["full_bracket"]+=int(full.sum());st["partial_or_no_bracket"]+=int((~full).sum())
                consistent=full & vendor_eligible
                st["ray_positive_gap_full_step_full_bracket"]+=int(np.sum(np.max(rays[consistent],axis=1)<.99*ray[consistent]))
        result.append(dict(condition=key,**st,center_abs_quantiles=qnt(errors),
                           signed_depth_ratio_quantiles=qnt(ratios)))
    return result


def main():
    argp=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    argp.add_argument("--data",type=Path,required=True,help="MV-Kubric release root, not val/test")
    argp.add_argument("--out",type=Path,required=True,help="new independent evidence directory")
    argp.add_argument("--partition",choices=("train012","dev3"),required=True)
    a=argp.parse_args();data=a.data.resolve(strict=True)
    out=output_path(a.out,data,REPO);out.mkdir(parents=True,exist_ok=False)
    views=["view_3"] if a.partition=="dev3" else ["view_0","view_1","view_2"]
    with (out/"cells.jsonl").open("x",encoding="utf8") as cf,(out/"flags.jsonl").open("x",encoding="utf8") as ff:
        measure(cf,ff,views,data,out)


if __name__=="__main__":main()
