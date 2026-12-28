"""Read-only D010 archive analysis. Python >= 3.9, no rendering; optional field check uses NumPy."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

FILES = {}
FRAMES = list(range(74, 116))
ARMS = ("A-safe", "Robust", "Vpres", "G", "D", "X")
CAM = ("3.png", "37.png", "50.png", "56.png")


def raw(path):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if FILES.setdefault(str(path), digest) != digest:
        raise ValueError(f"Source changed during analysis: {path}")
    return data


def obj(p):
    return json.loads(raw(p).decode("utf-8-sig"))


def lines(p):
    return [json.loads(x) for x in raw(p).decode("utf-8-sig").splitlines() if x.strip()]


def rows(p):
    return list(csv.DictReader(io.StringIO(raw(p).decode("utf-8-sig"))))


def checked(ok, msg):
    if not ok:
        raise ValueError(msg)


def average(items):
    items = [a for a in items if a is not None]
    return mean(items) if items else None


def divide(a, b):
    return a / b if b else None


def m1(o, tables):
    synth = obj(o/"m1-geometry/m1_summary.json")
    trials = rows(o/"m1-geometry/samples.csv")
    checked(synth["files"]["samples.csv"] == FILES[str(o/"m1-geometry/samples.csv")], "M1-A file digest")
    for layout, z in synth["layouts"].items():
        records = [q for q in trials if q["layout"] == layout]
        good = [q for q in records if not q["failure"]]
        checked(len(records) == z["trials"] and len(good) == z.get("success_count", 0), layout)
        axes = {"narrow": ["dz"], "rotated": ["dy"], "ring": ["dx", "dy"]}.get(layout, [])
        total = sum(sum(float(q[k])**2 for k in ("dx","dy","dz")) for q in good)
        frac = sum(sum(float(q[k])**2 for k in axes) for q in good) / total if axes and total else None
        rmse = math.sqrt(total / len(good)) if good else None
        if frac is not None:
            checked(math.isclose(frac, z["weak_energy_fraction"], rel_tol=1e-9), f"weak energy {layout}")
        if rmse is not None:
            checked(math.isclose(rmse, z["rmse_world"], rel_tol=1e-10), f"RMSE {layout}")
        tables["m1_geometry"].append(dict(layout=layout, n=len(good), failed=len(records)-len(good), rmse=rmse,
            weak_dim=z["weak_dimension"], weak_energy=frac, null=z.get("isotropic_null_fraction"),
            checks_passed=all(z["checks"].values()), reason=z.get("reason")))

    render = obj(o/"m1-render/m1_summary.json")
    samples = rows(o/"m1-render/samples.csv")
    checked(render["files"]["samples.csv"] == FILES[str(o/"m1-render/samples.csv")], "M1-B file digest")
    by_key = defaultdict(dict)
    axes_data = defaultdict(list)
    for q in samples:
        plus, minus = [json.loads(q[k]) for k in ("squared_norm_plus","squared_norm_minus")]
        eps = float(q["epsilon_world"])
        resp = {c: (v + minus[c]) / (2*eps**2) for c, v in plus.items()}
        checked(set(resp) == {"0.png","24.png","30.png","60.png"} and
                math.isclose(mean(resp.values()), float(q["mean_view_sensitivity"]), rel_tol=1e-8, abs_tol=1e-10), "M1-B sensitivity")
        k = (int(q["frame"]),int(q["joint_id"]),float(q["epsilon_scale"]))
        checked(q["axis"] not in by_key[k], "duplicate M1 axis")
        by_key[k][q["axis"]] = resp
        axes_data[q["axis"], k[2]].append(mean(resp.values()))
    for (axis, eps), vs in sorted(axes_data.items()):
        tables["m1_axis"].append(dict(axis=axis, epsilon=eps, n=len(vs), median=median(vs)))
    for (f, slot, eps), axes in sorted(by_key.items()):
        if "weak" in axes and "strong" in axes:
            w, h = [mean(axes[ax].values()) for ax in ("weak","strong")]
            tables["m1_pairs"].append(dict(frame=f, joint_id=slot, epsilon=eps, weak=w,strong=h,
                weak_lt_strong=w<h, weak_eq_strong=w==h, ratio=divide(w,h),
                **{f"delta_weak_minus_strong_{c}":axes["weak"][c]-axes["strong"][c] for c in axes["weak"]}))
    checked(len(tables["m1_pairs"]) == render["comparable_joint_scales"] and sum(p["weak"]>p["strong"]
            for p in tables["m1_pairs"]) == render["weak_gt_strong"], "M1-B pairing")
    return dict(samples=len(samples),joint_frames=len(set(k[:2] for k in by_key)),synth_seconds=synth["seconds"],
        render_seconds=render["seconds"],render_peak_bytes=render["peak_cuda_allocated_bytes"],
        render_frames=render["frames"], source=render["source_provenance"])


def motion(host, arm, p, tables):
    run = obj(p/"run.json")
    manifest = obj(p/"stage1/manifest.json")
    rec = [obj(p/"motion"/f"frame_{f}.json") for f in FRAMES]
    curves = lines(p/"motion/curve.jsonl")
    checked([q["frame"] for q in rec] == FRAMES and rec[-1]["source"] == "terminal_no_prediction", "M2 frame grid")
    checked(sorted(q["frame"] for q in curves if "100%" in q["labels"]) == FRAMES, "M2 endpoint grid")
    pref = manifest["motion_controls"]
    post = rec[1:-1]  # predicting frame f+1, with a measured positional history
    count_keys = ("operator_changes","dx_applied_changed_rows","changed_from_measured_rows","clipped_rows",
        "neighbor_prior_rows","own_supported_rows","fallback_zero_rows","low_neighbor_mass_rows","overlong_edges",
        "insufficient_neighbor_rows","degenerate_spectrum_rows","nonfinite_velocity_rows")
    hist = {k: (sum(q[k] for q in post) if all(k in q for q in post) else None) for k in count_keys}
    def p50(k):
        return median(q[k]["p50"] for q in post if q.get(k) is not None) if any(q.get(k) for q in post) else None
    ratio = []
    for a,b in zip(post,rec[2:]):
        if a.get("dx_counterfactual_capped") is not None and b.get("fitted_minus_initial_norm"):
            val = divide(a["dx_counterfactual_capped"]["p50"], b["fitted_minus_initial_norm"]["p50"])
            if val is not None:
                ratio.append(val)
    tables["m2"].append(dict(host=host,arm=arm,n=post[0]["points"],post_frames=len(post),post_slots=sum(q["points"] for q in post),
        first_no_hist=rec[0].get("invalid_history_rows"),first_dx_rows=rec[0].get("dx_applied_changed_rows"),
        terminal_source=rec[-1]["source"], **hist, sampled=sum(bool(q.get("field_sampled")) for q in post),
        median_frame_p50_DX_world=p50("dx_counterfactual_capped"), median_frame_p50_pred_world=p50("predicted_norm"),
        median_DX_p50_over_next_fit_correction_p50=median(ratio) if ratio else None,
        seconds=rec[-1]["run_wall_seconds"],peak_bytes=max(q["cuda_peak_allocated_bytes"] for q in curves),
        graph_indices=rec[0]["fixed_indices_sha256"], graph_distances=rec[0]["fixed_distances_sha256"],
        run_signature=run["signature"]))
    for ph,lo,hi in [("all",74,115),("temporal_effect_possible",76,115),("early",74,81),("mid",82,102),("late",103,115)]:
        for tag in ("initial","wall_1s","wall_10s","wall_60s","10%","50%","100%"):
            batch = [q for q in curves if lo <= q["frame"] <= hi and tag in q["labels"]]
            if not batch:
                continue
            tables["m2_fit_curves"].append(dict(host=host,arm=arm,phase=ph,probe=tag,n=len(batch),
                mean_train_mae=mean(q["train_rgb_mae"] for q in batch), mean_train_mse=mean(q["train_rgb_mse"] for q in batch),
                mean_frame_wall_s=mean(q["wall_seconds"] for q in batch)))
    return pref


def view_scores(arm, p, tables):
    data = rows(p/"scores.csv")
    by = {(int(q["frame"]),q["camera"]):q for q in data}
    checked(len(data)==168 and set(by)==set(itertools.product(FRAMES,CAM)), "internal development grid")
    for cam in CAM:
        for ph,lo,hi in [("all",74,115),("early",74,81),("mid",82,102),("late",103,115)]:
            batch = [by[f,cam] for f in range(lo,hi+1)]
            worst = min(batch,key=lambda q:float(q["psnr"]))
            tables["views_5080_original"].append(dict(arm=arm,cam=cam,phase=ph,n=len(batch),
                **{k:mean(float(q[k]) for q in batch) for k in ("psnr","foreground_psnr","ssim","lpips")},
                worst_psnr=float(worst["psnr"]), worst_frame=int(worst["frame"])))


def binding(host, arm, p, warm, field, tables):
    run, index, receipt, wr = obj(p/"run.json"),obj(field/"index.json"),obj(field/"binding_receipt.json"),obj(warm/"warmup.json")
    exp = run["experiment"]
    checked(exp["field_index"] == receipt["index_sha256"] == FILES[str(field/"index.json")] and
            index["warm_sha"] == wr["sha256"] == receipt["warm_sha"] == exp["warm_sha"], "M3 warm/field lineage")
    logs = [lines(p/f"{name}.jsonl") for name in ("binding_steps","binding_gradients","binding_rgb_gradients")]
    d, grad, rgb = logs
    expected = [501, *range(600, 30001,100)]
    checked(all([q["step"] for q in arr] == expected for arr in logs) and all(
        len(set(q["frame"] for q in group))==1 for group in zip(*logs)),"M3 log alignment")
    train = lines(p/"stage2/train_log.jsonl")
    checked([q["step"] for q in train]==expected[1:], "M3 training log grid")
    checked(len(index["records"])==42 and [q["frame"] for q in index["records"]]==FRAMES, "M3 field grid")
    bins = Counter()
    for q in index["records"]:
        vals=q["stats"]
        checked(vals["identified"]+vals["unidentified"]==vals["skin_rows"] and
            sum(vals[k] for k in ("strong_strong","weak_strong","strong_weak","weak_weak"))==vals["identified"], "M3 field partition")
        bins.update({k:v for k,v in vals.items() if type(v) is int})
    tables["m3_field"].append(dict(host=host,arm=arm,field_sha=exp["field_index"],field_sum_s=sum(q["seconds"] for q in index["records"]),**bins))
    n=sum(q["slots"] for q in d)
    vals=dict(host=host,arm=arm,baseline_operator=exp["group"],warm=wr["sha256"],field=exp["field_index"],
        signature=run["signature"],first_frame=d[0]["frame"],sampled_steps=len(d),distinct_sampled_frames=len({q["frame"] for q in d}),
        slots=n,nonzero_arm_steps=sum(q["arm_minus_a_active_rows"]>0 for q in d),
        first_zero_arm_step=d[0]["arm_minus_a_active_rows"]==0,
        **{k:sum(q[k] for q in d) for k in ("arm_minus_a_active_rows","active_d_minus_a_rows","d_minus_x_active_grad_rows","mapped_d_minus_x_rows","zero_baseline_rows")},
        **{f"mean_{k}":average(q[k] for q in d) for k in ("gate_mean","active_fraction","K_norm_mean","delta_K_mean","dual_low_fraction",
            "valid_mapping_fraction","changed_direction_fraction","saturated_component_fraction","bound_offset_ratio_mean","adjacent_local_residual_change_mean")},
        max_bound_offset_ratio=max(q["bound_offset_ratio_max"] for q in d),
        median_arm_delta_over_native=median(q["arm_minus_a_grad_norm"]/q["baseline_grad_norm"] for q in d if q["baseline_grad_norm"]),
        median_arm_delta_over_total=median(q["arm_minus_a_grad_norm"]/g["total_offset_grad_norm"] for q,g in zip(d,grad) if g["total_offset_grad_norm"]),
        median_dx_over_native=median(q["d_minus_x_grad_norm"]/q["baseline_grad_norm"] for q in d if q["baseline_grad_norm"]),
        median_dx_over_total=median(q["d_minus_x_grad_norm"]/g["total_offset_grad_norm"] for q,g in zip(d,grad) if g["total_offset_grad_norm"]),
        **{k:sum(q[k] for q in rgb) for k in ("components","saturated_components","outward_saturated_components")},
        median_world_rgb_grad=median(q["world_rgb_grad_norm"] for q in rgb),median_total_offset_grad=median(q["total_offset_grad_norm"] for q in grad),
        child_seconds=obj(p/"cache.json")["stage_seconds"],shared_warm_seconds=obj(warm/"cache.json")["stage_seconds"],
        peak_allocated_bytes=max(q["cuda_peak_allocated"] for q in train),peak_reserved_bytes=max(q["cuda_peak_reserved"] for q in train))
    tables["m3"].append(vals)
    for start,end in [(501,501),(600,5000),(5100,15000),(15100,30000)]:
        items=[(q,g,z) for q,g,z in zip(*logs) if start<=q["step"]<=end]
        tables["m3_time"].append(dict(host=host,arm=arm,first=start,last=end,n=len(items),
            gate_mean=mean(q["gate_mean"] for q,g,z in items),
            active_fraction=mean(q["active_fraction"] for q,g,z in items),
            nonzero_arm_fraction=sum(q["arm_minus_a_active_rows"] for q,g,z in items)/sum(q["slots"] for q,g,z in items),
            delta_over_total=median(q["arm_minus_a_grad_norm"]/g["total_offset_grad_norm"] for q,g,z in items),
            mean_saturated_fraction=mean(q["saturated_component_fraction"] for q,g,z in items)))



def field_arrays(directory, tables):
    """Check one 42-frame receipt from arrays, without weighting it by training draws."""
    import numpy as np

    index = obj(directory/"index.json")
    train = lines(directory.parent/"D/binding_steps.jsonl")
    per_frame = {q["frame"]:q for q in train}
    for rec in index["records"]:
        p = directory/rec["file"]
        blob = raw(p)
        checked(FILES[str(p)]==rec["sha256"], "M3 array receipt")
        with np.load(io.BytesIO(blob), allow_pickle=False) as z:
            owners = z["owner"]
            a,b = z["proj_joint"],z["proj_skin"]
            valid = z["weak_identified"]
            iou = z["view_iou"]
            jn,sn = z["joint_n"][owners],z["skin_n"]
            qj,qs = z["joint_q"][owners],z["skin_q"]
            on = z["mapping_valid"] & z["joint_valid"][owners] & z["skin_valid"] & (jn>=1) & (sn>=2)
            gate = on*qj*qs*z["skin_r"]  # strict gate, conservative switch off
            checked(math.isclose(float(np.mean(gate>0)),per_frame[rec["frame"]]["active_fraction"],abs_tol=1e-12)
                    and math.isclose(float(np.mean(gate)),per_frame[rec["frame"]]["gate_mean"],abs_tol=1e-12), "frozen gate vs logged gate")
            strength = z["B_eigen"][:,-1]
            masks = {"all":np.ones(len(owners),dtype=bool),"unidentified":~valid}
            for jweak,jlabel in ((False,"strong"),(True,"weak")):
                for sweak,slabel in ((False,"strong"),(True,"weak")):
                    label = jlabel+"_"+slabel
                    masks[label] = valid & ((a<index["support_threshold"])==jweak) & ((b<index["support_threshold"])==sweak)
            for label,m in masks.items():
                n=int(m.sum())
                if label!="all":
                    checked(n==rec["stats"][label], "field stratum count")
                eligible=m & np.isfinite(iou)
                tables["m3_linux_npz"].append(dict(frame=rec["frame"],stratum=label,n=n,on=int(np.sum(m & (gate>0))),
                    gate_sum=float(np.sum(gate[m])),iou_defined=int(eligible.sum()),iou_sum=float(np.sum(iou[eligible])),
                    iou_exactly_one=int(np.sum(eligible & (iou==1))),iou_zero=int(np.sum(eligible & (iou==0))),
                    avg_B_largest=divide(float(np.sum(strength[m])),n),joint_one=int(np.sum(m & (jn==1))),skin_lt_two=int(np.sum(m & (sn<2)))))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[4])
    ap.add_argument("--runs",type=Path)
    ap.add_argument("--with-field-arrays",action="store_true",help="Validate Linux 42-frame frozen field directly from NPZ; requires NumPy.")
    args=ap.parse_args()
    repo=args.repo.resolve()
    roots=args.runs or repo.parent/"DualRep-V2-runs"
    scene=repo/"output/DualRep_Dual/v2/actor4_bass_074_115"
    o=roots/"actor4-20261218-181524-4dbf79916cca4da9a237c2ff29a8fbe7/outputs"
    rr=roots/"actor4-5080-retry-20261222"
    inc=scene/"incoming"
    old=inc/"5090D/actor4-5090D-6060b1a5998c443da3a50c4827d4e074/outputs"
    new=inc/"5090D/actor4-5090D-d822f0b23fac45679a5e5fd1dcbd964c/outputs"
    linux=inc/"Linux3090/binding/A-safe"
    out=scene/"analysis/mechanisms"
    tables=defaultdict(list)
    m1_meta=m1(o,tables)
    for host, target, names in [("5080",o,ARMS),("5090D",old,("G","D"))]:
        controls={a:motion(host,a,target/f"motion-{a}",tables) for a in names}
        for a,b in itertools.combinations(names,2):
            result={}
            for step in ("initial","before_74","before_75"):
                l,r=controls[a]["states"][step],controls[b]["states"][step]
                checked(l.keys()==r.keys(), "M2 control keys")
                result[step+"_differences"]=";".join(sorted(k for k in l if l[k]!=r[k]))
            tables["m2_control_prefix"].append(dict(host=host,a=a,b=b,**result))
    for a in ARMS:
        view_scores("motion-"+a,rr/f"score-motion-{a}",tables)
    for a in ("A","G"):
        view_scores("bind-A-safe-"+a,rr/f"score-bind-A-safe-{a}",tables)
        binding("5080","A-safe/"+a,o/f"bind-A-safe-{a}",o/"bind-A-safe-warm",o/"bind-A-safe-field",tables)
    for a in ("D","X","D-same"):
        binding("3090","A-safe/"+a,linux/a,linux/"warmup",linux/"field",tables)
    for a in ("G","D"):
        binding("5090D",a+"/A",new/f"bind-{a}-A",new/f"bind-{a}-warm",new/f"bind-{a}-field",tables)
    if args.with_field_arrays:
        field_arrays(linux/"field",tables)
    out.mkdir(parents=True,exist_ok=True)
    for name,table in tables.items():
        with (out/f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for q in table for k in q)))
            w.writeheader()
            w.writerows(table)
    (out/("sources_with_fields.json" if args.with_field_arrays else "sources.json")).write_text(json.dumps(dict(m1=m1_meta,files=FILES),ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps({k:len(v) for k,v in tables.items()},sort_keys=True))
    print(f"{len(FILES)} source files; {out}")


if __name__=="__main__":
    main()

