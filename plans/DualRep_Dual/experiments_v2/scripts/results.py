"""Read-only diagnostic visualization and descriptive H4a exports (no tuning or pass flag)."""
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from DualRep_Dual.v2.inputs import child,digest,dump,load,output_path,sha


def visualize(archive,frame,out):
    idx=load(Path(archive)/"index.json")
    records=[r for r in idx["frames"] if r["frame"]==frame]
    if len(records)!=1:raise ValueError("Missing or duplicate requested frame")
    src=child(archive,records[0]["file"])
    if sha(src)!=records[0]["sha256"]:raise ValueError("Bad field shard")
    with np.load(src,allow_pickle=False) as arr:
        xyz=arr["xyz"];S=arr["S"];n=arr["n"];eig=arr["eigen"];d=arr["weak_dimension"];r=arr["r"]
        v=arr["valid"]
    # Gray is undefined, red is a weak minimum eigenvalue; the scale is fixed across scenes.
    t=np.clip(eig[:,0]*1.5,0,1);color=np.round(255*np.stack((1-t,t,0*t),-1)).astype(int);color[~v]=128
    out=output_path(out,archive)
    with out.open("x",encoding="ascii") as f:
        f.write("ply\nformat ascii 1.0\ncomment color encodes lambda_min; gray=invalid\nelement vertex "+str(len(xyz))+"\n")
        for typ,name in [("float",c) for c in "xyz"]+[("uchar",c) for c in ("red","green","blue")]+[("float","support"),("int","cameras"),("int","weak_dim"),("float","reliability")]:
            f.write(f"property {typ} {name}\n")
        f.write("end_header\n")
        for p,c,a,b,j,e in zip(xyz,color,S,n,d,r):
            f.write(" ".join(map(str,[*p,*c,a,b,j,e]))+"\n")


def summarize(inputs,out,strata=None,cohort=None):
    out=output_path(out,*inputs,strata,cohort)
    byscene={}; totals=[]; protocols=[]; full={}; bindings={}
    if not inputs:raise ValueError("At least one frozen score archive is required")
    for directory in map(Path,inputs):
        meta=load(directory/"score.json");name=meta["scene"]
        if name in byscene or sha(directory/"tracks.csv")!=meta["rows_hash"]:
            raise ValueError("Duplicate scene or invalid scores")
        if meta["recipe_sha256"]!=digest(meta["protocol"]):raise ValueError("Invalid protocol hash")
        protocols.append(meta["protocol"]);bindings[name]=meta.get("scene_binding")
        with (directory/"tracks.csv").open(encoding="utf8",newline="") as f:
            raw=list(csv.DictReader(f))
        rows=[r for r in raw if r["mode"]=="joint" and r["epe"]]
        byscene[name]=rows
        full[name]=[r for r in raw if r["mode"] in ("","joint")]
        counts=Counter(r["status"] for r in full[name])
        totals.append(dict(scene=name,candidate_tracks=meta["total_candidate_tracks"],counts=dict(counts),
                           epe_count=len(rows),p90_epe=float(np.percentile([float(r["epe"]) for r in rows],90)) if rows else None))
    if any(x!=protocols[0] for x in protocols):
        raise ValueError("Cross-scene comparison needs identical frozen scoring protocol")
    if cohort:
        manifest=load(cohort)
        if (set(manifest)!={"schema","recipe_sha256","scenes"} or manifest["schema"]!="dualrep-h4a-cohort/1" or
            manifest["recipe_sha256"]!=digest(protocols[0]) or manifest["scenes"]!=bindings or
            any(not x or set(x)!={"inputs","calibration","trajectory","gt"} for x in bindings.values())):
            raise ValueError("Cohort is not the declared scene-specific input/GT/trajectory whitelist for this shared recipe")
    out.mkdir(parents=True,exist_ok=False)
    with (out/"by_scene_visibility.csv").open("x",newline="",encoding="utf8") as f:
        wr=csv.writer(f);wr.writerow(["scene","visible_bin","all_rows","endpoint_rows","weak_resolved","paired_wrong_resolved","weak_energy_per_dim","strong_energy_per_dim","paired_true_minus_wrong"])
        for name,rs in full.items():
            for n in [*range(5),"unknown"]:
                rr=[r for r in rs if (min(int(r["n"]),4) if r["n"] else "unknown")==n]
                use=[r for r in rr if r["status"]=="ok"]
                paired=[r for r in use if r["wrong_per_dim"]!=""]
                means=[np.mean([float(r[k]) for r in use]) if use else None for k in ("weak_per_dim","strong_per_dim")]
                wr.writerow([name,n,len(rr),sum(bool(r["epe"]) for r in rr),len(use),len(paired),*means,
                             np.mean([float(r["weak_per_dim"])-float(r["wrong_per_dim"]) for r in paired]) if paired else None])
    with (out/"by_gt_projectability.csv").open("x",newline="",encoding="utf8") as f:
        wr=csv.writer(f);wr.writerow(["scene","gt_projectable_input_count","status","binding_reason","rows"])
        for scene,rows in full.items():
            for (n,status,reason),count in sorted(Counter((r.get("gt_input_projectable",""),r["status"],r.get("binding_reason","")) for r in rows).items()):
                wr.writerow([scene,n,status,reason,count])
    baseline=["n","S","raw_contribution","residual","query_speed","occluded_inputs","depth","texture"]
    features=baseline+["lambda_min","layout_gap"]
    # Held-out scene never participates in scaling, fitting or model/threshold selection.
    def available(row):return all(row.get(k,"")!="" for k in features)
    folds=[]
    for name,rows in byscene.items():
        train=[r for nm,v in byscene.items() if nm!=name for r in v if available(r)]
        test=[r for r in rows if available(r)]
        item=dict(scene=name,train_rows=len(train),test_rows=len(test),missing_covariates=len(rows)-len(test))
        if not cohort:
            item["status"]="no_declared_frozen_cohort"
        elif len(train)<=len(features)+1 or not test:
            item["status"]="insufficient_cross_scene_support"
        else:
            for label,cols in (("counts_residual_controls",baseline),("with_layout",features)):
                X=np.asarray([[float(r[k]) for k in cols] for r in train]);Y=np.asarray([float(r["epe"]) for r in train])
                Z=np.asarray([[float(r[k]) for k in cols] for r in test]);T=np.asarray([float(r["epe"]) for r in test])
                mu=X.mean(0);scale=X.std(0);scale[scale==0]=1
                X=(X-mu)/scale;Z=(Z-mu)/scale
                X=np.column_stack((np.ones(len(X)),X));Z=np.column_stack((np.ones(len(Z)),Z))
                beta,_,rank,_=np.linalg.lstsq(X,Y,rcond=None)
                item[label]=dict(mae=float(np.abs(Z@beta-T).mean()),rank=int(rank),columns=cols)
            item["status"]="exploratory_development_only"
        folds.append(item)
    from scipy.stats import spearmanr
    trends=[]
    for name,rows in byscene.items():
        for n in range(5):
            for feature in ("lambda_min","layout_gap","residual","S"):
                pairs=[(float(r[feature]),float(r["epe"])) for r in rows if min(4,int(r["n"]))==n and r[feature]!=""]
                A=np.asarray(pairs)
                rho=float(spearmanr(A[:,0],A[:,1]).statistic) if len(A)>2 and min(np.ptp(A,axis=0))>0 else None
                trends.append(dict(scene=name,n=n,feature=feature,eligible=len(A),spearman=rho))
    dump(out/"rank_risk.json",trends)
    matched=None
    if strata:
        # Edges and combination weights must be externally frozen, never learned from confirmation outcomes.
        st=load(strata);features=["raw_contribution","depth","texture","query_speed","residual","occluded_inputs"]
        if set(st)!={"edges","weights","seed","draws"} or set(st["edges"])!=set(features) or not st["weights"]:
            raise ValueError("Expected fixed bins, joint-cell weights and bootstrap seed/draw count")
        edges={k:np.asarray(st["edges"][k],float) for k in features}
        if any(a.ndim!=1 or not np.isfinite(a).all() or np.any(np.diff(a)<=0) for a in edges.values()):
            raise ValueError("Invalid frozen strata edges")
        weights=st["weights"]
        if any(not np.isfinite(w) or w<=0 for w in weights.values()) or not np.isclose(sum(weights.values()),1):
            raise ValueError("Prespecified positive cell weights must sum to one")
        if type(st["draws"])is not int or not 100<=st["draws"]<=100000 or type(st["seed"])is not int:
            raise ValueError("Invalid resampling parameters")
        effects=[];stratified=[]
        for name,rows in full.items():
            cells={};missing=0;missing_by_status=Counter()
            for row in rows:
                if row["status"]!="ok" or not row["wrong_per_dim"] or any(row[k]=="" for k in features):
                    missing+=1;missing_by_status[row["wrong_status"] or row["status"]]+=1;continue
                key=":".join(map(str,[min(4,int(row["n"])),*[np.searchsorted(edges[k],float(row[k]),side="right") for k in features]]))
                cells.setdefault(key,[]).append([float(row["weak_per_dim"])-float(row["strong_per_dim"]),
                                                 float(row["weak_per_dim"])-float(row["wrong_per_dim"]),float(row["epe"])])
            summary={k:dict(n=len(v),means=np.mean(v,axis=0).tolist(),p90_epe=float(np.percentile(np.asarray(v)[:,2],90))) for k,v in cells.items()}
            absent=sorted(set(weights)-set(cells))
            effect=None if absent else sum(weights[k]*np.mean(cells[k],axis=0) for k in weights)
            if effect is not None:effects.append(effect)
            stratified.append(dict(scene=name,all_rows=len(rows),missing_rows=missing,missing_by_status=dict(missing_by_status),missing_prespecified_cells=absent,
                                   cells=summary,standardized=effect.tolist() if effect is not None else None))
        ci=None
        if cohort and len(effects)==len(byscene) and len(effects)>=3:
            A=np.array(effects);gen=np.random.default_rng(st["seed"])
            boot=A[gen.integers(0,len(A),(st["draws"],len(A)))].mean(1)
            ci=np.percentile(boot,[2.5,97.5],axis=0).tolist()
        matched=dict(strata_sha256=sha(strata),scenes=stratified,standardized_order=["weak_minus_strong","weak_minus_wrong","EPE"],
                     scene_bootstrap_ci95=ci,independent_scene_count=len(effects))
        dump(out/"matched_strata.json",matched)
    dump(out/"summary.json",dict(scenes=totals,cross_scene=folds,protocol=protocols[0],cohort_sha256=sha(cohort) if cohort else None,stratification="externally_frozen" if matched else "descriptive_only",hypothesis_verdict=None))
