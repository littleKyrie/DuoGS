"""Registered local contrasts, same-context controls and cross-domain investment."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from DualRep_Dual.utils.io import atomic_json,file_hash,object_hash
from DualRep_Dual.v3.dataset import frames,ACTOR_DEV,N3_NAMES

EDGES={'H':{('A',3),('A',1)},'H0':{('H',1),('A',0)},'S':{('A',3),('A',1)},'HS':{('H',1),('S',3),('S',1),('A',3),('A',1)},'P':{('A',3),('A',1)},'PS':{('A',3),('A',1),('P',3),('S',3),('S',1)},'G':{('H',1)},'T2':{('H',1),('Tstat',1),('Tperm',1),('Tlin',1)},'HST2':{('HS',1),('T2',1),('H',1),('Tstat',1),('Tperm',1)},'T_psd':{('H',1),('T2',1),('Tstat',1),('Tperm',1)},'Tstat':{('H',1)},'Tperm':{('H',1)},'Tlin':{('H',1)}}
# Only these mechanisms have complete registered two-public-scene native arms.
N3_PRIMARY={"H":("A",3,1),"HS":("H",1,1),"T2":("H",1,1)}
ACTOR_PRIMARY={"H":("A",1,1),"HS":("H",1,1),"T2":("H",1,1),"HST2":("HS",1,1),"T_psd":("H",1,1)}
PROTOCOL="V3-D001-R3-gates/1"
COMMON_FIELDS=("lpips","ssim","torch","device","backend","decoder","roi_policy","score_code_sha","metric_protocol")
LOCAL_FIELDS=COMMON_FIELDS+("dev_content","train_content","reference_hashes","reference_manifest_sha")
PRODUCER_FIELDS=("scene","host","seed","parent_joints","warmup_sha256","placement_fingerprint","revision","code_sha")


def measures(folder):
    m=json.loads((folder/"score_manifest.json").read_text());p=folder/"scores.csv"
    sha=m.pop("sha256",None)
    if file_hash(p)!=m["file_sha"] or sha!=object_hash(m):raise ValueError("Score file/receipt hash mismatch")
    with p.open(newline="") as f:records=list(csv.DictReader(f))
    data={(int(r["frame"]),r["camera"]):r for r in records}
    if len(records)!=len(data):raise ValueError("Duplicate score keys")
    return m,data


def pair(a,b):
    am,A=measures(a);bm,B=measures(b)
    if A.keys()!=B.keys() or not A or am["step"]!=bm["step"] or am["step"] not in (15000,30000):raise ValueError("Incomplete/unmatched endpoints")
    if any(am[k]!=bm[k] for k in LOCAL_FIELDS):raise ValueError("Scoring backend/metric/reference context mismatch")
    if any(am["subject"][k]!=bm["subject"][k] for k in PRODUCER_FIELDS):
        raise ValueError("Different host/seed/parent/warmup/scene; no causal pairing")
    scene=am["subject"]["scene"];expected=list(frames(scene));cams=sorted({i[1] for i in A})
    required={n+".png" for n in (ACTOR_DEV if scene=="Bass42" else {f"cam{i:02d}" for i in range(21)}-set(N3_NAMES))}
    if set(cams)!=required:raise ValueError("Wrong frozen evaluation camera set")
    arm=am["subject"]["arm"];baseline=bm["subject"]["arm"]
    if (baseline,bm["degree"]) not in EDGES.get(arm,set()):raise ValueError("Comparison edge not registered")
    if arm in ("S","P","PS") and am["degree"]!=bm["degree"] or arm not in ("S","P","PS") and am["degree"]!=(0 if arm=="H0" else 1):raise ValueError("Incompatible readout")
    if set(A)!={(f,c) for c in cams for f in expected}:raise ValueError("Incomplete paired key set")
    def mu(data,key,cam=None):
        v=[float(row[key]) for (f,c),row in data.items() if (cam is None or c==cam) and (key!="flicker_mae" or f!=expected[0])]
        if not v or not np.isfinite(v).all():raise ValueError("Missing/nonfinite paired observation")
        return float(np.mean(v))
    def delta(k,cam=None):return mu(A,k,cam)-mu(B,k,cam)
    def ratio(v,base):
        if base<=0:raise ValueError("Zero denominator in relative guardrail")
        return v/base-1
    change=dict(psnr=delta("psnr"),lpips=delta("lpips"),ssim=delta("ssim"),flicker=ratio(mu(A,"flicker_mae"),mu(B,"flicker_mae")))
    if scene=="Bass42":
        from DualRep_Dual.v3.frozen_actor import read,REFERENCES
        frozen=read(REFERENCES)
        if am["reference_manifest_sha"]!=frozen["sha256"] or am["reference_hashes"]!=[frozen["references"][k]["files"] for k in ("duogs","ftgspp_dense")]:
            raise ValueError("Actor pair does not use frozen V1 dense reference consensus")
        if am["baseline_sha"]!=bm["checkpoint_sha"] or am["baseline_degree"]!=bm["degree"]:
            raise ValueError("Common intersection must be computed against requested baseline")
        change.update(fg=delta("fg_psnr"),cam56=delta("fg_psnr","56.png"),
            depth_p90=ratio(mu(A,"depth_p90"),mu(A,"baseline_depth_p90")),coverage=mu(A,"coverage_pct")-mu(A,"baseline_coverage_pct"),
            outer=ratio(mu(A,"outer_mse"),mu(B,"outer_mse")),interior=mu(A,"interior_mse")-mu(B,"interior_mse"))
        safe=(change["fg"]>=-.05 and change["psnr"]>=-.03 and change["cam56"]>=-.10 and change["ssim"]>=-.001
              and change["lpips"]<=.002 and change["depth_p90"]<=.02 and change["coverage"]>=-.2 and max(change["outer"],change["flicker"])<=.05)
        signal=change["fg"]>=.10 or change["depth_p90"]<=-.05
    else:
        if am["reference_manifest_sha"] is not None or am["reference_hashes"] is not None:raise ValueError("N3DV has no Actor dense reference")
        change["motion"]=delta("motion10_psnr")
        safe=change["psnr"]>=-.05 and change["lpips"]<=.002 and change["flicker"]<=.05
        signal=change["motion"]>0
    prod={k:am["subject"][k] for k in PRODUCER_FIELDS}
    shared={k:am[k] for k in COMMON_FIELDS}
    cross=dict(step=am["step"],shared=shared,revision=prod["revision"],code_sha=prod["code_sha"],gate_protocol=PROTOCOL)
    local=dict(cross=cross,producer=prod,**{k:am[k] for k in LOCAL_FIELDS if k not in COMMON_FIELDS})
    return dict(scene=scene,step=am["step"],arm=arm,baseline=baseline,baseline_readout=bm["degree"],readout=am["degree"],
        safe=safe,signal=signal,delta=change,paired_keys=len(A),seed=prod["seed"],candidate_sha=am["checkpoint_sha"],baseline_checkpoint_sha=bm["checkpoint_sha"],
        baseline_identity=object_hash(bm["subject"]),candidate_identity=object_hash(am["subject"]),producer_host=prod["host"],
        parent=prod["parent_joints"],warmup=prod["warmup_sha256"],train_content=am["train_content"],dev_content=am["dev_content"],
        reference_identity=object_hash(am["reference_hashes"]),cross_context=object_hash(cross),local_context=object_hash(local),
        score_sources=[dict(folder=str(f.resolve()),sha256=file_hash(f/"score_manifest.json")) for f in (a,b)])


def edge(r):
    return r["baseline"],r["baseline_readout"],r["readout"]


def passed(r):
    return r["safe"] and r["signal"]


def same_context(main,other,model=True):
    if (main["local_context"]!=other["local_context"] or main["cross_context"]!=other["cross_context"] or
            (model and (main["candidate_sha"]!=other["candidate_sha"] or main["candidate_identity"]!=other["candidate_identity"] or main["arm"]!=other["arm"]))):
        raise ValueError("Auxiliary contrast uses different model or scorer/data/reference/gate context")


def judge(main,second=None,controls=(),scale=None,appearance=(),psd=None):
    result=dict(main);domain=False
    local=passed(main);arm=main["arm"];scene=main["scene"]
    result["within_domain_guardrails_and_signal"]=local
    if scene!="Bass42":
        if second is not None:
            if ({scene,second["scene"]}!={"Cook50","Flame50"} or any(main[k]!=second[k] for k in ("arm","seed","cross_context")) or edge(main)!=edge(second)):
                raise ValueError("Two public comparisons have different mechanism or scorer/gate context")
            result["other_scene"]=second
            domain=(N3_PRIMARY.get(arm)==edge(main) and all(passed(r) for r in (main,second))
                and max(main["delta"]["motion"],second["delta"]["motion"])>=.10)
    elif arm in ("T2","HST2","T_psd"):
        if controls:
            if len(controls)!=2 or {r["baseline"] for r in controls}!={"Tstat","Tperm"}:raise ValueError("Missing dynamic negative controls")
            for r in controls:same_context(main,r)
            result["controls"]=list(controls)
            domain=local and ACTOR_PRIMARY[arm]==edge(main) and all(passed(r) and r["baseline_readout"]==1 for r in controls)
        if arm=="T_psd":
            domain=domain and psd is not None
            if psd is not None:
                same_context(main,psd)
                if edge(psd)!=("T2",1,1):raise ValueError("PSD named contrast requires T2 SH1")
                result["psd_control"]=psd
                domain=domain and passed(psd)
    elif arm=="HS":
        if scale is not None:
            same_context(main,scale,model=False)
            result["scale_free_control"]=scale
            domain=(local and edge(main)==ACTOR_PRIMARY["HS"] and main["delta"]["interior"]<0 and scale["arm"]=="S"
                and edge(scale)==("A",1,1) and scale["safe"] and scale["delta"]["interior"]<0)
    elif arm=="H":
        if appearance:
            if len(appearance)!=2 or {edge(r) for r in appearance}!={("A",1,1),("A",3,1)}:raise ValueError("H needs both registered A readouts")
            for r in appearance:same_context(main,r)
            if (appearance[0]["baseline_checkpoint_sha"]!=appearance[1]["baseline_checkpoint_sha"] or appearance[0]["baseline_identity"]!=appearance[1]["baseline_identity"]):
                raise ValueError("Free SH truncation must use identical A state")
            result["appearance_controls"]=list(appearance)
            domain=local and edge(main)==ACTOR_PRIMARY["H"] and all(passed(r) for r in appearance)
    else:domain=local
    result["domain_evidence_complete_and_pass"]=domain
    result["gate_protocol"]=PROTOCOL
    result["eligible_for_next_confirmation_only"]=False
    result["global_investment_status"]="local only or insufficient other-domain primary evidence"
    return result


def recheck(r):
    paths=[]
    for item in r["score_sources"]:
        p=Path(item["folder"])
        if file_hash(p/"score_manifest.json")!=item["sha256"]:raise ValueError("Adjudication source changed")
        paths.append(p)
    return pair(*paths)


def verified_decision(path):
    raw=json.loads(path.read_text());sig=raw.pop("sha256",None)
    if sig!=object_hash(raw) or raw["gate_protocol"]!=PROTOCOL:raise ValueError("Other domain decision invalid")
    rebuilt=judge(recheck(raw),recheck(raw["other_scene"]) if "other_scene" in raw else None,
        tuple(recheck(x) for x in raw.get("controls",[])),recheck(raw["scale_free_control"]) if "scale_free_control" in raw else None,
        tuple(recheck(x) for x in raw.get("appearance_controls",[])),recheck(raw["psd_control"]) if "psd_control" in raw else None)
    if any(raw.get(k)!=v for k,v in rebuilt.items() if k not in ("eligible_for_next_confirmation_only","global_investment_status")):
        raise ValueError("Other domain adjudication differs from original paired scores")
    return rebuilt


def global_gate(result,other):
    actor=result if result["scene"]=="Bass42" else other;n3=other if result["scene"]=="Bass42" else result
    if actor["scene"]!="Bass42" or n3["scene"] not in ("Cook50","Flame50") or "other_scene" not in n3:
        raise ValueError("Global requires Actor4 and exactly both public scenes")
    if ({n3["scene"],n3["other_scene"]["scene"]}!={"Cook50","Flame50"} or actor["arm"]!=n3["arm"] or actor["seed"]!=n3["seed"]
            or len({r["cross_context"] for r in (actor,n3,n3["other_scene"])})!=1):
        raise ValueError("Global requires matching mechanism, seed, scorer, backend and gates")
    # 15k is an auxiliary convergence/timeout contrast; only 30k enters the main table.
    if any(r.get("step",30000)!=30000 for r in (actor,n3,n3["other_scene"])):return False
    arm=actor["arm"]
    return bool(arm in N3_PRIMARY and ACTOR_PRIMARY[arm]==edge(actor) and N3_PRIMARY[arm]==edge(n3)==edge(n3["other_scene"])
        and actor["domain_evidence_complete_and_pass"] and n3["domain_evidence_complete_and_pass"])


def main():
    p=argparse.ArgumentParser();p.add_argument("candidate",type=Path);p.add_argument("baseline",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--second-scene",nargs=2,type=Path);p.add_argument("--dynamic-controls",nargs=4,type=Path)
    p.add_argument("--global-other",type=Path);p.add_argument("--scale-free-control",nargs=2,type=Path)
    p.add_argument("--appearance-full",nargs=2,type=Path);p.add_argument("--appearance-free",nargs=2,type=Path);p.add_argument("--psd-control",nargs=2,type=Path)
    a=p.parse_args()
    if bool(a.appearance_full)!=bool(a.appearance_free):raise ValueError("Both H controls required")
    result=judge(pair(a.candidate,a.baseline),pair(*a.second_scene) if a.second_scene else None,
        (pair(*a.dynamic_controls[:2]),pair(*a.dynamic_controls[2:])) if a.dynamic_controls else (),
        pair(*a.scale_free_control) if a.scale_free_control else None,
        (pair(*a.appearance_full),pair(*a.appearance_free)) if a.appearance_full else (),
        pair(*a.psd_control) if a.psd_control else None)
    if a.global_other:
        other=verified_decision(a.global_other);ok=global_gate(result,other)
        result["other_domain_decision_sha256"]=file_hash(a.global_other)
        result["eligible_for_next_confirmation_only"]=ok
        result["global_investment_status"]="eligible for next confirmation only" if ok else "insufficient, local-only or failed primary domain evidence"
    if a.output.exists():raise FileExistsError(a.output)
    atomic_json(a.output,dict(**result,sha256=object_hash(result)))


if __name__=="__main__":main()
