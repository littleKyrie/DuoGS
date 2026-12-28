"""CPU-only D010: verify or rebuild the 13 primary and four auxiliary Actor4 score bundles. No renderer."""
import argparse
import csv
import itertools
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[4]
OLD = ROOT.parent / "DuoGS-v2-7a24132"
V = ROOT / "output/DualRep_Dual/v2/actor4_bass_074_115"
SCR = Path("plans/DualRep_Dual/experiments_v2/scripts")
sys.path.insert(0, str(OLD / SCR))
import actor4_eval as ev
import actor4_eval_report as native

R = ROOT.parent / "DualRep-V2-runs/actor4-5080-retry-20261222"
Q = V / "incoming/5090D/actor4-5090D-d822f0b23fac45679a5e5fd1dcbd964c/outputs"
SRC = ROOT / "data/DualGS_Dataset/4K_Actor4_Bass/actor4_bass_v1_074_115"
M = ["M."+s for s in ("A-safe","Robust","V+res","G","D","X")]
B = ["B."+s for s in ("A-safe-A","A-safe-G","A-safe-D","A-safe-X","A-safe-D-same","G-A","D-A")]
AUX = ["5090."+s for s in ("M.G","M.D","B.G-A","B.D-A")]
PATH = {g:R/("score-motion-"+g[2:].replace("V+res","Vpres")) for g in M}
PATH.update({g:R/("score-bind-"+g[2:]) if i<2 else V/"scores"/g[2:] for i,g in enumerate(B)})
PATH.update({g:Q/(("score-motion-" if ".M." in g else "score-bind-")+g.split(".")[-1]) for g in AUX})
OUT = V/"analysis/metrics"
K = ev.METRICS
F = range(74,116)
KEYS = [(f,c) for f in F for c in ev.DEV]
PHASE = [(s,[x for x in KEYS if a<=x[0]<=b]) for s,a,b in native.PHASES]
CAM = [(s,[x for x in KEYS if x[1]==s]) for s in ev.DEV]
FR = [(str(f),[(f,c) for c in ev.DEV]) for f in F]
BLOCKS = [range(s,s+6) for s in range(74,116,6)]
MAIN = M+B


def need(cond,why):
    if not cond:
        raise ValueError(why)


def dictdiff(a,b):
    return sorted(k for k in set(a)|set(b) if a.get(k)!=b.get(k))


def rows_csv(p,rows):
    with p.open("x",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_all(partial=False):
    bundles,receipt={},{}
    need(ev.REPO==OLD and Path(native.__file__).resolve().parent==OLD/SCR,"wrong archived scorer")
    for g,p in PATH.items():
        if partial and not (p/"score_manifest.json").is_file():
            continue
        if partial and p.parent == V/"scores" and not (p/"import.json").is_file():
            continue
        m,rows,_=native.read_scores(p)
        clean=g.removeprefix("5090.")
        arm=m["arm"]
        expected=("M."+arm["joints"] if arm["skins"] is None else "B."+arm["joints"]+"-"+arm["skins"])
        need(clean==expected and list(F)==m["frames"] and set(rows)==set(KEYS),f"wrong scope: {g}")
        need(all(r[k] is not None for r in rows.values() for k in K),f"NA metric requires revised protocol: {g}")
        need(m["lpips"] and native.verified_scorer(m["environment"],True),f"unverified numerical backend: {g}")
        sources,scorer,env=m["sources"],m["scorer"],m["environment"]
        base=bundles.get(M[0],(m,))[0]
        need(sources==base["sources"] and m["lpips"]==base["lpips"],f"GT/weights differ: {g}")
        if g in MAIN:
            need(m["ssim_fused"]==base["ssim_fused"] and scorer==base["scorer"] and env==base["environment"],f"score recipe/backend differs: {g}")
        if bundles:
            ref=bundles[M[0]][1]
            need(all((rows[x]["fg_pixels"],rows[x]["image_pixels"])==(ref[x]["fg_pixels"],ref[x]["image_pixels"]) for x in KEYS),f"mask/size differs: {g}")
        receipt[g]=dict(directory=str(p),manifest=ev.sha(p/"score_manifest.json"),run_signature=m["run_signature"],
            artifacts=m["artifacts"],gt_catalog=ev.digest(sources["gt"]),calibration=sources["calibration"],scorer=ev.digest(scorer),
            environment=ev.digest(env),training_environment=m.get("training_environment"),model=m["model"].get("checkpoint",m["model"]["archive"]),
            inputs=m["inputs"],source_proof=ev.digest(sources),lpips=m["lpips"],ssim_fused=m["ssim_fused"],lineage=m["lineage"],
            different_scorer_files_from_5080=dictdiff(scorer,base["scorer"]),
            different_score_environment_fields_from_5080=dictdiff(env,base["environment"]))
        if p.parent==V/"scores":
            imp=ev.load(p/"import.json")
            need(imp["manifest_sha256"]==receipt[g]["manifest"] and imp["original"]==m["inputs"] and not imp["environment_diff"],f"import receipt: {g}")
            receipt[g].update(import_sha=ev.sha(p/"import.json"),adapter=imp["adapter_sha256"])
        bundles[g]=m,rows
    base=bundles[M[0]][0]
    need(all(ev.sha(OLD/k)==h for k,h in base["scorer"].items()),"frozen scorer bytes changed")
    s=base["sources"]
    need(ev.sha(SRC/"manifest.json")==s["v1_manifest"],"V1 manifest changed")
    need(all(ev.sha(SRC/"ring8/sparse/0"/k)==h for k,h in s["calibration"].items()),"calibration bytes changed")
    need(all(ev.sha(SRC/"ring8"/k)==h for k,h in s["gt"].items()),"development RGB changed")
    prim=[bundles[g][0]["run_signature"] for g in MAIN if g in bundles]
    need(len(set(prim))==len(prim),"duplicate primary run")
    for j in ("G","D"):
        parent=bundles["5090.M."+j][0]
        child=bundles["5090.B."+j+"-A"][0]
        need(parent["run_signature"]==child["lineage"]["joints_run"] and parent["model"]["archive"]==child["lineage"]["joints_archive"],"incorrect remote parent")
        need(parent["model"]["archive"]!=bundles["M."+j][0]["model"]["archive"],"local parent status changed")
        if "B."+j+"-A" in bundles:
            local=bundles["B."+j+"-A"][0]
            need(local["run_signature"]==child["run_signature"] and local["model"]==child["model"] and local["lineage"]==child["lineage"],"not the same endpoint")
    for cohort in (B[:2],B[2:5]):
        found=[bundles[g][0]["lineage"] for g in cohort if g in bundles]
        if found:
            need(all(l==found[0] for l in found) and all(found[0].get(k) for k in ("joints_archive","joints_run","warm_sha","field_index")),"claimed common binding fork is not shared")
    if B[2] in bundles:
        a,b=[bundles[g][0]["lineage"] for g in (B[0],B[2])]
        need(a["warm_sha"]!=b["warm_sha"],"cross-host warm status changed")
        common=ROOT.parent/"DualRep-V2-runs/actor4-20261218-181524-4dbf79916cca4da9a237c2ff29a8fbe7/outputs/motion-A-safe"
        moved=V/"incoming/Linux3090/shared/motion-A-safe"
        origin=ev.load(moved/"run.json")["imported_from"]
        need(origin["signature"]==a["joints_run"] and origin["archive"]==a["joints_archive"],"Linux import does not descend from local A-safe")
        parents=[p/"stage1/joints" for p in (common,moved)]
        specs=[]
        for p,lin in zip(parents,(a,b)):
            need(ev.sha(p/"index.json")==lin["joints_archive"],"joint index no longer authenticated")
            spec=ev.load(p/"index.json"); spec.pop("metadata")
            need([r["frame"] for r in spec["frames"]]==list(F) and all(ev.sha(ev.child(p,r["file"]))==r["sha256"] for r in spec["frames"]),"joint frame bytes changed")
            specs.append(spec)
        need(specs[0]==specs[1],"Linux remapped A-safe parent differs in values or frame inventory")

    return bundles,receipt


def pairkind(a,b):
    if a in M and b in M: return "5080_motion_independent_runs"
    if a in B[:2] and b in B[:2]: return "5080_common_warm_and_field"
    if a in B[2:5] and b in B[2:5]: return "3090_common_warm_and_field"
    if a in B[-2:] and b in B[-2:]: return "5090_independent_joints_and_warms"
    if a in B and b in B: return "different_training_lineages_no_single_intervention"
    return "different_stages_not_a_single_intervention"


def compute_pairs(bundles, lookup, stage):
    summaries=[]; groups=[]; cases=[]; detail=[]; regions=[]
    for a,b in itertools.combinations(reversed(MAIN),2):
        if (a,b) in {("M.X","M.D"),("B.A-safe-X","B.A-safe-D"),("B.A-safe-D-same","B.A-safe-D")}:
            a,b=b,a  # Directly express the preregistered true-minus-wrong orientation.
        ar,br=[bundles[g][1] for g in (a,b)]
        vals={x:{k:ar[x][k]-br[x][k] for k in K} for x in KEYS}
        pair=lookup[frozenset([a,b])]
        for x,d in vals.items():
            detail.append(dict(candidate=a,reference=b,frame=x[0],camera=x[1],**d))
        def mse_parts(r):
            need(r["psnr"]<120 and r["foreground_psnr"]<120,"clipped dB cannot be inverted uniquely")
            all_mse=10**(-r["psnr"]/10)
            fg_part=(r["fg_pixels"]/r["image_pixels"])*10**(-r["foreground_psnr"]/10)
            nearwhite_part=all_mse-fg_part
            need(nearwhite_part>=0,"invalid implied mask complement MSE")
            return all_mse,fg_part,nearwhite_part
        parts=[tuple(a0-b0 for a0,b0 in zip(mse_parts(ar[x]),mse_parts(br[x]))) for x in KEYS]
        regions.append(dict(candidate=a,reference=b,n=168,mean_delta_total_mse=mean(p[0] for p in parts),
            mean_delta_foreground_contribution=mean(p[1] for p in parts),mean_delta_nearwhite_contribution=mean(p[2] for p in parts),
            n_fg_worse_nearwhite_better=sum(p[1]>0 and p[2]<0 for p in parts),n_fg_worse_total_better=sum(p[1]>0 and p[0]<0 for p in parts)))
        for k in K:
            fbar=[mean(vals[(f,c)][k] for c in ev.DEV) for f in F]
            drop_cam=[mean(v[k] for x,v in vals.items() if x[1]!=c) for c in ev.DEV]
            drop_block=[mean(v[k] for x,v in vals.items() if x[0] not in block) for block in BLOCKS]
            ds=[v[k] for v in vals.values()]; sign=-1 if k=="lpips" else 1
            summaries.append(dict(candidate=a,reference=b,metric=k,delta=mean(ds),median_pair=median(ds),
                wins=sum(d*sign>0 for d in ds),ties=sum(d==0 for d in ds),n=168,
                frame_wins=sum(d*sign>0 for d in fbar),frame_ties=sum(d==0 for d in fbar),frames=42,
                drop_camera_min=min(drop_cam),drop_camera_max=max(drop_cam),
                drop_block6_min=min(drop_block),drop_block6_max=max(drop_block),
                native_state=pair["state"],training_relation=pairkind(a,b)))
        for axis,selections in (("phase",PHASE),("camera",CAM)):
            for label,keys in selections:
                groups.append(dict(candidate=a,reference=b,axis=axis,label=label,n=len(keys),**{k:mean(vals[x][k] for x in keys) for k in K}))
        if (a in M and b in M) or (a in B and b in B):
            for mode,op in (("least_fg_delta",min),("greatest_fg_delta",max)):
                # Stable ties: first source frame and evaluation-camera order.
                x=op(KEYS,key=lambda x:vals[x]["foreground_psnr"])
                cases.append(dict(candidate=a,reference=b,case=mode,frame=x[0],camera=x[1],
                    foreground_fraction=ar[x]["fg_pixels"]/ar[x]["image_pixels"],**vals[x]))
    for p,data in (("paired_summary",summaries),("paired_strata",groups),("paired_cases",cases),("paired_rows",detail),("mse_region_attribution",regions)):
        rows_csv(stage/(p+".csv"),data)


def aux_report(bundles,stage):
    ds=[]
    def contrast(a,b,kind):
        for k in K:
            diffs=[bundles[a][1][x][k]-bundles[b][1][x][k] for x in KEYS]
            ds.append(dict(candidate=a,reference=b,relation=kind,metric=k,n=len(diffs),
                delta=mean(diffs),mean_absolute=mean(map(abs,diffs)),max_absolute=max(map(abs,diffs)),
                min_signed=min(diffs),max_signed=max(diffs)))
    for j in ("G","D"):
        b="B."+j+"-A"; m="M."+j
        contrast(b,"5090."+b,"same_checkpoint_scorehost_difference")
        contrast("5090."+b,"5090."+m,"actual_parent_to_child_both_scored_on_5090")
        contrast("5090."+m,m,"different_parent_weights_and_scorers_not_a_replay")
    contrast("5090.M.D","5090.M.G","different_parents_5090_same_scorehost")
    contrast("5090.B.D-A","5090.B.G-A","children_5090_same_scorehost")
    rows_csv(stage/"remote_crosscheck.csv",ds)


def chart(bundles,stage,names,filename):
    # Standalone vector chart; order, sizes, colors and samples are deterministic.
    colors=["#2468a2","#d35b31","#008675","#8759a6","#ca9321","#5c6d76","#b7386b"]
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1250" height="660" viewBox="0 0 1250 660">',
        '<title>Actor4: 42 frames, four development cameras averaged per frame</title>',
        '<rect width="100%" height="100%" fill="white"/><g font-family="Arial, sans-serif" fill="#192a39">',
        '<text x="60" y="34" font-size="22" font-weight="bold">Actor4 Bass | '+('Motion' if names==M else 'Binding')+' | four-camera means</text>']
    for i,g in enumerate(names):
        x=60+i*165
        parts.append(f'<line x1="{x}" y1="60" x2="{x+24}" y2="60" stroke="{colors[i]}" stroke-width="3"/><text x="{x+30}" y="65" font-size="14">{escape(g[2:])}</text>')
    for j,k in enumerate(K):
        x0=73+(j%2)*610; y0=107+(j//2)*270; w=540; h=194
        series=[[mean(bundles[g][1][(f,c)][k] for c in ev.DEV) for f in F] for g in names]
        lo=min(min(s) for s in series); hi=max(max(s) for s in series); m=(hi-lo)*.06 or .001; lo-=m;hi+=m
        xp=lambda f:x0+w*(f-74)/41
        yp=lambda v:y0+h*(hi-v)/(hi-lo)
        parts.append(f'<text x="{x0}" y="{y0-12}" font-size="16" font-weight="bold">{("FG PSNR (dB)" if k=="foreground_psnr" else "PSNR (dB)" if k=="psnr" else k.upper()+" (lower better)" if k=="lpips" else k.upper())}</text>')
        for p in range(5):
            y=y0+p*h/4; value=hi-p*(hi-lo)/4
            parts.append(f'<line x1="{x0}" y1="{y:.2f}" x2="{x0+w}" y2="{y:.2f}" stroke="#dbe3eb"/><text x="{x0-6}" y="{y+4:.2f}" text-anchor="end" font-size="11">{value:.4f}</text>')
        for f in (74,81,102,115):
            parts.append(f'<text x="{xp(f):.2f}" y="{y0+h+20}" text-anchor="middle" font-size="12">{f}</text>')
        for f in (81.5,102.5):
            parts.append(f'<line x1="{xp(f):.2f}" y1="{y0}" x2="{xp(f):.2f}" y2="{y0+h}" stroke="#7a8996" stroke-dasharray="3,4"/>')
        for i,s in enumerate(series):
            pts=" ".join(f"{xp(f):.2f},{yp(v):.2f}" for f,v in zip(F,s))
            parts.append(f'<polyline points="{pts}" stroke="{colors[i]}" fill="none" stroke-width="1.7"/>')
    parts.append('<text x="60" y="636" font-size="13">Dashed lines separate fixed phases 74-81, 82-102 and 103-115. Values are image metrics, not geometric errors.</text></g></svg>')
    (stage/filename).write_text("\n".join(parts)+"\n",encoding="utf8")


def hashes(root):
    return {p.relative_to(root).as_posix():ev.sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


def build(bundles, receipt, stage):
    need(set(bundles)==set(PATH),"incomplete score matrix")
    ev.dump(stage/"sources.json",dict(schema=1,primary=MAIN,auxiliary_only=AUX,sources=receipt))
    nd=stage/"native"
    need(native.report(SimpleNamespace(scores=[PATH[g] for g in MAIN],not_run=[],out=nd))==0,"native report failed")
    status=ev.load(nd/"experiment_status.json")
    need(status["status"]=="completed" and status["scored_runs"]==13 and not status["failed_runs"],"incomplete native report")
    report=ev.load(nd/"summary.json")
    sign2g={m["run_signature"]:g for g,(m,_) in bundles.items() if g in MAIN}
    lookup={frozenset((sign2g[x["left"]],sign2g[x["right"]])):x for x in report["pairwise_controls"]}
    need(set(lookup)==set(map(frozenset,itertools.combinations(MAIN,2))) and len(report["pairwise_controls"])==78,"missing/duplicate native pair")
    gr=[]; loci=[]
    for g,(m,rs) in bundles.items():
        for axis,selections in (("phase",PHASE),("camera",CAM),("frame",FR)):
            for label,keys in selections:
                gr.append(dict(group=g,source="auxiliary_only" if g in AUX else "primary",axis=axis,label=label,n=len(keys),
                    foreground_fraction=sum(rs[x]["fg_pixels"] for x in keys)/sum(rs[x]["image_pixels"] for x in keys),
                    **{k:mean(rs[x][k] for x in keys) for k in K}))
        for key in KEYS:
            loci.append(dict(group=g,source="auxiliary_only" if g in AUX else "primary",**rs[key]))
    for item in report["phases"]:
        g=sign2g[item["run_signature"]]
        for ph in item["phases"]:
            row=next(r for r in gr if r["group"]==g and r["axis"]=="phase" and r["label"]==ph["phase"])
            need(row["n"]==ph["n"] and all(abs(row[k]-ph[k])<1e-12 for k in K),"independent vs native mean mismatch")
    rows_csv(stage/"group_strata.csv",gr)
    rows_csv(stage/"primary_13.csv",[r for r in gr if r["source"]=="primary" and r["axis"]=="phase" and r["label"]=="all"])
    rows_csv(stage/"frame_camera.csv",loci)
    rows_csv(stage/"native_controls.csv",[dict(left=sign2g[x["left"]],right=sign2g[x["right"]],state=x["state"],reasons=";".join(x["reasons"])) for x in report["pairwise_controls"]])
    compute_pairs(bundles,lookup,stage)
    aux_report(bundles,stage)
    for gs,fn in ((M,"motion.svg"),(B,"binding.svg")):
        chart(bundles,stage,gs,fn)
    ev.dump(stage/"verified.json",dict(archive_format=1,primary_groups=len(MAIN),unique_primary_runs=len(sign2g),
        primary_rows=len(MAIN)*len(KEYS),auxiliary_groups=len(AUX),auxiliary_rows=len(AUX)*len(KEYS),
        native_pairs=len(lookup),native_states=dict(Counter(x["state"] for x in lookup.values())),
        generator_sha256=ev.sha(__file__),frozen_scorer_sha256=ev.sha(ev.__file__),files=hashes(stage)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("inspect","build","verify"),help="inspect is read-only and permits pending imports; build refuses an existing archive")
    args=parser.parse_args()
    bundles,receipt=load_all(args.mode=="inspect")
    if args.mode=="inspect":
        print("Available finished bundles:",", ".join(bundles),"; Primary",len(set(MAIN)&set(bundles)),"/13; auxiliary",len(set(AUX)&set(bundles)),"/4.")
        return
    if args.mode=="build" and OUT.exists():
        raise FileExistsError(f"archive exists: {OUT}; use verify")
    if args.mode=="verify" and not OUT.is_dir():
        raise FileNotFoundError(OUT)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".d010-metrics-",dir=OUT.parent) as tmp:
        stage=Path(tmp)/"metrics"
        stage.mkdir()
        build(bundles,receipt,stage)
        if args.mode=="verify":
            actual,expected=hashes(stage),hashes(OUT)
            need(actual==expected,"rebuilt bytes differ: "+str(dictdiff(actual,expected)))
            print(f"Verified exact reconstruction of {len(actual)} files; 13 primary / 4 auxiliary / 78 native pairs.")
        else:
            # Same-volume Windows rename fails if another process publishes first.
            stage.rename(OUT)
            print("Published verified archive:",OUT)


if __name__=="__main__":
    main()

