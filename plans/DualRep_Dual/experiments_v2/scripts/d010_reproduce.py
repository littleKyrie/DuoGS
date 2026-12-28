"""D010 archive/replay. No training, downloads or historical-source edits."""
import argparse, datetime, json, os, shutil, subprocess, sys
from pathlib import Path
import actor4_import_score as a

HIST=("motion-A-safe","motion-Robust","motion-Vpres","motion-G","motion-D","motion-X","bind-A-safe-A","bind-A-safe-G")
FILES=("scores.csv","telemetry.json","score_manifest.json")
PROOF=a.V/"analysis"/"reproducibility"
REPLAY_FRAMES=[74,96,115]
# Elementwise repeatability bounds, NOT thresholds for any research claim.
LIMIT={"psnr":1e-4,"foreground_psnr":1e-4,"ssim":1e-6,"lpips":1e-6}

def require(x,why):
    if not x: raise ValueError(why)

def evidence(name,data):
    PROOF.mkdir(parents=True,exist_ok=True)
    f=PROOF/(name+".json")
    content=json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n"
    if f.exists(): require(f.read_text(encoding="utf-8")==content,"Existing proof differs "+str(f));return
    with f.open("x",encoding="utf-8",newline="\n") as out: out.write(content)

def archive():
    report=[]
    for group in HIST:
        src=a.SCORES/("score-"+group);dest=a.V/"scores"/"reused_5080"/src.name
        meta,rows,_=a.rep.read_scores(src)
        require(len(rows)==168 and meta["frames"]==list(range(74,116)) and meta["lpips"],"source protocol")
        require(all(a.sha(a.OLD/p)==h for p,h in meta["scorer"].items()),"source scorer bytes")
        require(all(r["fg_pixels"]>0 for r in rows.values()),"empty foreground")
        dest.mkdir(parents=True,exist_ok=True)
        hashes={}
        for n in FILES:
            f=dest/n
            if not f.exists():
                with (src/n).open("rb") as inf, f.open("xb") as outf:shutil.copyfileobj(inf,outf)
            require(a.sha(f)==a.sha(src/n),"archive content mismatch "+str(f))
            hashes[n]=a.sha(f)
        copy=a.rep.read_scores(dest)
        require(meta==copy[0] and rows==copy[1],"archive readback")
        report.append({"experimental_group":group,"original":str(src),"archive":str(dest),"rows":len(rows),"sha256":hashes,
            "source_run":meta["run_dir"],"checkpoint_or_joints":meta["model"]})
    evidence("archive_8_local",report)
    print("8 local scores, 1344 row keys verified against originals",flush=True)

def replay():
    archive()
    result=[]
    for group in ("A","G"):
        branch="bind-A-safe-"+group
        stored=a.V/"scores"/"reused_5080"/("score-"+branch)
        base,old,_=a.rep.read_scores(stored);run=a.LOCAL/branch
        work=a.OLD/"plans/DualRep_Dual/experiments_v2/scripts/actor4_eval.py"
        dst=PROOF/("endpoint_"+group+"_f074_096_115")
        cmd=[sys.executable,"-B","-u",str(work),"score","--inputs",str(a.BASE),"--source",str(a.SRC),"--run",str(run),
             "--joints",str(a.LOCAL/"motion-A-safe/stage1/joints"),"--checkpoint",str(run/"stage2/checkpoints/step_030000.pt"),
             "--field",str(a.LOCAL/"bind-A-safe-field"),"--warmup",str(a.LOCAL/"bind-A-safe-warm"),
             "--frames",",".join(map(str,REPLAY_FRAMES)),"--lpips","--out",str(dst)]
        if not dst.exists():
            tag=datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            with (a.V/"logs"/f"replay_{group}_{tag}.log").open("x",encoding="utf-8") as f:
                subprocess.run(cmd,cwd=a.OLD,stdout=f,stderr=subprocess.STDOUT,check=True)
        m,rows,_=a.rep.read_scores(dst)
        require(m["frames"]==REPLAY_FRAMES and len(rows)==12,"incomplete replay")
        for k in ("run_signature","model","scorer","environment","lpips","training_environment","ssim_fused","lineage","comparison_controls"):
            require(m[k]==base[k],"changed "+k)
        require(all(base["sources"]["gt"][k]==v for k,v in m["sources"]["gt"].items()),"changed GT")
        require(all(base["sources"][k]==v for k,v in m["sources"].items() if k!="gt"),"changed camera or data source")
        d={k:max(abs(row[k]-old[idx][k]) for idx,row in rows.items()) for k in LIMIT}
        require(all(r["fg_pixels"]==old[idx]["fg_pixels"] and r["image_pixels"]==old[idx]["image_pixels"] for idx,r in rows.items()),"area differences")
        require(all(d[k]<=LIMIT[k] for k in LIMIT),"replay discrepancy "+str(d))
        result.append(dict(branch=branch,frames=REPLAY_FRAMES,views=m["development"],samples=len(rows),
            source_checkpoint=m["model"]["checkpoint"],score_manifest_sha256=a.sha(dst/"score_manifest.json"),
            original_manifest_sha256=a.sha(stored/"score_manifest.json"),absolute_max_metric_difference=d,bounds=LIMIT,argv=cmd))
    evidence("replay_2_endpoints",result)
    print(json.dumps(result,ensure_ascii=True),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("archive","replay"))
    p.add_argument("--wait-for-primary",action="store_true",help="one-shot: allow primary score queue to finish first")
    args=p.parse_args()
    if args.wait_for_primary:
        import time
        import d010_remaining_scores as q
        for _ in range(360):
            if all((a.V/"scores"/arm/"import.json").is_file() for arm in a.ARMS): break
            time.sleep(5)
        else: raise TimeoutError("Five primary endpoints not all available after 30 min; no replay")
        for arm in a.ARMS:
            m,rows,_=a.rep.read_scores(a.V/"scores"/arm)
            require(len(rows)==168 and m["model"]["checkpoint"]==a.sha(a.paths(arm)[2]/"stage2/checkpoints/step_030000.pt"),"primary incomplete")
    {"archive":archive,"replay":replay}[args.action]()

