"""Freeze native commands and their byte-identified inputs. This module never starts a task."""
from functools import lru_cache
from pathlib import Path
from importlib.util import find_spec
import sys

from DualRep_Dual.v2.actor4_contract import source_protected_paths
from DualRep_Dual.v2.inputs import dump, load, output_path, provenance
from DualRep_Dual.v2.training import config_chain
import v2_queue as q

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[3]
HELD = (2,4,8,11,15,17,21,28,38,74)
TRAIN = (0,24,30,60)
DEV = (3,37,50,56)


def create(a):
    ring = a.source.resolve(strict=True)
    data = ring/"data"
    v1 = ring/"run"/"stage1"
    old = v1/"joints"
    generator = data/"roma_init_manifest.json"
    protected = source_protected_paths(data)
    raw = protected[1]
    ev = (a.eval_source or raw/"ring8").resolve(strict=True)
    if ring.name != "ring4" or not ev.samefile(raw/"ring8"):
        raise ValueError("Use --source <V1 gap2_roma_init/ring4>; eval source must be <RoMa source_dataset>/ring8.")
    if type(a.seed) is not int or not 0<=a.seed<2**32 or (a.profile != "full" and a.seed != 17):
        raise ValueError("Development and smoke lock root seed 17; full allows an explicit separate seed with a fresh plan.")
    py = a.python.resolve(strict=True)
    out = output_path(a.out_root, *protected, ev)
    plan_file = output_path(a.plan_file, *protected, ev)
    if plan_file.is_relative_to(out) or out.is_relative_to(plan_file):
        raise ValueError("Keep the plan outside fresh task outputs")
    smoke = a.profile=="smoke"
    cfg=SCRIPTS.parent/"configs"/("actor4_direction_smoke.yaml" if smoke else "actor4_direction_dev.yaml")
    frames=list(range(74,77 if smoke else 116))
    warmstep,end=(5,10) if smoke else (500,30000)
    v2=SCRIPTS/"v2.py"
    m1=SCRIPTS/"m1_diagnostics.py"
    eval_cli=SCRIPTS/"actor4_eval.py"
    base=out/"prep"
    inputs=base/"train"
    tasks=[]
    outputs={}
    configs=config_chain(cfg)
    metadata=[generator,v1/"manifest.json",data/"sparse/0/images.txt",data/"sparse/0/cameras.txt",data/"sparse/0/points3d.ply"]
    trainfiles=[data/str(f)/f"{c}.png" for f in frames for c in TRAIN]
    if not py.samefile(sys.executable):
        raise ValueError("Invoke the planner with the same interpreter as --python; cannot seal another environment")
    # Pin the actual compiled rasterizer/nearest-neighbor op and the PyTorch
    # runtime they depend on. Import discovery only: no GPU context or training.
    binary=[Path(find_spec(n).origin).resolve(strict=True)
            for n in ("diff_gaussian_rasterization._C","simple_knn._C","torch._C")]
    pkg=Path(find_spec("torch").origin).resolve().parent
    binary += [pkg/"version.py"]
    if sys.platform=="win32":
        binary += [pkg/"lib"/name for name in ("torch_cpu.dll","torch_cuda.dll","c10.dll","c10_cuda.dll")]
        runtime=list((pkg/"lib").glob("cudart*.dll"))
        if len(runtime)!=1: raise ValueError("Cannot identify the installed CUDA runtime DLL")
        binary.extend(runtime)
    else:
        raise ValueError("This Actor4 profile is currently validated only on the supplied Windows environment")
    schema=provenance()
    source_files=[ROOT/name for name in sorted(schema["files"])]
    @lru_cache(maxsize=None)
    def hashed(p):
        return q.fingerprint(str(p))
    def task(i,stage,g,cli,args,output,*,dep=(),pins=(),optional=False,cpu=False,cost="",blocked=None):
        if blocked:
            entry=[]
        else:
            entry=list(map(str,(py,"-B",cli,*args)))
        fixed=sorted(set(source_files+configs+list(pins)+([] if cpu else binary))) if not blocked else []
        inps=[dict(path=str(p),sha256=hashed(p)) for p in fixed]
        for parent in dep:
            for parent_path in outputs[parent]:
                inps.append({"path":str(parent_path),"from":parent})
        outs=[output] if output else []
        outputs[i]=outs
        row=dict(id=i,stage=stage,group=g,cwd=str(ROOT),argv=entry,deps=list(dep),inputs=inps,
                 outputs=list(map(str,outs)),optional=optional,resource="cpu" if cpu else "gpu")
        if not blocked:
            if i == "prepare": leaves = ["train/v2_inputs.json","split.json"]
            elif i in ("synthetic","perturb"): leaves = ["m1_summary.json","samples.csv"]
            elif i.startswith("motion-"): leaves = ["run.json","stage1/manifest.json","stage1/joints/index.json",f"motion/frame_{frames[-1]}.json"]
            elif i.endswith("-warm"): leaves = ["run.json","warmup.json",f"stage2/checkpoints/step_{warmstep:06d}.pt"]
            elif i.endswith("-field"): leaves = ["index.json","binding_receipt.json"]
            elif i.startswith("bind-"): leaves = ["run.json",f"stage2/checkpoints/step_{end:06d}.pt"]
            elif i.startswith("score-"): leaves = ["scores.csv","score_manifest.json"]
            elif i == "report": leaves = ["summary.json","results.csv","experiment_status.json","results.md","failures.md"]
            else: raise ValueError(f"No artifact validator for {i}")
            row["artifacts"] = [str(output/p) for p in leaves]
            row["delivery"] = {"protocol":"actor4-results/1","frames":frames,"warm":warmstep,"end":end}
        if cost: row["cost"]=cost
        if blocked: row["unavailable"]=blocked
        tasks.append(row)
        return i
    pre=task("prepare","preflight","input",v2,["actor4-prepare","--source",data,"--consumer",v1/"manifest.json",
             "--out",base,"--frames",*frames,"--split","ring4","--seed",a.seed],base,pins=metadata+trainfiles,
             cpu=True,cost=f"{len(frames)} frames x 4 training cameras; prepare concludes with input audit")
    task("synthetic","m1","geometry",m1,["synthetic","--out",out/"m1-geometry"],out/"m1-geometry",cpu=True)
    ok=(old/"index.json").is_file()
    historical=[]
    legacy_issue=None if ok else "Missing V1 Joints index; M2 independent"
    if ok:
        try:
            historical=[old/"index.json",v1/"manifest.json"]
            rows=load(old/"index.json")["frames"]
            if [r["frame"] for r in rows]!=list(range(74,116)):
                raise ValueError("Historical Actor4 archive must cover native frames 74..115")
            for r in rows:
                f=r["frame"]
                rel=f"frames/frame_{f}.pt"
                if type(f) is not int or r["file"]!=rel:
                    raise ValueError("Unexpected archive frame or filename")
                candidate=(old/rel).resolve(strict=True)
                if old.resolve() not in candidate.parents or hashed(candidate)!=r["sha256"]:
                    raise ValueError(f"Untrusted/mismatched V1 archive shard: {f}")
                historical.append(candidate)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            legacy_issue=f"Invalid historical archive: {exc}; M2 independent"
            historical=[]
    task("perturb","m1","render",m1,["perturb","--inputs",inputs,"--archive",old,"--legacy-source",v1/"manifest.json",
         "--out",out/"m1-render","--frames",*([74] if smoke else [74,94,115]),"--samples-per-frame",1 if smoke else 8,
         "--epsilon-scales",*([.1] if smoke else [.1,.3])],out/"m1-render",dep=[pre],
         pins=historical,blocked=legacy_issue)
    mouts={}
    mids={}
    def tag(g): return g.replace("+","p")
    for g in ("A-safe","Robust","V+res","G","D","X"):
        name=tag(g)
        mouts[g]=out/("motion-"+name)
        mids[g]=task("motion-"+name,"m2",name,v2,["motion-train","--inputs",inputs,"--config",cfg,"--group",g,
                "--route","F_M","--out",mouts[g]],mouts[g],dep=[pre],
                optional=smoke and g!="D",cost="15 scheduled iterations" if smoke else "30,000 + 41 x 6,000 iterations; same recipe+budget; actual graph and pre-treatment state checked separately")
    to_score=[]
    bs={}
    for jgroup in ("A-safe","G","D"):
        joint=mouts[jgroup]/"stage1"/"joints"
        pref="bind-"+jgroup
        if jgroup=="A-safe":
            groups=("A","G","D","X","D-same","U","Add")
        else:
            groups=("A","G","D")
        common=["--inputs",inputs,"--config",cfg,"--archive",joint]
        d=[pre,mids[jgroup]]
        warm=out/(pref+"-warm")
        wi=task(pref+"-warm","m3","warmup",v2,["binding-warmup",*common,"--warmup-step",warmstep,"--out",warm],
                warm,dep=d,optional=smoke and jgroup!="D",cost=f"shared A warmup once for {jgroup}, {warmstep} optimizer steps")
        fdir=out/(pref+"-field")
        fi=task(pref+"-field","m3","field",v2,["binding-field",*common,"--warmup",warm,"--out",fdir],
                fdir,dep=[*d,wi],optional=smoke and jgroup!="D",cost=f"frozen both layers x {len(frames)} frames x four cameras")
        for g in groups:
            optional=g in ("U","Add") or (jgroup!="A-safe" and g!="A")
            if smoke: optional=(jgroup,g)!=("D","D")
            gr=g if jgroup=="A-safe" else jgroup+g
            br=out/(pref+"-"+g)
            bid=task(pref+"-"+g,"m3",gr,v2,["binding-train",*common,"--warmup",warm,"--field",fdir,"--group",g,"--out",br],
                     br,dep=[*d,wi,fi],optional=optional,cost=f"{end-warmstep} additional optimizer steps")
            bs[gr]=bid
            to_score.append((bid,br,jgroup,joint,optional))
    for g in mids:
        to_score.append((mids[g],mouts[g],g,None,smoke and g!="D"))
    scores=[]
    ext=ev/"sparse/0"
    pair=[ext/(n+".bin") for n in ("images","cameras")]
    if not all(p.is_file() for p in pair): pair=[ext/(n+".txt") for n in ("images","cameras")]
    evalpins=metadata[:1]+[raw/"manifest.json"]+pair+[ev/str(f)/f"{n}.png" for f in frames for n in DEV]
    for ident,run,jg,archive,opt in to_score:
        dest=out/("score-"+ident)
        d=list(dict.fromkeys([pre,ident]+([mids[jg],"bind-"+jg+"-warm","bind-"+jg+"-field"] if archive else [])))
        extra=[] if not archive else ["--joints",archive,"--warmup",out/("bind-"+jg+"-warm"),"--field",out/("bind-"+jg+"-field"),"--checkpoint",run/"stage2/checkpoints"/f"step_{end:06d}.pt"]
        sid=task("score-"+ident,"summary",ident,eval_cli,["score","--inputs",inputs,"--source",ev,"--run",run,
                 *extra,*([] if smoke else ["--lpips"]),"--out",dest],dest,pins=evalpins,dep=d,optional=opt,
                 cost=f"{len(frames)} x 4 internal views; " + ("no LPIPS in smoke" if smoke else "LPIPS AlexNet local pinned weights required"))
        scores.append(sid)
    task("report","summary","report",eval_cli,["report","--out",out/"report"],out/"report",cpu=True)
    tasks[-1]["report_for"]=scores
    for i,why in [("m4","Relocation and additional LPIPS training not implemented; separate future milestone"),
                  ("ring8","No independent internal evaluation split frozen for ring8; do not reuse ring4 dev cameras"),
                  ("dense","Dense train-only split, normalization, initialization and scoring contract not frozen")]:
        task("unavailable-"+i,"future",i,None,[],None,optional=True,blocked=why)
    plan=dict(version=1,profile=a.profile,tasks=tasks,protected_roots=[str(p) for p in [*protected,base]])
    plan["sha256"]=q.seal(plan)
    q.validate(plan,plan_file,None)
    plan_file.parent.mkdir(parents=True,exist_ok=True)
    dump(plan_file,plan)
    print(f"Saved {len(tasks)} tasks, ring4 {len(frames)} frames, seed {a.seed}; no training. Plan: {plan_file}")
