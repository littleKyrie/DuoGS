"""Explicit stage selection, fixed worktree, and bounded in-place retry for V2.
No dependency expansion. No training unless 'train --run' is explicitly selected.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

from v2_queue import atomic, checked, exclusive, fingerprint, now, read, resource_guard, seal

SCRIPTS = Path("plans/DualRep_Dual/experiments_v2/scripts")
TRAIN = {"train","motion-train","binding-warmup","binding-field","binding-train"}
RESUME = TRAIN-{"binding-field"}
# Native crashes only, not generic exit 1, deployment failures or numerical errors.
TRANSIENT_WIN = {0xC0000005, 0xC0000374}
TRANSIENT_POSIX = {-signal.SIGSEGV, -signal.SIGBUS} if os.name!="nt" else set()
BAD_TAIL = (b"floatingpointerror", b"nonfinite", b"non-finite", b"out of memory",
            b"no space left", b"disk full", b"keyboardinterrupt", b"modulenotfounderror",
            b"dll load failed", b"arithmeticerror", b"traceback (most recent call last)")
SAFE_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}\Z")
HASH = re.compile(r"[0-9a-f]{40}\Z")
TEST = re.compile(r"DualRep_Dual\.tests\.test_[a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+){0,2}\Z")


def need(cond,msg):
    if not cond:
        raise ValueError(msg)


def git(worktree,*args):
    return subprocess.check_output(["git","-C",str(worktree),*args],text=True,encoding="utf8").strip()


def frozen(main,worktree,revision):
    need(HASH.fullmatch(revision),"use a full resolved Git commit")
    need(main!=worktree and not(worktree.is_relative_to(main) or main.is_relative_to(worktree)),
         "use a separate nonnested worktree")
    need(Path(git(worktree,"rev-parse","--show-toplevel")).samefile(worktree),"worktree root required")
    refs=[Path(git(p,"rev-parse","--path-format=absolute","--git-common-dir")) for p in (main,worktree)]
    need(refs[0].samefile(refs[1]),"worktree belongs to another repository")
    need(git(worktree,"rev-parse","HEAD")==revision and git(worktree,"rev-parse","--abbrev-ref","HEAD")=="HEAD",
         "expected requested detached revision")
    need(not git(worktree,"status","--porcelain","--untracked-files=normal"),
         "isolated worktree must be clean; commit reviewed edits before freezing")


def python_path(main):
    p=main/".venv"/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    need(p.is_file(),"main repository .venv interpreter missing")
    return p


def tasks(path,base):
    rec=read(path)
    need(isinstance(rec,list) and rec,"expected nonempty local JSON task list")
    ids=set(); outputs=set()
    for t in rec:
        need(set(t)=={"id","kind","args","out"} and SAFE_ID.fullmatch(t["id"]) and not Path(t["id"]).is_reserved(),"invalid task shape/id")
        need(t["id"].lower() not in ids,"duplicate task id"); ids.add(t["id"].lower())
        av=t["args"]; kind=t["kind"]
        need(isinstance(av,list) and av and all(isinstance(x,str) and "\0" not in x for x in av),"invalid argument vector")
        need(not any(x.startswith("--out") or x.startswith("--resume") for x in av),"dispatcher owns output and resumption flags")
        if kind=="test":
            need(t["out"] is None and all(TEST.fullmatch(x) for x in av),"explicit test modules/classes only")
            continue
        need(kind in ("train","score","summarize"),"unknown stage")
        if kind=="train": need(av[0] in TRAIN,"train action must be native V2")
        else: need(av[0]=="score" if kind=="score" else av[0]=="report","use native actor4 score/report")
        rel=Path(t["out"]); dest=checked(str(base/rel))
        need(not rel.is_absolute() and ".." not in rel.parts and dest!=base and dest.is_relative_to(base) and dest.relative_to(base).parts[0]!="dispatch",
             "output must be a dedicated relative directory under the scene")
        need(not any(dest==o or dest.is_relative_to(o) or o.is_relative_to(dest) for o in outputs),"overlapping outputs")
        outputs.add(dest)
        t["out"]=str(dest)
    return rec


def native_argv(py,w,task):
    prefix=[str(py),"-B","-u"]
    if task["kind"]=="test":
        return prefix+["-m","unittest",*task["args"]]
    path=w/SCRIPTS/("v2.py" if task["kind"]=="train" else "actor4_eval.py")
    need(path.is_file(),f"missing entry: {path}")
    return prefix+[str(path),*task["args"],"--out",task["out"]]


def opts(av,k):
    return [av[i+1] for i,x in enumerate(av[:-1]) if x==k]


def require_input_args(task):
    # Validate named native file/directory arguments without guessing --flag=value aliases.
    names={"--inputs","--config","--archive","--warmup","--field","--run",
           "--source","--joints","--checkpoint","--scores"}
    av=task["args"]
    need(not any(x.startswith("--") and "=" in x for x in av),"use separate option/value tokens")
    p={k:[checked(x) for x in opts(av,k)] for k in names}
    for k in names-{"--scores"}:
        need(len(p[k])<=1,f"duplicate {k}")
    for paths in p.values():
        for x in paths:
            need(x.exists(),f"missing declared input, no dependency will launch: {x}")
            out=Path(task["out"])
            need(not(x==out or x.is_relative_to(out) or out.is_relative_to(x)),f"overlapping input/output: {x}")
    # Native parser enforces mandatory argument presence and complete scientific constraints.
    return p


def run_child(argv,cwd,logdir,entry,save,env,grace,leases=()):
    logdir.mkdir(parents=True,exist_ok=False)
    launch={}
    if os.name=="nt":
        launch["creationflags"]=subprocess.CREATE_NEW_PROCESS_GROUP
        if leases:
            si=subprocess.STARTUPINFO()
            si.lpAttributeList={"handle_list":[x for x in leases if x]}
            launch["startupinfo"]=si
    else: launch["start_new_session"]=True
    with (logdir/"stdout.log").open("xb") as so,(logdir/"stderr.log").open("xb") as se:
        child=subprocess.Popen(argv,cwd=cwd,env=env,stdout=so,stderr=se,shell=False,**launch)
        entry.update(pid=child.pid,state="running");save()
        try:
            return child.wait()
        except BaseException:
            # Graceful group interruption first. Never target any process outside this child group.
            if child.poll() is None:
                try:
                    if os.name=="nt": os.kill(child.pid,signal.CTRL_BREAK_EVENT)
                    else: os.killpg(child.pid,signal.SIGINT)
                    child.wait(timeout=grace)
                except (OSError,subprocess.TimeoutExpired):
                    # Fail closed. Do not hard-kill a possibly writing trainer.
                    entry.update(state="stop_pending",reason="grace period expired; inspect process tree")
                    save()
                    raise RuntimeError("child may still be writing; inspect PID and descendants before further work")
            entry.update(state="manual_stop",code=child.returncode);save()
            raise


def tail(logdir):
    result=b""
    for p in (logdir/"stderr.log",logdir/"stdout.log"):
        with p.open("rb") as f:
            f.seek(max(0,f.seek(0,2)-32768)); result+=f.read().lower()
    return result


def retry_exit(code,logdir):
    return (code&0xFFFFFFFF in TRANSIENT_WIN if os.name=="nt" else code in TRANSIENT_POSIX) and not any(x in tail(logdir) for x in BAD_TAIL)


def inspect_training(py,w,out):
    if not out or not out.is_dir():
        return dict(state="unsupported",progress=None)
    env=os.environ.copy();env["CUDA_VISIBLE_DEVICES"]="";env["PYTHONIOENCODING"]="utf-8"
    code="from DualRep_Dual.v2.resume import inspect; import json,sys; from pathlib import Path; print(json.dumps(inspect(Path(sys.argv[1]))))"
    result=subprocess.check_output([str(py),"-B","-c",code,str(out)],cwd=w,env=env,text=True,encoding="utf8")
    value=json.loads(result)
    need(value["state"] in ("complete","recoverable","unsupported"),"invalid native resume inspection state")
    return value


def verify_contract(t):
    """CPU-only native dependency and result authentication; imports selected checkout."""
    from pathlib import Path
    from DualRep_Dual.v2.inputs import child,digest,load,sha,verify
    from DualRep_Dual.v2.training import config_chain
    from DualRep_Dual.utils.config import load_config
    from DualRep_Dual.v2.intervention import warm_record
    av=t["args"]; out=Path(t["out"])
    def opt(k,default=None):
        return av[av.index(k)+1] if k in av else default
    def need(x,what):
        if not x:
            raise ValueError("Changed or mismatched "+what+"; preserve existing result and select a new experiment ID/output")
    def signed(p):
        m=load(Path(p)/"run.json"); sig=m.pop("signature")
        need(sig==digest(m),"run signature")
        return m,sig
    def prepared(actor):
        p=Path(opt("--inputs"))
        if actor:
            from DualRep_Dual.v2.actor4_contract import verified
            return verified(p)
        return verify(p)
    def archive(p,wanted):
        from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
        a=load_joint_trajectory(p)
        need(a.index_hash==wanted,"joint archive index")
        a.verify_integrity()
    def field(p,index,seal,ws,m,h,route):
        p=Path(p); need(sha(p/"index.json")==index,"field index")
        need(load(p/"binding_receipt.json")==dict(index_sha256=index,warm_sha=seal["sha256"],
            warm_signature=ws,inputs=digest(m),archive=h,route=route),"field receipt")
        for r in load(p/"index.json")["records"]:
            need(sha(child(p,r["file"]))==r["sha256"],"field shard "+r["file"])
    def training_config(record,m):
        cfgp=Path(opt("--config"))
        chain=config_chain(cfgp)
        need(sorted(sha(p) for p in chain)==sorted(record["configuration_files"].values()),"configuration inheritance chain bytes")
        spec=m["spec"];frames=spec["frames"];step=frames[1]-frames[0] if len(frames)>1 else 1
        # Match native execute's overrides, but a relocated directory spelling alone is not a numerical change.
        # The exact prepared manifest and every declared prepared file have already been authenticated.
        root=Path(opt("--inputs")).resolve()
        overrides=dict(data=dict(source_path=str(root),format="transforms",frame_st=frames[0],
            frame_step=step,frame_ed=frames[-1]+step,fps=spec["fps"],white_background=spec["background"]=="white",
            eval=False,ply_path=str(root/"points3d.ply"),allow_random_init=False))
        cfg=load_config(cfgp,overrides)
        cfg.memory.mapping_cache_frames=max(2,cfg.memory.mapping_cache_frames)
        if record["stage"]=="skins":
            need(cfg.train.seed==record["seed_record"]["requested_train_seed"],"requested Skins seed")
            cfg.train.seed=m["streams"]["skins_seed"]
        value=cfg.state()
        for k in ("source_path","ply_path"):
            value["data"][k]=record["config"]["data"][k]
        need(value==record["config"],"effective training configuration")
        need(m["streams"]==record["streams"],"random streams")
    if t["kind"]=="train":
        is_field=av[0]=="binding-field"
        if is_field:
            record,ws,_,seal=warm_record(opt("--warmup"))
        else:
            record,_=signed(out)
        m=prepared(av[0]!="train")
        need(digest(m)==record["inputs"],"prepared input manifest")
        training_config(record,m)
        if record["archive"] is not None:
            archive(opt("--archive"),record["archive"])
        exp=record.get("experiment") or {}
        if is_field:
            idx=sha(out/"index.json")
            field(out,idx,seal,ws,m,record["archive"],opt("--route","F_M"))
            from actor4_artifacts import verify_delivery
            verify_delivery(dict(id="dispatch-field",delivery={"protocol":"actor4-results/1","frames":m["spec"]["frames"]},outputs=[str(out)],argv=av))
        elif av[0]=="binding-train":
            need(exp["kind"]=="binding-child" and exp["group"]==opt("--group") and
                 exp["route"]==opt("--route","F_M") and exp["gate"]==opt("--gate","strict") and
                 exp["conservative"]==("--conservative" in av),"binding arm")
            parent,ws,_,seal=warm_record(opt("--warmup"))
            need(ws==exp["warm_signature"] and seal["sha256"]==exp["warm_sha"] and parent["inputs"]==record["inputs"] and parent["archive"]==record["archive"],"warmup parent")
            field(opt("--field"),exp["field_index"],seal,ws,m,record["archive"],exp["route"])
        elif av[0]=="motion-train":
            need(record["stage"]=="joints" and exp==dict(kind="motion",group=opt("--group"),route=opt("--route","F_M")),"motion arm")
        elif av[0]=="binding-warmup":
            need(record["stage"]=="skins" and exp==dict(kind="binding-warmup",group="A",warmup_step=int(opt("--warmup-step"))),"warmup boundary")
        else:
            need(record["stage"]==opt("--stage") and record["mode"]==opt("--mode","A-safe") and
                 record["cache_mib"]==int(opt("--cache-mib","256")) and not exp,"ordinary training recipe")
    elif t["kind"]=="score":
        from actor4_eval_report import read_scores
        m,rs,_=read_scores(out);run=Path(opt("--run"));record,sig=signed(run)
        current=prepared(True)
        need(sig==m["run_signature"] and digest(current)==m["inputs"]==record["inputs"],"scored training run or prepared manifest")
        fs=[int(x) for x in opt("--frames").split(",")] if "--frames" in av else list(range(record["config"]["data"]["frame_st"],record["config"]["data"]["frame_ed"],record["config"]["data"]["frame_step"]))
        need(m["frames"]==fs and bool(m["lpips"])==("--lpips" in av),"score frame/lpips protocol")
        source=Path(opt("--source"))
        sources=m["sources"]
        need(sha(source.parent/"manifest.json")==sources["v1_manifest"],"V1 split manifest")
        need(all(sha(child(source/"sparse/0",k))==h for k,h in sources["calibration"].items()),"scorer calibration")
        need(all(sha(child(source,k))==h for k,h in sources["gt"].items()),"development GT bytes")
        archive(opt("--joints") if "--joints" in av else run/"stage1/joints",m["model"]["archive"])
        if "--checkpoint" in av:
            need(m["model"]["checkpoint"]==sha(Path(opt("--checkpoint"))),"scored checkpoint")
            parent,parent_sig=signed(Path(opt("--joints")).parents[1])
            need(parent_sig==m["lineage"]["joints_run"] and parent["stage"]=="joints","scored Joints parent")
            if "--warmup" in av:
                _,ws,_,seal=warm_record(opt("--warmup"))
                exp=record["experiment"]
                need(ws==exp["warm_signature"] and seal["sha256"]==m["lineage"]["warm_sha"],"scored warmup parent")
                field(opt("--field"),m["lineage"]["field_index"],seal,ws,current,m["model"]["archive"],exp["route"])
        else:
            need(all(sha(run/"stage1/track/ckt"/f"point_cloud_{f}.ply")==h for f,h in m["model"]["ply"].items()),"scored Joints PLY")
    elif t["kind"]=="summarize":
        from actor4_eval_report import read_scores
        status=load(out/"experiment_status.json");report=load(out/"summary.json")
        need(status["status"]=="completed" and status["report_generated"] and not status["failed_runs"],"report status")
        expected={}
        for i,x in enumerate(av):
            if x=="--scores":
                p=Path(av[i+1]); m,_,_=read_scores(p)
                need(m["run_signature"] not in expected,"duplicate score run")
                expected[m["run_signature"]]=sha(p/"score_manifest.json")
        actual={x["run_signature"]:x["score_manifest_sha256"] for x in report["phases"]}
        need(expected==actual and len(expected)==status["scored_runs"]==len(report["phases"]),"summary source score receipts")


def verify_contract_child(py,w,t):
    import inspect
    env=os.environ.copy();env["CUDA_VISIBLE_DEVICES"]="";env["PYTHONIOENCODING"]="utf-8"
    # Use this dispatcher's verifier against the explicit frozen checkout's native implementation.
    # No trainer execution or CUDA setup occurs in the child.
    script=("import sys,json\nfrom pathlib import Path\n"
            "root=Path.cwd();sys.path[:0]=[str(root/'plans/DualRep_Dual/experiments_v2/scripts'),str(root)]\n"
            +inspect.getsource(verify_contract)+"\nverify_contract(json.loads(sys.argv[1]))\n")
    subprocess.run([str(py),"-B","-c",script,json.dumps(t)],cwd=w,env=env,check=True)


def verify_native(py,w,t,recorded=None):
    """Authenticate current declared dependencies and the exact published artifact."""
    if t["kind"]=="test":return None
    dest=Path(t["out"])
    need(dest.is_dir(),f"no output for completed task: {dest}")
    if t["kind"]=="train" and t["args"][0] in RESUME:
        info=inspect_training(py,w,dest)
        need(info["state"]=="complete","native completion check failed: "+str(info))
    verify_contract_child(py,w,t)
    # Terminal marker hashes the checked training results; other receipts pin the whole product.
    # Reuse hashes only declared input files/parents plus final products, not all saved training steps.
    actual=fingerprint(str(dest/"training_complete.json" if t["kind"]=="train" and t["args"][0] in RESUME else dest))
    if recorded is not None:
        need(actual==recorded,"completed artifact was changed; no automatic overwrite")
    return actual


def progress_advanced(old,current):
    if old==current:return False
    if old is None:return True
    if not isinstance(old,dict) or not isinstance(current,dict):return False
    if "step" in old and "step" in current:return current["step"]>old["step"]
    if {"frame","iteration","phase"}<=old.keys() and {"frame","iteration","phase"}<=current.keys():
        a=(old["frame"],old["iteration"]);b=(current["frame"],current["iteration"])
        return b>a or (b==a and current["phase"]=="frame_complete" and old["phase"]!="frame_complete")
    return False


def dispatch_one(t,py,w,revision,base,args):
    out=Path(t["out"]) if t["out"] else None
    task_root=base/"dispatch"/t["id"]
    task_root.mkdir(parents=True,exist_ok=True)
    journal=task_root/"state.json"
    env=os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"]="1"
    env["PYTHONIOENCODING"]="utf-8"
    if t["kind"] in ("test","summarize"):
        env["CUDA_VISIBLE_DEVICES"]=""
    elif args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"]=args.gpu
    signature=seal(dict(task=t,worktree=str(w),revision=revision,entry=native_argv(py,w,t),
                       executable=fingerprint(str(py)),device=env.get("CUDA_VISIBLE_DEVICES")))
    with exclusive(task_root/"dispatch.lock"):
        # One conservative host lease, regardless of GPU selection/aliases; shared with the old queue.
        from contextlib import ExitStack
        with ExitStack() as stack:
            leases=[]
            if t["kind"] in ("train","score"):
                leases.append(stack.enter_context(resource_guard("gpu")))
            if out:
                leases.append(stack.enter_context(resource_guard("output:"+os.path.normcase(str(out)))))
                require_input_args(t)
            if journal.exists():
                state=read(journal)
                need(state["signature"]==signature,"task id bound to different command/revision/device")
                need(not state["attempts"] or state["attempts"][-1]["state"] not in ("running","stop_pending","launching"),
                     "unclean dispatcher stop; inspect PID/descendants and preserve journal before manual recovery")
            else:
                state=dict(signature=signature,created=now(),task=t,attempts=[],state="pending")
            def save():
                state["updated"]=now();atomic(journal,state)
            if out and state["state"]=="completed":
                verify_native(py,w,t,state["artifact_sha256"])
                print("Verified complete, skip:",t["id"],flush=True);return
            if out and out.exists() and not state["attempts"]:
                raise ValueError("existing output is not owned by this journal; verify source separately, do not adopt or overwrite")
            if out and out.exists() and not (t["kind"]=="train" and t["args"][0] in RESUME):
                raise ValueError("non-resumable incomplete or existing output: inspect, no overwrite")
            if out and out.exists() and (out/"training_complete.json").exists():
                raise ValueError("completion marker without successful journal; inspect before resuming")
            retries=0; old=None; no_progress=0
            while True:
                argv=native_argv(py,w,t)
                if out and out.exists():
                    info=inspect_training(py,w,out)
                    need(info["state"]=="recoverable" and info.get("progress") is not None,"no safe recoverable state: "+str(info))
                    argv.append("--resume-in-place")
                # Score/report do not call training, and a test always runs anew.
                runlog=task_root/f"attempt_{len(state['attempts'])+1:04d}"
                entry=dict(state="launching",argv=argv,log=str(runlog),start=now(),resume_in_place="--resume-in-place" in argv)
                state["attempts"].append(entry);state["state"]="active";save()
                rc=run_child(argv,w,runlog,entry,save,env,args.grace_seconds,leases)
                entry.update(state="exited",code=rc,finished=now());save()
                if rc==0:
                    try:
                        state["artifact_sha256"]=verify_native(py,w,t)
                    except Exception as exc:
                        state.update(state="failed",reason="output verification failed: "+str(exc));save();raise
                    state.update(state="completed"); state.pop("reason",None);save();return
                state.update(state="failed",reason="native exit "+str(rc));save()
                if not (args.auto_resume and t["kind"]=="train" and t["args"][0] in RESUME and
                        out.exists() and (out/"run.json").is_file() and retry_exit(rc,runlog)):
                    raise RuntimeError(state["reason"]+"; no automatic recovery")
                info=inspect_training(py,w,out)
                current=info.get("progress") if info["state"]=="recoverable" else None
                if retries and not progress_advanced(old,current): no_progress+=1
                else: no_progress=0
                if not current or no_progress>=args.max_same or retries>=args.max_retries:
                    raise RuntimeError("automatic recovery stopped: absent checkpoint, unchanged checkpoint boundary, or retry budget exhausted")
                old=current;retries+=1
                print("Retry explicitly allowed native crash",rc,"in",out,flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("stage",choices=("train","score","summarize","test"))
    for k in ("main","worktree","revision","scene","tasks"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--id",action="append",required=True,help="exact task ID; repeat only for same stage")
    p.add_argument("--run",action="store_true",help="without this flag, preview only")
    p.add_argument("--auto-resume",action="store_true")
    p.add_argument("--gpu",help="select a single device; all managed GPU work shares one conservative host lease")
    p.add_argument("--max-retries",type=int,default=3)
    p.add_argument("--max-same",type=int,default=1)
    p.add_argument("--grace-seconds",type=int,default=30)
    args=p.parse_args(argv)
    need(0<=args.max_retries<=20 and 1<=args.max_same<=20 and 1<=args.grace_seconds<=600,"invalid bounded retry controls")
    need(not args.auto_resume or args.stage=="train","auto-resume applies only to training")
    need(args.gpu is None or re.fullmatch(r"[0-9]+|GPU-[0-9a-fA-F-]+",args.gpu),"one explicit GPU index or UUID only")
    main=checked(args.main); w=checked(args.worktree)
    frozen(main,w,args.revision)
    py=python_path(main)
    # Scene is one safe component; stage-owned artifacts never default to worktree/output.
    need(SAFE_ID.fullmatch(args.scene) and not Path(args.scene).is_reserved(),"invalid scene")
    base=checked(str(main/"output/DualRep_Dual/v2"/args.scene))
    registry=tasks(checked(args.tasks),base); selected=[t for t in registry if t["id"] in args.id]
    need(len(selected)==len(set(args.id))==len(args.id) and all(t["kind"]==args.stage for t in selected),
         "choose existing exact task IDs all in requested stage")
    for task in selected:
        print(json.dumps(dict(task=task["id"],argv=native_argv(py,w,task),cwd=str(w)),ensure_ascii=False),flush=True)
    if not args.run:return 0
    for task in selected:
        dispatch_one(task,py,w,args.revision,base,args)
    return 0


if __name__=="__main__":
    raise SystemExit(main())

