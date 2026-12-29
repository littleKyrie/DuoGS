"""Plan by default; execute only a budgeted, owner-selected fixed-revision prefix."""
import argparse
import contextlib
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from DualRep_Dual.utils.io import PROJECT_ROOT, atomic_json, file_hash, object_hash
from DualRep_Dual.v3.dataset import SCENES
from DualRep_Dual.v3.operations import fixed

DOC=PROJECT_ROOT/"plans/DualRep_Dual/experiments_v3/docs"
THREADS=dict(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="2")
NATIVE={0xc0000005,0xc0000374,0xc0000409,0x80000003}


@contextlib.contextmanager
def lock(path,blocking):
    # OS releases the OS-level byte/flock lock if a worker crashes.
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+b") as f:
        if f.tell()==0:f.write(b"0");f.flush()
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            while True:
                try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);break
                except OSError:
                    if not blocking:raise RuntimeError("Resource locked: "+str(path))
                    time.sleep(2);f.seek(0)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|(0 if blocking else fcntl.LOCK_NB))
        try:yield
        finally:
            if os.name=="nt":f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f,fcntl.LOCK_UN)


def matrix(host):
    with (DOC/"matrix_v3.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=44 or len({r["task_id"] for r in rows})!=44:raise ValueError("Matrix identity drift")
    return [r for r in rows if r["host"]==host]


def select(rows,units,devices):
    if len(devices)!=len(set(devices)) or not devices:raise ValueError("GPU inventory must be unique")
    if set(units)-{r["admit_unit"] for r in rows}:raise ValueError("Unknown admission unit")
    chosen=[r for r in rows if r["admit_unit"] in units]
    if any(r["tier"]=="off" for r in chosen) or len({r["mutex_group"] for r in chosen})>1:raise ValueError("Off or incompatible fallback/public units")
    ids={r["task_id"] for r in chosen}
    for r in chosen:
        missing=set(r["compare_ids"].split("|"))-{""}-ids
        if missing:raise ValueError(f"Missing controls for {r['task_id']}: {sorted(missing)}")
    queues={gpu:[] for gpu in devices}
    for r in sorted(chosen,key=lambda x:(int(x["order"]),int(x["gpu"]))):
        queues[devices[int(r["gpu"])%len(devices)]].append(r)
    return queues


def _legacy_admit(queues,admission,revision,host,root=None,external_repo=None):
    if admission["revision"]!=revision or admission["host"]!=host:raise ValueError("Admission provenance")
    for gpu,rows in queues.items():
        total=0.;charged=set()
        for row in rows:
            record=admission["tasks"][row["task_id"]]
            # Evidence must be a sealed locally produced calibration record: never assign a default step time.
            src=Path(record["receipt"])
            if file_hash(src)!=record["sha256"]:raise ValueError("Changed calibration receipt")
            q=json.loads(src.read_text())
            if row['kind']=='external':
                from DualRep_Dual.v3.external import verify_external
                total+=verify_external(q,external_repo,row['scene'],root,gpu,revision)
                continue
            t=q['sec_per_step']
            if root is not None:
                base=root/SCENES[row['scene']];seed=base/f"seed_{row['seed']}"
                if (Path(q['prepare']).resolve()!=(base/'prepare').resolve() or Path(q['joints']).resolve()!=(seed/'joints/stage1/joints').resolve()
                        or Path(q['warmup']).resolve()!=(seed/'warmup/stage2/checkpoints/step_000500.pt').resolve()):
                    raise ValueError('Admission must bind the canonical prepared placement and exact worker parent/warmup roots')
            from DualRep_Dual.v3.preflight import evidence
            evidence(q)
            from DualRep_Dual.v3.operations import recipe
            from DualRep_Dual.v3.identity import procedure_identity
            if row['kind']!='external' and q['recipe_sha']!=procedure_identity(recipe(row['scene'],int(row['seed']),Path(q['prepare']),row['arm'])):raise ValueError('Wrong arm recipe in admission')
            if (q['gpu']!=gpu or q['seed']!=int(row['seed']) or q['scene']!=row['scene'] or q["arm"]!=row["arm"] or q["revision"]!=revision
                    or q["host"]!=host or q["hot_steps"]<500 or not math.isfinite(t) or t<=0):
                raise ValueError("Missing or failed host/arm calibration: "+row["task_id"])
            times=[q["startup_hours"]]
            if row["warm_family"] not in charged:
                charged.add(row["warm_family"]);times+=[q["parent_hours"],q["warmup_hours"]]
            if any(not math.isfinite(v) or v<0 for v in times):raise ValueError("Invalid calibration times")
            total+=sum(times)+(30000 if row["kind"]=="external" else 29500)*t/3600
        if 1.2*total>100:raise ValueError("Queue exceeds 100 effective hours including 1.2 margin: "+gpu)


def admit(queues,admission,revision,host,root=None,external_repo=None):
    from DualRep_Dual.v3.preflight import evidence,HARDWARE_SCHEMA
    if admission.get('schema')!=HARDWARE_SCHEMA:
        if root is not None:raise ValueError("Regenerate admission using host/GPU representative receipts")
        return _legacy_admit(queues,admission,revision,host,root,external_repo)
    if admission['revision']!=revision or admission['host']!=host:raise ValueError('Host/revision mismatch')
    host_key=None;budgets={}
    for gpu,rows in queues.items():
        charged=set();hours=dict(parent=0.,warmup=0.,startup=0.,train=0.,external=0.)
        if rows:
            ref=admission['gpus'][gpu];src=Path(ref['receipt'])
            if file_hash(src)!=ref['sha256']:raise ValueError('Changed hardware receipt')
            q=json.loads(src.read_text())
            if q['host']!=host or q['gpu']!=gpu or q['revision']!=revision:raise ValueError('Wrong host/GPU calibration')
            import platform
            if root is not None and q['machine_name']!=platform.node():raise ValueError('Representative belongs to another physical host')
            hk=(q['machine_name'],q['resume_ref']['sha256'],q['roundtrip_ref']['sha256'])
            if host_key is not None and hk!=host_key:raise ValueError('Mixed host capabilities')
            evidence(q,check_host=host_key is None);host_key=hk
            for k in ('sec_per_step','startup_hours','parent_hours','warmup_hours'):
                if not math.isfinite(q[k]) or q[k]<0 or (k=='sec_per_step' and q[k]<=0):raise ValueError("Nonphysical time estimate")
        for row in rows:
            mandatory=row['tier']!='extra'
            if row['kind']=='external':
                ref=admission['tasks'][row['task_id']];src=Path(ref['receipt'])
                if file_hash(src)!=ref['sha256']:raise ValueError('Changed native receipt')
                from DualRep_Dual.v3.external import verify_external
                native_cost=verify_external(json.loads(src.read_text()),external_repo,row['scene'],root,gpu,revision)
                if mandatory:hours['external']+=native_cost
            elif mandatory:
                hours["startup"]+=q["startup_hours"];hours["train"]+=29500*q["sec_per_step"]/3600
                if row['warm_family'] not in charged:
                    charged.add(row['warm_family']);hours['parent']+=q['parent_hours'];hours['warmup']+=q['warmup_hours']
        total=sum(hours.values())
        budgets[gpu]=dict(required_units=list(dict.fromkeys(r.get('admit_unit',r.get('warm_family')) for r in rows if r['tier']!='extra')),
            extra_units=list(dict.fromkeys(r.get('admit_unit',r.get('warm_family')) for r in rows if r['tier']=='extra')),
            mandatory_hours=hours,total_hours=total,margin=1.2,budgeted_hours=1.2*total,limit_hours=100.)
        if not math.isfinite(total) or 1.2*total>100:raise ValueError("Mandatory lane exceeds 100 effective hours including 1.2 margin: "+gpu+" "+json.dumps(budgets[gpu]))
    return budgets


def batch_epoch(root,host,revision):
    """Restarting the launcher never replenishes the optional 96-hour start window."""
    path=root/"locks"/("epoch_"+host+".json");now=time.time()
    if path.exists():
        e=json.loads(path.read_text())
        if e["host"]!=host or e['revision']!=revision or not math.isfinite(e['unix']) or e['unix']>now:raise ValueError("Invalid admission epoch")
        return e["unix"]
    atomic_json(path,dict(host=host,revision=revision,unix=now));return now


def open_unit(root,row,host,revision,epoch,now):
    unit=row["admit_unit"];p=root/"locks"/("unit_"+unit+".json")
    with lock(p.with_suffix(".lock"),True):
        if p.exists():
            e=json.loads(p.read_text())
            if e.get("revision")!=revision or e.get("host")!=host or e.get("epoch")!=epoch or e.get("started") is not True:raise ValueError("Wrong unit start record")
            return True
        if row['tier']=='extra' and now-epoch>=96*3600:return False
        atomic_json(p,dict(started=True,revision=revision,host=host,epoch=epoch,opened=now));return True


def failure_class(code,text):
    if any(s in text for s in ('out of memory','cuda oom')):return 'oom'
    if any(s in text for s in ('nonfinite','nan/inf','nan loss')):return 'numerical'
    if any(s in text for s in ('no space left','disk space','disk full')):return 'disk'
    if any(s in text for s in ('checksum','hash mismatch','signature','data changed','identity mismatch')):return 'integrity'
    if (code&0xffffffff) in NATIVE or code in (-11,139):return 'native_access_failure'
    if code in (-9,137,-15,143,130,-2):return 'external_signal_unknown_or_manual'
    return 'other_failure'


def run_one(cmd,run,stage,env,resume=False,min_free=10*1024**3):
    logs=run/"logs";logs.mkdir(parents=True,exist_ok=True)
    last=None;stalls=0
    while True:
        if shutil.disk_usage(run).free<min_free:raise OSError("Insufficient free disk")
        checkpoint=run/("stage1/checkpoints/latest.pt" if stage=="joints" else "stage2/checkpoints/latest_resume.pt")
        if not checkpoint.exists() and stage not in ('joints','external'):
            options=[checkpoint.with_name('prev_resume.pt'),run/'fork_000500.pt',run/'stage2/init_skins.pt']
            checkpoint=next((p for p in options if p.is_file()),checkpoint)
        args=cmd+ (["--resume"] if resume and stage!="external" else [])
        console=logs/f"attempt_{time.time_ns()}.log"
        with console.open("x",encoding="utf8") as log:
            log.write(json.dumps(args)+"\n");log.flush()
            code=subprocess.run(args,cwd=PROJECT_ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        if code==0:return
        # Resolve committed boundary *after* the child ran; init/fork may now exist.
        if stage=='skins' or stage=='warmup':
            cp=run/'stage2/checkpoints'
            checkpoint=next((p for p in (cp/'latest_resume.pt',cp/'prev_resume.pt',run/'fork_000500.pt',run/'stage2/init_skins.pt') if p.is_file()),checkpoint)
        actual_code=code
        unsigned=code&0xffffffff
        if stage=='joints' and code==1:
            import re
            match=re.search(r'(?:exit status|returned non-zero exit status) ([-0-9]+)',console.read_text(errors='replace'))
            if match:actual_code=int(match.group(1));unsigned=actual_code&0xffffffff
        text=console.read_text(encoding="utf8",errors="replace")[-32000:].lower()
        kind=failure_class(actual_code,text)
        # Always retain the failed attempt, including non-recoverable signals.
        atomic_json(console.with_suffix('.failure.json'),dict(exit=code,exit_hex=f'0x{unsigned:08x}',kind=kind,checkpoint=str(checkpoint) if checkpoint.is_file() else None))
        if stage=='external' or kind!='native_access_failure' or not checkpoint.exists():
            raise RuntimeError(f"Stopped {stage}; exit={code}/0x{unsigned:08x}; {console}")
        # Compare actual frame/step, not file mtime or byte size.
        from DualRep_Dual.training_resume.dispatch import read_resume
        payload=read_resume(checkpoint)[1];progress=(payload.get("frame"),payload.get("step",payload.get("iteration")))
        stalls=stalls+1 if progress==last else 1;last=progress
        atomic_json(console.with_suffix(".json"),dict(exit=code,progress=progress,checkpoint=str(checkpoint),unchanged_attempts=stalls))
        if stalls>=3:raise RuntimeError("Three failures without progress")
        resume=True


def reusable_external(run,row,revision):
    """A complete native archive is reused only after full endpoint integrity checks."""
    if not run.exists():return False
    from DualRep_Dual.v3.inventory import external_endpoint
    external_endpoint(run,row,revision)
    return True


def prepare_w_scene(root, scene, env, inputs):
    raw, repo, weights = inputs
    target = root / SCENES[scene] / "prepare"
    if (target / "train_seal.json").exists():
        return  # operations verifies the sealed inputs before each stage.
    source = raw / {"Cook50": "cook_spinach", "Flame50": "flame_steak"}[scene]
    commands = []
    if not (target / "train_extracted.json").exists():
        commands.append(["DualRep_Dual.v3.dataset", scene, "train", str(source), str(target)])
    commands.append(["DualRep_Dual.v3.roma", "initialize", str(target), *([str(repo)] if repo else []),
                     "--checkpoints-dir", str(weights), "--track-mode", "common-grid"])
    logs = target / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for command in commands:
        cmd = [sys.executable, "-m", *command]
        log = logs / f"prepare_{command[0].split('.')[-1]}_{time.time_ns()}.log"
        print(scene, command[0], log, flush=True)
        with log.open("x", encoding="utf8") as stream:
            stream.write(json.dumps(cmd) + "\n")
            stream.flush()
            result = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            stream.write(f"\nexit={result.returncode}\n")
        if result.returncode:
            raise RuntimeError(f"Preparation failed ({result.returncode}): {log}")


def execute(queues,host,revision,external_repo=None,admission=None,inputs=None,*,shared_bass=False):
    root=fixed(revision);epoch=None
    inventory={x.strip() for x in subprocess.check_output(["nvidia-smi","--query-gpu=uuid","--format=csv,noheader"],text=True).splitlines()}
    if not set(queues)<=inventory:raise ValueError("Missing physical GPU UUID")
    selected={r['task_id'] for rows in queues.values() for r in rows}
    def status(row,state,reason):
        path=root/'status'/(row['task_id']+'.json')
        if path.exists():
            old=json.loads(path.read_text())
            if old['status']=='completed' and state!='completed':raise ValueError('Refuse to overwrite completed task status')
        atomic_json(path,dict(task_id=row['task_id'],host=host,revision=revision,status=state,reason=reason))
    def worker_env(gpu):
        return dict(os.environ, **THREADS, CUDA_VISIBLE_DEVICES=gpu, DUALREP_V3_REVISION=revision)

    def run_stage(row, base, stage, env):
        arm = row["arm"] if stage == "skins" or row["arm"] == "C" else "A"
        run = base / (stage if stage != "skins" else "skins/" + arm)
        with lock(base / ".locks" / (stage + "_" + arm + ".lock"), True):
            if (run / "failure.json").exists():
                raise RuntimeError("Previously stopped task/parent; explicit owner repair required: " + str(run))
            manifest = run / "run_manifest.json"
            resume = manifest.exists() and json.loads(manifest.read_text())["status"] != "completed"
            cmd = [sys.executable, "-m", "DualRep_Dual.v3.operations", row["scene"], stage,
                   "--arm", arm, "--seed", str(row["seed"]), "--revision", revision, "--host", host, "--execute"]
            try:
                run_one(cmd, run, stage, env, resume)
            except Exception as exc:
                atomic_json(run / "failure.json", dict(status="failed", reason=str(exc), task=row["task_id"],
                            stage=stage, gpu=env["CUDA_VISIBLE_DEVICES"], host=host, revision=revision))
                raise

    def lane(gpu,rows):
        env = worker_env(gpu)
        failed={};done=[]
        preparations = {}
        with lock(root/"locks"/(gpu+".lock"),False):
            for row in rows:
                id_=row["task_id"];unit=row["admit_unit"]
                # Admission units started together may finish; do not open any new unit at 96 h.
                start_unit=open_unit(root,row,host,revision,epoch,time.time())
                if not start_unit:
                    status(row,'not_admitted','Optional unit missed the 96h start window');continue
                scene=row["scene"];seed=int(row["seed"]);base=root/SCENES[scene]/f"seed_{seed}"
                independent = row["arm"] == "C"
                if independent:
                    base = base.with_name(base.name + "_C")
                try:
                    if inputs:
                        if scene not in preparations:
                            try:
                                prepare_w_scene(root, scene, env, inputs)
                                preparations[scene] = None
                            except Exception as error:
                                preparations[scene] = str(error)
                        if preparations[scene] is not None:
                            raise RuntimeError(preparations[scene])
                        print("Running", id_, flush=True)
                    if row["kind"]=="external":
                        run=root/'external'/SCENES[scene]/'FTGS'
                        if reusable_external(run,row,revision):
                            done.append(id_);status(row,'completed','Verified and reused immutable external endpoint');continue
                        if external_repo is None:raise ValueError("Missing local external checkout")
                        if admission is None:raise ValueError('No external admission')
                        record=admission['tasks'][id_];q=json.loads(Path(record['receipt']).read_text())
                        from DualRep_Dual.v3.external import verify_external
                        if file_hash(Path(record['receipt']))!=record['sha256']:raise ValueError('Changed external receipt')
                        verify_external(q,external_repo,scene,root,gpu,revision)
                        native=json.loads((Path(q['probe_run'])/'external_manifest.json').read_text())
                        env['DUALREP_V3_EXPECTED_NATIVE_SOURCE']=native['native_source_sha']
                        cmd=[sys.executable,"-m","DualRep_Dual.v3.external",scene,str(external_repo),str(root/SCENES[scene]/"prepare"),str(run),"--execute"]
                        run_one(cmd,run,'external',env);reusable_external(run,row,revision)
                        done.append(id_);status(row,'completed','External worker completed and endpoint verified');continue
                    stages = ("joints", "skins") if independent else ("joints", "warmup", "skins")
                    for stage in (("skins",) if shared_bass else stages):
                        run_stage(row, base, stage, env)
                    done.append(id_);status(row,'completed','All frozen dependencies and branch worker completed')
                except Exception as e:
                    failed[id_]=str(e)
                    old=root/'status'/(id_+'.json')
                    # Preserve completed history, but fail this lane audit if immutable bytes vanished.
                    if not old.is_file() or json.loads(old.read_text())['status']!='completed':status(row,'failed',str(e))
        atomic_json(root/"logs"/f"{host}_{gpu}_{time.time_ns()}.json",dict(completed=done,failed=failed,revision=revision,host=host,gpu=gpu))
        return not failed
    with lock(root/'locks'/('host_'+host+'.lock'),False),ThreadPoolExecutor(max_workers=len(queues)) as pool:
        epoch=batch_epoch(root,host,revision)
        if shared_bass:
            # Keep parent recovery on lane zero even when a different thread starts first.
            rows = [r for lane_rows in queues.values() for r in lane_rows]
            if host != "L" or not rows or any((r["scene"], int(r["seed"]), r["kind"]) != ("Bass42", 17, "S2") for r in rows):
                raise ValueError("Shared Bass42 parents require Linux seed 17 Skins arms")
            gpu = next(iter(queues))
            base = root / SCENES["Bass42"] / "seed_17"
            with lock(root / "locks" / (gpu + ".lock"), False):
                for stage in ("joints", "warmup"):
                    print("Shared Bass42", stage, gpu, base / stage / "logs", flush=True)
                    run_stage(rows[0], base, stage, worker_env(gpu))
        for row in matrix(host):
            if row['task_id'] not in selected and not (root/'status'/(row['task_id']+'.json')).exists():status(row,'not_admitted','Not selected in the owner-authorized admission prefix')
        outcomes=list(pool.map(lambda item:lane(*item),queues.items()))
    return all(outcomes)


def main():
    p=argparse.ArgumentParser();p.add_argument("--host",required=True,choices="LWB")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--units", nargs="+")
    group.add_argument("--all-w", action="store_true", help="Run the four W A/H tasks followed by both independent C tasks")
    p.add_argument("--data-root", type=Path, default=Path("data/Neural_3D"))
    p.add_argument("--checkpoints-dir", type=Path, default=Path("E:/3dgs-exp/checkpoints"))
    group.add_argument("--standalone-c", action="store_true", help="W only: foreground-only Joints and free background Gaussians")
    p.add_argument("--gpus",nargs="+")
    p.add_argument("--revision");p.add_argument("--admission",type=Path);p.add_argument("--external-repo",type=Path)
    p.add_argument('--fallback-units',nargs='+',help='Explicit pre-authorized alternate units; still need independent measured receipts')
    p.add_argument('--execute',action='store_true');a=p.parse_args()
    if a.all_w:
        if a.host != "W" or a.fallback_units:
            p.error("--all-w requires W without fallback units")
        a.units = ["W_CAH", "W_FAH", "W_CC", "W_FC"]
    if a.standalone_c:
        if a.host != "W":
            p.error("--standalone-c requires --host W")
        a.units = ["W_CC", "W_FC"]
    rows=matrix(a.host)
    units=a.units or list(dict.fromkeys(r["admit_unit"] for r in rows if r["tier"] in ("core","priority","priority_plus","conditional_priority")))
    devices=a.gpus or [str(i) for i in range(3 if a.host=="L" else 1)]
    queues=select(rows,units,devices)
    print(json.dumps({k:[r["task_id"] for r in v] for k,v in queues.items()},indent=2))
    if not a.execute:return
    if not a.all_w and a.host == "W" and set(units) & {"W_CC", "W_FC"} and set(units) - {"W_CC", "W_FC"}:
        p.error("Use --all-w for A/H plus independent C")
    if a.all_w:
        if not a.gpus or len(a.gpus) != 1 or not a.revision:
            p.error("W requires one GPU UUID and a revision")
        if a.admission:
            # The shared-warmup receipt only covers the original A/H lanes.
            original = select(rows, ["W_CAH", "W_FAH"], devices)
            admit(original, json.loads(a.admission.read_text("utf8")), a.revision, "W", fixed(a.revision))
        else:
            print("Explicit six-task run without hardware receipt or budget trimming", flush=True)
        inputs = (a.data_root.resolve(), a.external_repo.resolve() if a.external_repo else None,
                  a.checkpoints_dir.resolve())
        if not execute(queues, "W", a.revision, inputs=inputs):
            sys.exit(1)
        return
    if a.host == "W" and set(units) <= {"W_CC", "W_FC"}:
        if not a.gpus or len(a.gpus) != 1 or not a.revision:
            p.error("Standalone C requires one physical GPU UUID and revision")
        # No common fork exists for C. Keep the worktree, locks and recovery runner.
        if not execute(queues, a.host, a.revision):
            sys.exit(1)
        return
    if not a.gpus or not a.admission or not a.revision or not a.units:p.error("Explicit GPU UUIDs, revision, admission and units required")
    manifest=json.loads(a.admission.read_text('utf8'));root=fixed(a.revision)
    try:budgets=admit(queues,manifest,a.revision,a.host,root,a.external_repo)
    except (ValueError,KeyError,FileNotFoundError) as primary:
        # Keep only pre-authorized, complete feasible units in their registered priority order.
        admitted=[];blocked={}
        for unit in units:
            try:
                proposed=select(rows,admitted+[unit],devices)
                budgets=admit(proposed,manifest,a.revision,a.host,root,a.external_repo)
                admitted.append(unit)
            except (ValueError,KeyError,FileNotFoundError) as exc:blocked[unit]=str(exc)
        if not admitted and a.fallback_units:
            if any(r['tier'] not in ('fallback','backup') for r in rows if r['admit_unit'] in a.fallback_units):raise ValueError('Unregistered fallback')
            for unit in a.fallback_units:
                try:
                    proposed=select(rows,admitted+[unit],devices);budgets=admit(proposed,manifest,a.revision,a.host,root,a.external_repo);admitted.append(unit)
                except (ValueError,KeyError,FileNotFoundError) as exc:blocked[unit]=str(exc)
        print(json.dumps(dict(primary_blocked=str(primary),admitted_units=admitted,blocked=blocked)))
        if not admitted:
            with lock(root/'locks'/('host_'+a.host+'.lock'),False):
                for row in matrix(a.host):
                    p=root/'status'/(row['task_id']+'.json')
                    if not p.exists():atomic_json(p,dict(task_id=row['task_id'],host=a.host,revision=a.revision,status='not_admitted',reason=blocked.get(row['admit_unit'],'No authorized measured admission unit'),admission_sha256=file_hash(a.admission)))
            raise ValueError('No complete measured admission unit; do not launch')
        queues=select(rows,admitted,devices)
    print(json.dumps(dict(host=a.host,budget_by_gpu=budgets),indent=2))
    if not execute(queues,a.host,a.revision,a.external_repo,manifest):sys.exit(1)


if __name__=="__main__":main()
