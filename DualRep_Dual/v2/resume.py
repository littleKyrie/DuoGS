"""Atomic checkpoints above V1 recovery; protect and reconcile committed log prefixes."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

PROTOCOL = "v2-in-place/1"
SKIN_LOGS = ("stage2/train_log.jsonl", "binding_steps.jsonl",
             "binding_gradients.jsonl", "binding_rgb_gradients.jsonl")
MOTION_LOGS = ("motion/curve.jsonl",)


def owned(run, relative):
    """Reject links/junctions on paths we may modify, even when targets are internal."""
    root = Path(run).resolve(strict=True)
    path = root / relative
    if path.resolve() != path or root not in path.parents:
        raise ValueError("Recovery path escapes run or aliases another path: " + str(path))
    for p in (path, *path.parents):
        if p == root:
            break
        if p.is_symlink() or getattr(p, "is_junction", lambda: False)():
            raise ValueError("Recovery path contains a link: " + str(p))
    if path.is_file() and path.stat().st_nlink!=1:
        raise ValueError("Recovery refuses hard-linked writable file: "+str(path))
    return path


def existing_root(out, protected):
    path = Path(out).absolute()
    resolved = path.resolve(strict=True)
    if path != resolved or not resolved.is_dir():
        raise ValueError("Recovery needs a concrete existing output directory")
    for value in protected:
        if value is None:
            continue
        origin = Path(value).resolve(strict=True)
        def matches(a, b):
            return a == b or a.exists() and b.exists() and a.samefile(b)
        if any(matches(origin, p) for p in (resolved, *resolved.parents)) or any(
                matches(resolved, p) for p in (origin, *origin.parents)):
            raise ValueError("Recovery overlaps read-only input: " + str(origin))
    return resolved


@contextmanager
def lock(run):
    """OS-owned exclusive lock; automatically released on a killed process."""
    path = owned(run, ".v2-training.lock")
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("Another process owns this V2 training run") from exc
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def validate_tree(run):
    """No symlink/reparse/hardlink within this owned training output."""
    for directory,dirs,files in os.walk(run,followlinks=False):
        for name in (*dirs,*files):
            p=Path(directory)/name
            owned(run,p.relative_to(run))


def atomic_write(path,writer):
    # Exclusive temporary file cannot alias a pre-existing inode. A power/process
    # failure may leave a uniquely named .tmp; it is NOT a published checkpoint.
    path=Path(path)
    if path.is_symlink() or (path.is_file() and path.stat().st_nlink!=1):
        raise ValueError("Unsafe atomic destination")
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(dir=path.parent,prefix=path.name+".",suffix=".tmp")
    tmp=Path(name)
    try:
        with os.fdopen(fd,"wb") as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    finally:
        if tmp.is_file():
            tmp.unlink()


def atom_json(path,value):
    data=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False).encode("utf8")
    atomic_write(path,lambda f:f.write(data))


def atom_checkpoint(path,payload):
    import torch
    atomic_write(path,lambda f:torch.save(payload,f))


def fp(data):
    return sha256(data).hexdigest()


def prefix(run, relatives):
    result = {}
    for name in relatives:
        p = owned(run, name)
        data = p.read_bytes() if p.is_file() else b""
        if data and not data.endswith(b"\n"):
            raise ValueError("Checkpoint at partially written log row: " + str(p))
        result[name] = dict(bytes=len(data), sha256=fp(data))
    return result


def sidecars(run, completed, has_kernel):
    names = [f"motion/frame_{f}.json" for f in completed]
    if has_kernel:
        names.append("motion/kernel_gate.json")
    return {name: fp(owned(run,name).read_bytes()) for name in names}


def recovery_payload(run, logs, files=None):
    return dict(format=PROTOCOL, logs=prefix(run, logs), files=files or {})


def reconcile(run, record, logs, *, expected_files=(), allowed_tail_files=()):
    """Validate *all* committed bytes first, then quarantine/truncate only uncommitted tails.

    Checkpoint payload, not a directory timestamp, is the commit boundary. Keep the
    previous crash's suffix separately; never discard or overwrite it silently.
    """
    if record.get("format") != PROTOCOL or set(record.get("logs", {})) != set(logs):
        raise ValueError("Missing/unsupported checkpoint recovery state")
    files = record.get("files", {})
    if set(files) != set(expected_files):
        raise ValueError("Unexpected committed diagnostic files")
    tails = []
    for name, stamp in record["logs"].items():
        p = owned(run, name)
        data = p.read_bytes() if p.is_file() else b""
        n = stamp["bytes"]
        if type(n) is not int or n < 0 or n > len(data) or fp(data[:n]) != stamp["sha256"] or (
                n and data[n-1:n] != b"\n"):
            raise ValueError("Missing/modified committed log prefix: " + str(p))
        if len(data) > n:
            tails.append((name, p, data[n:], n))
    for name,digest in files.items():
        p = owned(run,name)
        if not p.is_file() or fp(p.read_bytes()) != digest:
            raise ValueError("Missing/modified committed diagnostic: " + str(p))
    for name in allowed_tail_files:
        if name in files:
            continue
        p = owned(run, name)
        if p.exists():
            if not p.is_file():
                raise ValueError("Unexpected recovery tail directory: " + str(p))
            tails.append((name,p,None,None))
    if not tails:
        return None
    quarantine = owned(run, f"recovery_tails/{time.time_ns()}")
    quarantine.mkdir(parents=True,exist_ok=False)
    # First copy every tail, then alter live files. A failure before mutation
    # leaves the original run intact; interrupted truncation is idempotent.
    for name,p,data,n in tails:
        target = quarantine / name
        target.parent.mkdir(parents=True,exist_ok=True)
        if n is None:
            shutil.copy2(p,target)
        else:
            with target.open("xb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
    for name,p,data,n in tails:
        if n is None:
            p.unlink()
        else:
            with p.open("r+b") as f:
                f.truncate(n)
                f.flush()
                os.fsync(f.fileno())
    return quarantine


def candidates(run,stage,kind=None,warm_step=None):
    if stage=="joints":
        return [p for p in (owned(run,"stage1/checkpoints/latest.pt"),
                            owned(run,"stage1/checkpoints/previous.pt")) if p.is_file()]
    directory=owned(run,"stage2/checkpoints")
    found=[]
    if directory.exists():
        for p in directory.iterdir():
            match=re.fullmatch(r"step_(\d{6,})\.pt",p.name)
            if match:
                found.append((int(match[1]),owned(run,p.relative_to(run))))
    if found and kind=="binding-child" and min(step for step,_ in found)<=warm_step:
        raise ValueError("Unexpected child checkpoint step")
    ordered=[p for _,p in sorted(found,reverse=True)]
    init=owned(run,"stage2/init_skins.pt")
    if kind!="binding-child" and init.is_file():
        ordered.append(init)
    return ordered


def latest(run, stage, kind=None, warm_step=None):
    paths=candidates(run,stage,kind,warm_step)
    if paths:
        if stage=="joints" and paths[0].name!="latest.pt":
            raise ValueError("Missing latest.pt; inspect previous.pt and explicitly authorize recovery")
        return paths[0]
    if kind=="binding-child":
        return None
    raise ValueError("No committed checkpoint; do not invent an old runtime state")


def backup_joint_checkpoint(directory):
    """Rotate one prior complete Joints checkpoint before replacing latest.pt."""
    directory=Path(directory)
    latest_path=directory/"latest.pt"
    if latest_path.is_file():
        root=directory.parent.parent
        owned(root,latest_path.relative_to(root))
        previous=owned(root,(directory/"previous.pt").relative_to(root))
        with latest_path.open("rb") as source:
            atomic_write(previous,lambda f:shutil.copyfileobj(source,f))


def explicit_checkpoint(run,stage,kind,warm,sig,requested):
    """Explicit rollback only if the newest claimed commit cannot be validated.

    Preserve all later broken bytes; do not silently rewind a valid run.
    """
    validate_tree(run)
    actual=Path(requested).resolve(strict=True)
    paths=candidates(run,stage,kind,warm)
    if actual not in paths:
        raise ValueError("Explicit checkpoint must belong to the same signed output")
    _validate_checkpoint(run,actual,sig,stage,kind)
    try:
        newest=latest(run,stage,kind,warm)
        if newest is not None:
            _validate_checkpoint(run,newest,sig,stage,kind)
    except Exception:
        newest=None
    if newest is not None:
        if actual==newest:
            return actual
        raise ValueError("Newest checkpoint is valid; refusing unnecessary rewind")
    prior=previous_valid(run,None,sig,stage,kind,warm)
    if prior is None or Path(prior["path"])!=actual:
        raise ValueError("Explicit recovery must select the most recent valid committed checkpoint")
    earlier=paths[:paths.index(actual)]
    quarantine=owned(run,f"recovery_tails/{time.time_ns()}/invalid_checkpoints")
    quarantine.mkdir(parents=True,exist_ok=False)
    for old in earlier:
        # Same-volume atomic move retains original bytes even if we are killed
        # before the selected earlier checkpoint is promoted.
        old.replace(quarantine/old.name)
    # Derived final artifacts came from the newer checkpoint, not the selected
    # rollback boundary. Preserve them separately before rebuilding.
    final_names=("stage1/manifest.json","stage1/joints") if stage=="joints" else (
        ("warmup.json","cache.json") if kind=="binding-warmup" else ("cache.json",))
    for name in final_names:
        old=owned(run,name)
        if old.exists():
            target=quarantine/"derived"/name
            target.parent.mkdir(parents=True,exist_ok=True)
            old.replace(target)
    if stage=="joints":
        latest_path=owned(run,"stage1/checkpoints/latest.pt")
        with actual.open("rb") as source:
            atomic_write(latest_path,lambda f:shutil.copyfileobj(source,f))
        return latest_path
    return actual


def previous_valid(run,signed,sig,stage,kind,warm):
    for path in candidates(run,stage,kind,warm):
        try:
            _,progress=_validate_checkpoint(run,path,sig,stage,kind)
            return dict(path=str(path),progress=progress)
        except Exception:
            continue
    return None


def verify_identity(run, payload, signature):
    if payload.get("v2_signature")!=signature or Path(payload.get("v2_run_root","")).resolve()!=Path(run):
        raise ValueError("Recovery checkpoint belongs to another run or signature")
    if payload.get("resume_state",{}).get("format")!=PROTOCOL:
        raise ValueError("Old checkpoint has no complete in-place recovery state")


def read_prefix(run, payload, stage, kind):
    journal=payload["resume_state"]
    logs=MOTION_LOGS if kind=="motion" else (() if stage=="joints" else
         (SKIN_LOGS if kind=="binding-child" else SKIN_LOGS[:1]))
    if set(journal.get("logs",{}))!=set(logs):
        raise ValueError("Invalid committed log names")
    parsed={}
    for name,stamp in journal["logs"].items():
        p=owned(run,name)
        data=p.read_bytes() if p.is_file() else b""
        n=stamp["bytes"]
        if type(n) is not int or not 0<=n<=len(data) or fp(data[:n])!=stamp["sha256"]:
            raise ValueError("Committed log bytes differ: "+name)
        records=[json.loads(x) for x in data[:n].splitlines() if x.strip()]
        keys=[(q["frame"],q["iteration"]) if kind=="motion" else q["step"] for q in records]
        if keys!=sorted(set(keys)):
            raise ValueError("Duplicate or out-of-order committed log keys: "+name)
        if keys and ((kind=="motion" and keys[-1]>(payload["frame"],payload["iteration"])) or
                (stage=="skins" and keys[-1]>payload["step"])):
            raise ValueError("Committed log extends beyond checkpoint: "+name)
        parsed[name]=keys
    if kind=="binding-child" and len({tuple(parsed[n]) for n in SKIN_LOGS[1:]})!=1:
        raise ValueError("Binding audit log steps differ")
    for name,value in journal["files"].items():
        if not re.fullmatch(r"motion/(frame_\d+|kernel_gate)\.json",name) or fp(owned(run,name).read_bytes())!=value:
            raise ValueError("Committed motion diagnostics differ: "+name)


def training_code(record):
    """Only remove provenance entries that cannot execute the training loop."""
    return dict(python=record["python"],files={k:v for k,v in record["files"].items()
        if not k.startswith("plans/") or k.endswith("/experiments_v2/scripts/v2.py")})


def training_recipe(record):
    recipe=dict(record)
    recipe["code"]=training_code(record["code"])
    # Actual resolved data source, dataset hash and model recipe remain strict.
    recipe["configuration_files"]=sorted(record["configuration_files"].values())
    return recipe


def check_recipe(original,current):
    if original.get("recovery_protocol")!=PROTOCOL:
        if original!=current:
            raise ValueError("Legacy signed recipe differs")
        return
    expected,actual=training_recipe(original),training_recipe(current)
    unequal=[k for k in sorted(set(expected)|set(actual)) if expected.get(k)!=actual.get(k)]
    if unequal:
        raise ValueError("Recovery training recipe changed: "+", ".join(unequal))


def record_recipe_delta(run,original,current,signature):
    changed=[k for k in sorted(set(original)|set(current)) if original.get(k)!=current.get(k)]
    target=owned(run,f"recovery_receipts/{time.time_ns()}.json")
    target.parent.mkdir(parents=True,exist_ok=True)
    atom_json(target,dict(original_signature=signature,format=PROTOCOL,changed_fields=changed,
                          current_code=current["code"],current_configuration_files=current["configuration_files"],
                          current_env=current["env"]))
def _record(run):
    from .inputs import digest,load
    run=Path(run).resolve(strict=True)
    signed=load(owned(run,"run.json"))
    sig=signed.pop("signature")
    if digest(signed)!=sig or signed.get("recovery_protocol")!=PROTOCOL:
        raise ValueError("Missing, corrupted or historical recovery protocol")
    stage=signed["stage"]
    group=signed.get("experiment",{}).get("kind")
    warm=signed["config"]["train"]["warmup_steps"]
    return run,signed,sig,stage,group,warm


def _validate_checkpoint(run, path, sig, stage, kind):
    from .training import header,load_state
    _,signed,run_sig,_,_,_=_record(run)
    if run_sig!=sig:
        raise ValueError("Recovery checkpoint and run signature disagree")
    payload=load_state(path)
    header(stage,sig,payload)
    verify_identity(run,payload,sig)
    read_prefix(run,payload,stage,kind)
    if stage=="joints":
        need={"stage1_state","completed","gaussian","graph","warp","rng","cameras","pipe",
              "argument_signature","code_signature","data_signature","initial_hash","iteration",
              "total_iterations","frame","phase","motion_folder","joint_args","ema_loss","torch_version"}
        if not need<=payload.keys():
            raise ValueError("Incomplete Joints recovery metadata")
        if kind=="motion" and (payload["stage1_state"].get("motion") or {}).get("format")!="motion-resume/1":
            raise ValueError("Missing Motion treatment runtime")
        cfg=signed["config"]
        data=cfg["data"]
        frames=list(range(data["frame_st"],data["frame_ed"],data["frame_step"]))
        frame=payload["frame"]
        if frame not in frames or payload["phase"] not in ("in_frame","frame_complete"):
            raise ValueError("Malformed Joints checkpoint progress")
        cap=cfg["joints"]["iterations"] if frame==frames[0] else (cfg["joints"]["subseq_iters"] or cfg["joints"]["iterations"]//2)
        if (payload["total_iterations"]!=cap or not 0<=payload["iteration"]<=cap or
                payload["phase"]=="frame_complete" and payload["iteration"]!=cap or
                [q["frame"] for q in payload["completed"]]!=frames[:frames.index(frame)+(payload["phase"]=="frame_complete")] or
                not {"python","numpy","torch","cuda"}<=payload["rng"].keys() or
                not {"capture","extras"}<=payload["gaussian"].keys() or
                len(payload["gaussian"]["capture"])!=12):
            raise ValueError("Malformed Joints model/RNG/frame prefix")
        progress={k:payload[k] for k in ("frame","iteration","phase")}
        for record in payload["completed"]:
            if file_sha(owned(run,f"stage1/track/ckt/point_cloud_{record['frame']}.ply"))!=record["sha256"]:
                raise ValueError("Committed Joints PLY differs")
    else:
        from DualRep_Dual.training_resume.skin_resume import training_signature
        from DualRep_Dual.utils.config import load_config
        from .inputs import digest

        need={"position","appearance","training_signature","config","source_index_hash","step","optimizer","scheduler","rng"}
        if not need<=payload.keys() or type(payload["step"]) is not int:
            raise ValueError("Incomplete Skins recovery payload")
        cfg=load_config(overrides=signed["config"])
        position=payload["position"]; optimizer=payload["optimizer"]; sched=payload["scheduler"]
        if (not isinstance(position,dict) or not {"strategy_id","schema_version","construction","state"}<=position.keys()
                or not position["construction"] or not position["state"] or not payload["appearance"]
                or not isinstance(optimizer,dict) or not {"state","param_groups"}<=optimizer.keys()
                or not optimizer["param_groups"] or not isinstance(sched,dict) or "last_epoch" not in sched
                or digest(payload["config"])!=digest(signed["config"])
                or payload["source_index_hash"]!=signed["archive"]
                or payload["training_signature"]!=training_signature(cfg)
                or not 0<=payload["step"]<=cfg.train.iterations
                or not {"numpy","python","torch","cuda"}<=payload["rng"].keys()):
            raise ValueError("Malformed Skins model/optimizer/RNG or recipe mismatch")
        expected_name=f"step_{payload['step']:06d}.pt" if payload["step"] else "init_skins.pt"
        if path.name!=expected_name:
            raise ValueError("Skins checkpoint filename differs from payload step")
        if kind=="binding-child" and payload.get("binding_runtime_step")!=payload["step"]:
            raise ValueError("Missing binding step state")
        progress=dict(step=payload["step"])
    return payload,progress


def file_sha(path):
    h=sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def _terminal(run, signed, path, payload, stage, kind, warm):
    from .inputs import load
    if stage=="joints":
        cfg=signed["config"]["data"]
        frames=list(range(cfg["frame_st"],cfg["frame_ed"],cfg["frame_step"]))
        if payload["phase"]!="frame_complete" or [r["frame"] for r in payload["completed"]]!=frames:
            raise ValueError("Joints checkpoint is not terminal")
        artifact=owned(run,"stage1/joints/index.json")
        index=load(artifact)
        if [r["frame"] for r in index["frames"]]!=frames:
            raise ValueError("Archive frame coverage differs")
        for record,source in zip(index["frames"],payload["completed"]):
            p=owned(run,"stage1/joints/"+record["file"])
            if file_sha(p)!=record["sha256"] or record["source_sha256"]!=source["sha256"]:
                raise ValueError("Archive shard or source digest mismatch")
        if index["metadata"]["v2"]!=load(owned(run,"stage1/manifest.json")):
            raise ValueError("Archive manifest differs")
    elif kind=="binding-warmup":
        artifact=owned(run,"warmup.json")
        value=load(artifact)
        if payload["step"]!=warm or value!=dict(format="v2-common-warmup/1",step=warm,
                signature=payload["v2_signature"],sha256=file_sha(path)):
            raise ValueError("Warmup seal does not match terminal checkpoint")
    else:
        if payload["step"]!=signed["config"]["train"]["iterations"]:
            raise ValueError("Skins checkpoint is not terminal")
        artifact=owned(run,"cache.json")
        load(artifact)
    journal=payload["resume_state"]
    # The live prefix at successful completion must be exact, not merely extended.
    if prefix(run,journal["logs"])!=journal["logs"]:
        raise ValueError("Unexpected log rows after final committed checkpoint")
    return artifact


def seal(run, stage, kind, warm, signature):
    run,signed,sig,actual_stage,actual_kind,actual_warm=_record(run)
    if (sig,actual_stage,actual_kind,actual_warm)!=(signature,stage,kind,warm):
        raise ValueError("Completion signature differs from signed run")
    path=latest(run,stage,kind,warm)
    payload,_=_validate_checkpoint(run,path,sig,stage,kind)
    artifact=_terminal(run,signed,path,payload,stage,kind,warm)
    value=dict(format=PROTOCOL,signature=sig,checkpoint=path.relative_to(run).as_posix(),
               sha256=file_sha(path),artifact=artifact.relative_to(run).as_posix(),artifact_sha256=file_sha(artifact))
    atom_json(owned(run,"training_complete.json"),value)


def inspect(run):
    """Read-only CPU inspection. Complete verifies terminal artifacts and log prefix.

    Recoverable is a local checkpoint hint, NOT permission to run; execute()
    also validates input bytes, recipe, source paths, full runtime and lock.
    """
    try:
        run,signed,sig,stage,kind,warm=_record(run)
        marker=owned(run,"training_complete.json")
        try:
            path=latest(run,stage,kind,warm)
            if path is not None:
                payload,progress=_validate_checkpoint(run,path,sig,stage,kind)
        except Exception as exc:
            return dict(state="unsupported",reason=str(exc),previous_valid=previous_valid(run,signed,sig,stage,kind,warm))
        if path is None:
            if marker.exists():
                raise ValueError("Completion marker with no child checkpoint")
            return dict(state="recoverable",progress=dict(step=warm),signature=sig,
                        reason="No child commit; exact parent validation required")
        if marker.exists():
            from .inputs import load
            artifact=_terminal(run,signed,path,payload,stage,kind,warm)
            want=dict(format=PROTOCOL,signature=sig,checkpoint=path.relative_to(run).as_posix(),
                      sha256=file_sha(path),artifact=artifact.relative_to(run).as_posix(),artifact_sha256=file_sha(artifact))
            if load(marker)!=want:
                raise ValueError("Completion marker differs from terminal artifacts")
            return dict(state="complete",progress=progress,signature=sig)
        return dict(state="recoverable",progress=progress,signature=sig)
    except Exception as exc:
        return dict(state="unsupported",reason=str(exc))
