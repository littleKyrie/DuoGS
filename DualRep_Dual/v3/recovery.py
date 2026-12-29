"""Atomic double buffer and a strictly controlled, one-time warmup fork."""
import copy
import os
import shutil
from pathlib import Path

import torch

from DualRep_Dual.training_resume.dispatch import read_resume
from DualRep_Dual.training_resume.skin_resume import training_signature
from DualRep_Dual.utils.config import load_config
from DualRep_Dual.utils.io import atomic_torch, file_hash


PERMANENT=(500,15000,30000)


def manifest_for(directory):
    import json
    from DualRep_Dual.v3.identity import stable_run
    path=directory.parents[1]/"run_manifest.json"
    return stable_run(json.loads(path.read_text())) if path.is_file() else None


def verify_payload(path,step,meta):
    from DualRep_Dual.v3.identity import procedure_identity
    info,p=read_resume(path)
    if info.stage!="stage2" or p["step"]!=step or not p.get("optimizer") or not p.get("rng"):
        raise ValueError("Not a complete Stage2 checkpoint at the exact endpoint step")
    cfg=load_config(overrides=p["config"])
    if not cfg.train.v3_protocol or training_signature(cfg)!=p["training_signature"]:
        raise ValueError("Endpoint configuration/signature mismatch")
    if meta and (p["source_index_hash"]!=meta["parent_joints"] or procedure_identity(cfg)!=meta["recipe_sha"]
            or p.get("v3_warmup_sha256")!=meta.get("warmup_sha256")):
        raise ValueError("Endpoint payload does not belong to declared run")
    return cfg.skins.active_sh_cap


def commit_permanent(directory,step,source=None):
    from DualRep_Dual.v3.identity import receipt,read_receipt
    fixed=directory/f"step_{step:06d}.pt";side=fixed.with_suffix(".json")
    meta=manifest_for(directory)
    if fixed.exists() and (side.exists() or not meta):
        cap=verify_payload(fixed,step,meta)
        if meta:
            r=read_receipt(fixed)
            if (r["identity"]!=meta or r["step"]!=step or r["cap"]!=cap):
                raise ValueError("Endpoint sidecar assigned to wrong run/step")
        if source is not None and file_hash(source)!=file_hash(fixed):
            raise ValueError("Existing endpoint differs from committed rolling checkpoint")
        return fixed
    if source is None:
        raise ValueError(f"Missing durable endpoint/receipt at {step}; no exact-step committed rolling state")
    cap=verify_payload(source,step,meta)
    if fixed.exists():
        if file_hash(fixed)!=file_hash(source):raise ValueError("Partial endpoint differs from exact rolling bytes")
    else:
        if side.exists():
            import json
            from DualRep_Dual.utils.io import object_hash
            r=json.loads(side.read_text());sig=r.pop('sha256',None)
            if sig!=object_hash(r) or r['checkpoint_sha256']!=file_hash(source) or r['step']!=step or r['identity']!=meta or r['cap']!=cap:
                raise ValueError('Orphan receipt does not match exact durable source')
        try:os.link(source,fixed)
        except OSError:
            temp=fixed.with_suffix(".part")
            if temp.exists():
                # A previous failed copy is an abandoned temporary file; never publish it.
                import time
                temp=temp.with_suffix(f".part.{time.time_ns()}")
            shutil.copyfile(source,temp);temp.replace(fixed)
    if meta:receipt(fixed,meta,step,cap)
    return fixed


def repair_endpoints(directory,cursor):
    directory=Path(directory)
    meta=manifest_for(directory)
    if meta is None:return
    due=(500,) if meta["arm"]=="warmup" else (15000,30000)
    rolling={}
    for name in ("latest_resume.pt","prev_resume.pt"):
        path=directory/name
        if path.is_file():
            _,payload=read_resume(path)
            if payload['step'] in due:
                k=payload['step']
                if k in rolling and file_hash(rolling[k])!=file_hash(path):raise ValueError('Contradictory committed rolling state at same endpoint')
                rolling[k]=path
    for step in due:
        if step<=cursor:commit_permanent(directory,step,rolling.get(step))
        elif (directory/f'step_{step:06d}.pt').exists() or (directory/f'step_{step:06d}.json').exists():raise ValueError('Resume cursor predates an already-frozen endpoint')


def validate_terminal(run):
    directory=run/"stage2/checkpoints";meta=manifest_for(directory)
    if meta is None:raise ValueError("Missing formal run identity")
    expected=500 if meta["arm"]=="warmup" else 30000
    repair_endpoints(directory,expected)
    return directory/f"step_{expected:06d}.pt"


def save_boundary(directory, recovery, capture, permanent):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pending, latest, prev = (directory / (name + ".pt") for name in ("next_resume", "latest_resume", "prev_resume"))
    # Repair any earlier endpoint before rotating its durable recovery slot away.
    meta=manifest_for(directory)
    if meta:
        due=(500,) if meta['arm']=='warmup' else (15000,30000)
        if any(step<capture.step and (not (directory/f'step_{step:06d}.pt').is_file() or not (directory/f'step_{step:06d}.json').is_file()) for step in due):
            repair_endpoints(directory,capture.step-1)
    recovery.save(pending, capture)
    if latest.exists():
        latest.replace(prev)
    pending.replace(latest)
    if permanent:commit_permanent(directory,capture.step,latest)


def recover_log(output,step):
    # Preserve abandoned tail and original bytes; only committed sample rows remain in the canonical log.
    import json,time
    p=output/"train_log.jsonl"
    if not p.is_file():return
    raw=p.read_bytes();kept=[];seen=set();discard=False
    for line in raw.splitlines(keepends=True):
        try:r=json.loads(line)
        except ValueError:discard=True;continue
        if r["step"]>step:discard=True;continue
        if r["step"] in seen:raise ValueError("Duplicate already-committed training step")
        seen.add(r["step"]);kept.append(line)
    if discard:
        logs=output.parent/"logs";logs.mkdir(parents=True,exist_ok=True)
        with (logs/f"abandoned_train_log_{time.time_ns()}.jsonl").open("xb") as dest:dest.write(raw)
        temp=p.with_suffix(".recover")
        temp.write_bytes(b"".join(kept));temp.replace(p)


def resume_point(directory):
    directory = Path(directory)
    for name in ("latest_resume.pt", "prev_resume.pt"):
        file = directory / name
        if not file.exists():
            continue
        # A corrupt latest file is not license to silently mask corruption.
        _, p = read_resume(file)
        if not p.get("optimizer") or not p.get("rng"):
            raise ValueError("Invalid resume state")
        repair_endpoints(directory,p['step'])
        return file
    raise FileNotFoundError('No recoverable checkpoint')


def fork_warmup(source, destination, config, sequence, expected_hash):
    from DualRep_Dual.skins.positions.factory import create_position
    from DualRep_Dual.training_resume.skin_resume import SkinLoadContext, SkinTrainingResume
    if destination.exists() or not config.train.v3_protocol or file_hash(source) != expected_hash:
        raise ValueError("Existing output or warmup SHA mismatch")
    info, p = read_resume(source)
    parent = load_config(overrides=p["config"])
    SkinTrainingResume().validate_state(p, SkinLoadContext(sequence, parent, True))
    if info.stage != "stage2" or p["step"] != parent.train.warmup_steps or p["step"] != 500:
        raise ValueError("Fork requires genuine completed common step 500")
    if (not parent.train.v3_protocol or parent.skins.active_sh_cap != 3 or parent.train.losses["gate"] != .001
            or parent.skins.position.get("background_slots")
            or parent.skins.position.get("temporal_offset_mode", "none") != "none"
            or any(parent.skins.position.get(k,1.) != 1. for k in ("position_bound_scale","scale_upper_bound_scale"))):
        raise ValueError("Source must be shared A warmup")
    allowed = parent.state()
    new = config.state()
    if config.skins.position.get("background_slots"):
        raise ValueError("C cannot fork a common warmup")
    allowed["skins"]["active_sh_cap"] = new["skins"]["active_sh_cap"]
    for k in ("temporal_offset_mode", "position_bound_scale", "scale_upper_bound_scale"):
        if k in new["skins"]["position"]:
            allowed["skins"]["position"][k] = new["skins"]["position"][k]
    allowed["train"]["losses"]["gate"] = new["train"]["losses"]["gate"]
    if training_signature(load_config(overrides=allowed)) != training_signature(config):
        raise ValueError("Unapproved change across common fork")
    pos = p["position"]
    if any(torch.count_nonzero(pos["state"][n]) for n in ("offset","scale","rotation")):
        raise ValueError("Spatial parameters were not frozen throughout warmup")
    model = create_position(pos["strategy_id"], sequence, config.skins, config.memory, construction=pos["construction"])
    if hasattr(model, "temporal_coeff"):
        pos["state"]["temporal_coeff"] = torch.zeros_like(model.temporal_coeff)
        opt, sched = p["optimizer"], p["scheduler"]
        groups = opt["param_groups"]
        template_index = next(i for i,g in enumerate(groups) if g["name"]=="position.offset")
        g = copy.deepcopy(groups[template_index])
        g["name"] = "position.temporal_coeff"
        g["params"] = [max(i for group in groups for i in group["params"]) + 1]
        index = next(i for i,x in enumerate(groups) if not x["name"].startswith("position."))
        groups.insert(index,g)
        for k in ("base_lrs","_last_lr","lr_lambdas"):
            sched[k].insert(index, copy.deepcopy(sched[k][template_index]))
    model.load_state_dict(pos["state"], strict=True)
    p.update(config=config.state(), training_signature=training_signature(config),
             v3_basis_digest=model.basis_digest, v3_warmup_sha256=expected_hash)
    atomic_torch(destination,p)
