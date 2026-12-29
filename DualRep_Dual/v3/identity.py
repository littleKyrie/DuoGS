"""Content identities for checkpoints and portable scoring."""
import json
from pathlib import Path

from DualRep_Dual.utils.io import atomic_json,file_hash,object_hash,PROJECT_ROOT


def code_identity():
    files=[p for group in ("DualRep_Dual/v3","DualRep_Dual/skins","DualRep_Dual/training_resume","DualRep_Dual/joints","DualRep_Dual/utils","DualRep_Dual/core","gaussian_renderer","scene","utils","arguments")
           for p in (PROJECT_ROOT/group).rglob("*.py") if "__pycache__" not in p.parts]
    import hashlib
    return object_hash({p.relative_to(PROJECT_ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in sorted(files)})


def procedure_identity(config):
    state=config.state()
    for k in ("source_path","ply_path"):state["data"].pop(k)
    for k in ("device","log_every","checkpoint_every"):state["train"].pop(k)
    state.pop("memory")
    return object_hash(state)


RUN_KEYS=("scene","seed","arm","host","gpu","revision","train_seal","placement_fingerprint","config_sha256","code_sha","recipe_sha","parent_joints","warmup_sha256")


def stable_run(meta):
    return {k:meta[k] for k in RUN_KEYS if k in meta}


def receipt(path,run_meta,step,cap):
    out=path.with_suffix(".json")
    body=dict(identity=run_meta,step=step,cap=cap,checkpoint_sha256=file_hash(path))
    obj=dict(**body,sha256=object_hash(body))
    if out.exists():
        if json.loads(out.read_text())!=obj:raise ValueError("Endpoint receipt already exists with different bytes")
    else:atomic_json(out,obj)
    return obj


def read_receipt(path):
    obj=json.loads(path.with_suffix(".json").read_text());sha=obj.pop("sha256")
    if object_hash(obj)!=sha or obj["checkpoint_sha256"]!=file_hash(path):
        raise ValueError("Checkpoint receipt identity/hash mismatch")
    return dict(**obj,sha256=sha)
