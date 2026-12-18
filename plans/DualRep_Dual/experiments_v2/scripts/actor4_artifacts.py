"""Validate a native task's scientific delivery before issuing its first queue receipt."""
import csv
import json
import pickle
import struct
from pathlib import Path

from DualRep_Dual.v2.inputs import child, digest, load, sha
from DualRep_Dual.v2.motion_controls import comparable_prefix


def need(value, msg):
    if not value:
        raise ValueError(msg)


def rows(path):
    def finite(token): raise ValueError(f"non-finite record {path}: {token}")
    with path.open(encoding="utf8") as f:
        return [json.loads(line,parse_constant=finite) for line in f]


def signed(p):
    rec=load(p)
    sig=rec.pop("signature")
    need(sig==digest(rec),"run signature mismatch")
    return rec,sig


def option(argv,key):
    return argv[argv.index(key)+1]


def verify_delivery(task):
    from actor4_eval_report import read_scores
    import numpy as np
    root=Path(task["outputs"][0])
    contract=task["delivery"]
    need(contract["protocol"]=="actor4-results/1","unknown task delivery contract")
    frames=contract["frames"]; tid=task["id"]; av=task["argv"]
    if tid=="prepare":
        from DualRep_Dual.v2.inputs import verify
        m=verify(root/"train")
        need(m["spec"]["frames"]==frames and load(root/"split.json")==m["spec"],"prepared frame/split mismatch")
        return
    if tid in ("synthetic","perturb"):
        m=load(root/"m1_summary.json")
        need(m["kind"]==("M1-A/1" if tid=="synthetic" else "M1-B/1"),"wrong diagnostic")
        for leaf in ("samples.csv","diagnostic.svg"):
            need(sha(root/leaf)==m["files"][leaf],f"changed M1 artifact {leaf}")
        with (root/"samples.csv").open(encoding="utf8",newline="") as stream:
            need(next(csv.DictReader(stream),None),"no M1 diagnostic rows")
        if tid=="perturb":
            need(sha(root/"field/index.json")==m["field_index_sha256"],"M1 field index mismatch")
            index=load(root/"field/index.json")
            for r in index["frames"]:
                need(sha(child(root/"field",r["file"]))==r["sha256"],"M1 field shard mismatch")
        return
    if tid=="report":
        m=load(root/"experiment_status.json")
        need(m["status"] in ("completed","partial","failed") and isinstance(load(root/"summary.json")["phases"],list),
             "invalid report/status")
        return
    if tid.startswith("score-"):
        m,data,t=read_scores(root)
        trained,sig=signed(Path(option(av,"--run"))/"run.json")
        need(m["frames"]==frames and m["run_signature"]==sig and bool(m["lpips"])==("--lpips" in av),"wrong score run, frame coverage or LPIPS protocol")
        required=["training_curves","motion_triggers"] if trained["stage"]=="joints" else ["training_curves","binding_triggers","binding_gradients"]
        need(all(t.get(k) for k in required),"missing score telemetry")
        return
    inputs=Path(option(av,"--inputs")); input_hash=digest(load(inputs/"v2_inputs.json"))
    if tid.endswith("-field"):
        from DualRep_Dual.v2.binding_evidence import FORMAT
        from DualRep_Dual.v2.intervention import warm_record
        idx=load(root/"index.json"); receipt=load(root/"binding_receipt.json")
        parent,sig,_,warm=warm_record(option(av,"--warmup"))
        archive=sha(Path(option(av,"--archive"))/"index.json")
        need(receipt==dict(index_sha256=sha(root/"index.json"),warm_sha=warm["sha256"],warm_signature=sig,
                           inputs=input_hash,archive=archive,route=idx["route"]),"wrong field lineage")
        need(idx["format"]==FORMAT and idx["inputs_hash"]==input_hash and idx["archive_hash"]==archive and idx["warm_sha"]==warm["sha256"],"field index does not match parents")
        need([r["frame"] for r in idx["records"]]==frames,"field frames incomplete")
        for r in idx["records"]:
            p=child(root,r["file"])
            need(r["file"]==f"frame_{r['frame']}.npz" and sha(p)==r["sha256"],"missing/changed field shard")
            with np.load(p,allow_pickle=False) as a:
                need(int(a["frame_id"])==r["frame"] and len(a["skin_id"])==r["stats"]["skin_rows"]>0
                     and {"owner","reference","generation","mapping_valid","joint_id",
                          "joint_"+idx["route"],"skin_"+idx["route"]}<=set(a.files),"incomplete field payload")
        return
    m,sig=signed(root/"run.json")
    cfg=m["config"]; exp=m["experiment"]
    need(m["inputs"]==input_hash and frames==list(range(cfg["data"]["frame_st"],cfg["data"]["frame_ed"],cfg["data"]["frame_step"])),"wrong training input/frames")
    if tid.startswith("motion-"):
        from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
        stage=load(root/"stage1/manifest.json")
        tr=load_joint_trajectory(root/"stage1/joints")
        need(tr.frames==frames and tr.index["metadata"]=={"input":input_hash,"v2":stage} and
             exp==stage["experiment"] and exp["group"]==option(av,"--group") and exp["route"]==option(av,"--route"),"wrong Joints archive/run")
        evidence=[]
        for f in frames:
            tr.frame(f)
            need(sha(root/f"stage1/track/ckt/point_cloud_{f}.ply")==tr.records[f]["source_sha256"],"missing/changed tracked PLY")
            p=root/f"motion/frame_{f}.json"; r=load(p)
            need(r["frame"]==f and r["group"]==exp["group"],"incorrect motion frame/group")
            evidence.append(dict(path=f"motion/frame_{f}.json",data=r,sha256=sha(p)))
        need(comparable_prefix(stage["motion_controls"],evidence) is not None,"missing motion causal-prefix / graph evidence")
        curve=rows(root/"motion/curve.jsonl")
        for f in frames:
            batch=[r for r in curve if r["frame"]==f]
            total=cfg["joints"]["iterations" if f==frames[0] else "subseq_iters"]
            need({"initial","10%","50%","100%"}<={label for r in batch for label in r["labels"]} and
                 batch[-1]["iteration"]==total and batch[-1]["optimizer_updates"]==total-1,"incomplete motion curve")
        return
    import torch
    from DualRep_Dual.v2.training import header
    from DualRep_Dual.v2.intervention import warm_record
    warm,end=contract["warm"],contract["end"]
    is_warm=tid.endswith("-warm")
    need(exp["kind"]==("binding-warmup" if is_warm else "binding-child") and (is_warm or exp["group"]==option(av,"--group")),
         "wrong Skins intervention")
    if is_warm: warm_record(root)
    step=warm if is_warm else end
    ck=root/f"stage2/checkpoints/step_{step:06d}.pt"
    try:
        state=torch.load(ck,map_location="cpu",weights_only=True)
    except (EOFError,pickle.UnpicklingError,struct.error) as exc:
        raise ValueError(f"Invalid terminal Skins checkpoint {ck.name}: {type(exc).__name__}: {exc}") from exc
    header("skins",sig,state)
    need(state["step"]==step and state["config"]==cfg and Path(state["v2_run_root"]).resolve()==root.resolve()
         and state["source_index_hash"]==m["archive"] and all(state.get(k) for k in ("position","appearance","optimizer","scheduler","rng")),
         "terminal Skins state/seed/parents incomplete")
    need(m["seed_record"]["effective_train_seed"]==cfg["train"]["seed"] and m["seed_record"]["camera_sampler_seed"]==m["streams"]["skins_camera"],"effective seed mismatch")
    train=rows(root/"stage2/train_log.jsonl")
    need(train and (is_warm or train[-1]["step"]==end),"missing training telemetry")
    if not is_warm:
        _,ws,_,seal=warm_record(option(av,"--warmup"))
        need(exp["warm_signature"]==ws and exp["warm_sha"]==seal["sha256"] and exp["field_index"]==sha(Path(option(av,"--field"))/"index.json"),"child parent mismatch")
        steps=[i for i in range(warm+1,end+1) if i in (warm+1,end) or i%cfg["train"]["log_every"]==0]
        for fname,keys in (("binding_steps",{"d_minus_a_grad_norm","mapped_d_minus_x_norm","slots","arm_minus_a_active_rows"}),
                           ("binding_rgb_gradients",{"world_rgb_grad_norm"}),("binding_gradients",{"total_offset_grad_norm"})):
            log=rows(root/(fname+".jsonl"))
            need([r["step"] for r in log]==steps and all(keys<=r.keys() for r in log),f"incomplete {fname}")
