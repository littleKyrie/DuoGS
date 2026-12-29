"""Artifact-backed resume/transport probes. All development updates use OS temp folders."""
import argparse
import hashlib
import math
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from DualRep_Dual.utils.io import atomic_json,file_hash
from DualRep_Dual.utils.config import load_config
from DualRep_Dual.training_resume.dispatch import read_resume
from DualRep_Dual.v3.dataset import verify_train,verify_train_paths,require_current_initialization
from DualRep_Dual.v3.identity import code_identity,procedure_identity

ATOL=2e-5;RTOL=2e-4
RGB_PROTOCOL="v3-native-rgb-triplet/1"
RGB_MEAN_LIMIT=1e-6
RGB_Q=0.9999
RGB_PEAK_LIMIT=0.015


def bind(p):
    return dict(path=str(p.resolve()),sha256=file_hash(p))


def artifact(ref):
    p=Path(ref["path"])
    if file_hash(p)!=ref["sha256"]:raise ValueError("Probe artifact integrity mismatch")
    return p


def compare(a,b,exact=False):
    if isinstance(a,torch.Tensor):
        if not isinstance(b,torch.Tensor) or a.shape!=b.shape or a.dtype!=b.dtype:return False
        return bool(torch.equal(a,b) if exact or not a.is_floating_point() else torch.allclose(a,b,atol=ATOL,rtol=RTOL))
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(compare(a[k],b[k],exact) for k in a)
    if isinstance(a,(list,tuple)):return isinstance(b,type(a)) and len(a)==len(b) and all(compare(x,y,exact) for x,y in zip(a,b))
    return a==b


def expected_render_layout(prepare,cfg):
    from DualRep_Dual.utils.data import StreamingDataset
    c=load_config(overrides=cfg.state())
    c.data.source_path=str(Path(prepare)/"train");c.data.ply_path=str(Path(prepare)/"train/points3d.ply")
    verify_train_paths(Path(prepare),c.data)
    ds=StreamingDataset(c.data,0);fs=c.data.frames
    if len(fs)<2 or len(ds.train_names)!=4:raise ValueError("Expected full registered train camera/frame geometry")
    out=[]
    for frame,name in ((fs[0],ds.train_names[0]),(fs[len(fs)//2],ds.train_names[1])):
        cam=ds.by_name[name]
        out.append(dict(frame=int(frame),camera=name,shape=[3,max(1,cam.height//c.data.resolution),max(1,cam.width//c.data.resolution)]))
    return out


def validate_native_layout(layout,expected):
    if not isinstance(layout,list) or len(layout)!=2:raise ValueError("Expected two native RGB views")
    for item in layout:
        shape=item.get('shape')
        if not isinstance(shape,list) or len(shape)!=3 or any(type(v) is not int or v<=0 for v in shape) or shape[0]!=3:
            raise ValueError("Native RGB must be CHW")
        if type(item.get('frame')) is not int or not isinstance(item.get('camera'),str):raise ValueError("Missing frame/camera identity")
    if layout!=expected:raise ValueError("Native RGB does not match registered frame/camera/shape")
    return sum(math.prod(item['shape']) for item in layout)


def native_rgb_triplet(x, y):
    """Compare one native CHW image, with y as the relative reference, in float64."""
    if (not isinstance(x, np.ndarray) or not isinstance(y, np.ndarray) or
            x.shape != y.shape or x.dtype != y.dtype or x.dtype not in (np.float32, np.float64) or
            x.ndim != 3 or x.shape[0] != 3 or not x.size):
        raise ValueError("Native RGB gate requires two same-shape floating-point CHW images")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite native RGB")
    xd, yd = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        error = np.abs(xd - yd)
        mean_abs = float(error.mean())
        peak_abs = float(error.max())
        excess = np.maximum(0., error - RTOL * np.abs(yd))
        # NumPy linear percentile of all C*H*W elements; neither a sampled percentile
        # nor an across-image/per-channel/per-pixel average. Only scratch storage is mutated.
        q_excess = float(np.quantile(excess.reshape(-1), RGB_Q, method="linear", overwrite_input=True))
    checks = dict(mean=mean_abs <= RGB_MEAN_LIMIT, q9999=q_excess <= ATOL, peak=peak_abs <= RGB_PEAK_LIMIT)
    return dict(elements=int(x.size), mean_abs=mean_abs, excess_q9999=q_excess, peak_abs=peak_abs,
                checks=checks, passed=all(checks.values()))


def native_rgb_views(x, y, layout):
    """Split original, content-bound flat float32 arrays at their registered image boundaries."""
    total = validate_native_layout(layout, layout)
    if (not isinstance(x, np.ndarray) or not isinstance(y, np.ndarray) or
            x.shape != (total,) or y.shape != x.shape or x.dtype != np.float32 or y.dtype != np.float32):
        raise ValueError("Native RGB payload/layout mismatch")
    views, offset = [], 0
    for item in layout:
        shape = tuple(item["shape"])
        end = offset + math.prod(shape)
        gate = native_rgb_triplet(x[offset:end].reshape(shape), y[offset:end].reshape(shape))
        views.append(dict(**item, **gate))
        offset = end
    return dict(protocol=RGB_PROTOCOL, mean_limit=RGB_MEAN_LIMIT, q=RGB_Q, quantile_method="linear",
                reference_rtol=RTOL, reference_atol=ATOL, peak_limit=RGB_PEAK_LIMIT,
                views=views, passed=all(v["passed"] for v in views))


def render_probe(ckpt,joints,prepare,with_layout=False):
    from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
    from DualRep_Dual.training_resume.skin_resume import SkinTrainingResume
    from DualRep_Dual.utils.data import StreamingDataset
    from gaussian_renderer import render
    seq=load_joint_trajectory(joints,2);seq.verify_integrity()
    model,c,p=SkinTrainingResume().load_model(ckpt,seq,"cuda")
    c.data.source_path=str(prepare/"train");c.data.ply_path=str(prepare/"train/points3d.ply")
    verify_train_paths(prepare,c.data)
    ds=StreamingDataset(c.data,0);out=[];layout=[]
    with torch.no_grad():
        for f,n in [(seq.frames[0],ds.train_names[0]),(seq.frames[len(seq.frames)//2],ds.train_names[1])]:
            cam,tgt=ds.camera(f,n,"cuda")
            view,_=model.at(f,seq,min((p["step"]-1)//1000,model.appearance.active_sh_cap))
            pipe=SimpleNamespace(compute_cov3D_python=False,convert_SHs_python=False,separate_sh=True,debug=False)
            img=render(cam,view,pipe,torch.full((3,),float(c.data.white_background),device="cuda"))["render"]
            rgb=img.cpu().numpy()
            if rgb.ndim!=3 or rgb.shape[0]!=3 or not np.isfinite(rgb).all():raise ValueError("Invalid native probe RGB")
            out.append(rgb.reshape(-1));layout.append(dict(frame=int(f),camera=n,shape=list(rgb.shape)))
    validate_native_layout(layout,expected_render_layout(prepare,c))
    packed=np.concatenate(out)
    return (packed,layout) if with_layout else packed


EXACT_FIELDS=("position","appearance","optimizer","scheduler","rng","step","source_index_hash","training_signature","v3_basis_digest","v3_warmup_sha256")


def digest_state(tree):
    """Deterministic nested state fingerprint, including tensor dtype, shape and all raw bytes."""
    h=hashlib.sha256()
    def token(s):
        b=s.encode();h.update(len(b).to_bytes(8,"big"));h.update(b)
    def visit(x):
        token(type(x).__name__)
        if isinstance(x,torch.Tensor):
            x=x.detach().cpu().contiguous();token(str(x.dtype));token(str(tuple(x.shape)))
            h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x,dict):
            token(str(len(x)))
            for k in sorted(x,key=lambda k:(type(k).__name__,repr(k))):visit(k);visit(x[k])
        elif isinstance(x,(list,tuple)):
            token(str(len(x)))
            for v in x:visit(v)
        else:token(repr(x))
    visit(tree)
    return h.hexdigest()


def exact_receipt(expected,actual,ck):
    a={k:expected[k] for k in EXACT_FIELDS};b={k:actual[k] for k in EXACT_FIELDS}
    if not compare(a,b,True):raise ValueError("Checkpoint reload did not reproduce exact live state")
    before,after=digest_state(a),digest_state(b)
    if before!=after:raise ValueError("Checkpoint reload not byte-exact")
    return dict(step=a["step"],checkpoint_sha=file_hash(ck),before=before,after=after,atol=0,rtol=0)


def linf_gate(a, b, c, moment):
    """Per-Adam-tensor R4 budget; immutable seeds and buffers have no gradient noise."""
    if not all(torch.isfinite(t).all() for t in (a, b, c)):
        raise ValueError("Nonfinite replay state")
    noise = float((a.double() - b.double()).abs().max()) if a.numel() else 0.
    err = float((a.double() - c.double()).abs().max()) if a.numel() else 0.
    limit = max(ATOL, 2.5 * noise) if moment else 0.
    return dict(kind="adam_moment" if moment else "frozen_input_or_buffer",
                continuous_noise=noise, resume_error=err, tolerance=limit,
                passed=(err <= limit and (moment or noise == 0.)))


def parameter_gate(triple, moments, group_name, slot, lr):
    """Test a trained parameter without sharing tolerances across tensors or tails."""
    a, b, c = triple
    if not a.numel() or any(not torch.isfinite(t).all() for t in triple):
        raise ValueError("Empty or non-finite parameter: " + group_name)
    active = torch.zeros_like(a, dtype=torch.bool)
    for value in moments:
        if (value.shape != a.shape or value.dtype != a.dtype or not torch.isfinite(value).all()
                or (value < 0).any()):
            raise ValueError("Invalid Adam second moment: " + group_name)
        # Use the union on all three branches so that a disappearing gradient cannot hide a divergence.
        active |= value >= 1e-12
    baseline = (a.double() - b.double()).abs()
    delta = (a.double() - c.double()).abs()
    nactive = int(active.sum())
    noise_max = float(baseline[active].max()) if nactive else 0.
    err_max = float(delta[active].max()) if nactive else 0.
    # NumPy's default linear interpolation has no torch.quantile 2**24-element ceiling.
    noise_q = float(np.quantile(baseline.reshape(-1).cpu().numpy(), .999))
    err_q = float(np.quantile(delta.reshape(-1).cpu().numpy(), .999))
    err_all = float(delta.max())
    active_limit = max(ATOL, 2.5 * noise_max)
    q_limit = max(ATOL, 2.5 * noise_q)
    bound = 2. * lr
    return dict(kind="trained_parameter", group=group_name, optimizer_slot=slot, group_lr=lr,
                numel=a.numel(), active_count=nactive, active_threshold=1e-12,
                mask_source="union(control,continuous_repeat,resumed)", quantile=.999,
                quantile_interpolation="linear", active_noise_linf=noise_max, active_error_linf=err_max,
                active_limit=active_limit, active_pass=err_max <= active_limit,
                whole_noise_p999=noise_q, whole_error_p999=err_q, whole_p999_limit=q_limit,
                whole_p999_pass=err_q <= q_limit, whole_error_linf=err_all,
                physical_step_bound=bound, physical_step_pass=err_all <= bound,
                passed=(err_max <= active_limit and err_q <= q_limit and err_all <= bound))


def named_adam_parameters(payload):
    """Resolve the native local_anchor Adam layout; never infer parameter identity from shape."""
    if not isinstance(payload, dict) or set(payload) != {"position", "appearance", "optimizer"}:
        raise ValueError("Incomplete replay model/Adam payload")
    opt = payload["optimizer"]
    position = payload["position"]["state"]
    appearance = payload["appearance"]
    # This is make_optimizers() order, including an optional time-basis parameter.
    pos_names = ["offset", "scale", "rotation"]
    if "temporal_coeff" in position:
        pos_names.append("temporal_coeff")
    app_names = ["sh_dc", "sh_rest", "opacity", "times", "durations", "gates"]
    if set(appearance) != set(app_names) or set(position) != set(pos_names) | {"radius", "base_log_scales"}:
        raise ValueError("Unknown replay model parameters or buffers")
    names = ["position." + n for n in pos_names] + ["appearance." + n for n in app_names]
    if [g.get("name") for g in opt["param_groups"]] != names:
        raise ValueError("Unexpected named Adam group identity/order")
    if set(opt["state"]) != set(range(len(names))):
        raise ValueError("Adam state does not cover all and only trainable parameters")
    binding = {}
    for slot, (name, group) in enumerate(zip(names, opt["param_groups"])):
        if group["params"] != [slot] or group["eps"] != 1e-15:
            raise ValueError("Invalid Adam parameter binding or eps: " + name)
        lr = group["lr"]
        if type(lr) not in (float, int) or not math.isfinite(lr) or lr < 0:
            raise ValueError("Invalid per-group learning rate: " + name)
        module, key = name.split(".")
        if module == "position":
            value, path = position[key], "/position/state/" + key
        else:
            value, path = appearance[key], "/appearance/" + key
        if not isinstance(value, torch.Tensor) or not value.is_floating_point():
            raise ValueError("Invalid parameter tensor: " + name)
        st = opt["state"][slot]
        if set(st) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("Incomplete Adam state: " + name)
        for mk in ("exp_avg", "exp_avg_sq"):
            t = st[mk]
            if not isinstance(t, torch.Tensor) or t.shape != value.shape or t.dtype != value.dtype:
                raise ValueError("Adam moment does not match parameter: " + name + "/" + mk)
        step = st["step"]
        if not isinstance(step, torch.Tensor) or step.ndim != 0 or not torch.isfinite(step):
            raise ValueError("Invalid Adam counter: " + name)
        binding[path] = (value, st["exp_avg_sq"], name, slot, float(lr))
    return binding


def calibrated(control, repeat, resumed):
    """Compare two uninterrupted endpoints to one resumed endpoint at a common step."""
    roots = (control, repeat, resumed)
    bindings = [named_adam_parameters(p) for p in roots]
    rows = {}
    def visit(a, b, c, key):
        if type(a) != type(b) or type(a) != type(c):
            raise ValueError("State type mismatch: " + key)
        if isinstance(a, dict):
            if not a.keys() == b.keys() == c.keys():
                raise ValueError("State keys: " + key)
            for k in a:
                visit(a[k], b[k], c[k], key + "/" + str(k))
        elif isinstance(a, (tuple, list)):
            if not len(a) == len(b) == len(c):
                raise ValueError("State length: " + key)
            for i, values in enumerate(zip(a, b, c)):
                visit(*values, key + "/" + str(i))
        elif isinstance(a, torch.Tensor):
            if not (a.shape == b.shape == c.shape and a.dtype == b.dtype == c.dtype):
                raise ValueError("Tensor structure: " + key)
            if key in bindings[0]:
                infos = [binding[key] for binding in bindings]
                if not infos[0][2:] == infos[1][2:] == infos[2][2:]:
                    raise ValueError("Adam group identity/LR differs: " + key)
                rows[key] = parameter_gate((a, b, c), [info[1] for info in infos], *infos[0][2:])
            elif a.is_floating_point() and not key.endswith("/step"):
                moment = key.startswith("/optimizer/state/") and key.rsplit("/", 1)[-1] in ("exp_avg", "exp_avg_sq")
                rows[key] = linf_gate(a, b, c, moment)
            elif not (torch.equal(a, b) and torch.equal(a, c)):
                raise ValueError("Discrete tensor: " + key)
        elif a != b or a != c:
            raise ValueError("Discrete state: " + key)
    visit(*roots, "")
    return rows


REPLAY_SCHEMA="v3-replay/5"


def validate_chain(e):
    """Bind each completed or forcibly stopped process to its durable start/end state and exact log."""
    if e.get("schema")!=REPLAY_SCHEMA:raise ValueError("Regenerate the complete replay evidence")
    if len(e['interruptions'])!=2 or len(e['segments'])!=5:raise ValueError("Incomplete replay process chain")
    refs=[(e["fork"],e["full"],500,509,0),
          (e["fork"],e["continuous_repeat"],500,509,0),
          (e["fork"],e["interruptions"][0]["checkpoint"],500,504,e["interruptions"][0]["exit"]),
          (e["interruptions"][0]["checkpoint"],e["interruptions"][1]["checkpoint"],504,507,e["interruptions"][1]["exit"]),
          (e["interruptions"][1]["checkpoint"],e["resumed"],507,509,0)]
    if not all(refs[i][-1]!=0 for i in (2,3)):raise ValueError("Missing real controller interruption")
    states=[];worker_ids=set()
    for i,(start,end,lo,hi,exitcode) in enumerate(refs):
        record=e['segments'][i];body=json.loads(artifact(record['worker']).read_text())
        if (record['exit']!=exitcode or body['worker_id']!=record['launched_worker_id'] or body['worker_id'] in worker_ids or body['code_sha']!=e['code_sha'] or
                any(body[k]!=e[k] for k in ('machine_name','gpu','device')) or body['start_checkpoint_sha']!=start['sha256'] or
                body['end_checkpoint_sha']!=end['sha256'] or body['start_step']!=lo or body['end_step']!=hi):
            raise ValueError("Replay process identity or start/end chain mismatch")
        from DualRep_Dual.v3.replay_process import validate_start
        ready=json.loads(artifact(record['start']).read_text());grant=json.loads(artifact(record['grant']).read_text())
        validate_start(ready,grant,record['launched_pid'],record['launched_worker_id'])
        if (body['pid']!=ready['pid'] or grant['ready_sha']!=record['start']['sha256'] or
                body['startup']!=dict(ready_sha=record['start']['sha256'],grant_sha=record['grant']['sha256'])):
            raise ValueError("Replay worker does not bind authorized OS process instance")
        stop=record['stop']
        if (stop['worker_pid']!=ready['pid'] or stop['launcher_pid']!=record['launched_pid'] or
                stop['worker_absent'] is not True or stop['launcher_exit']!=exitcode):
            raise ValueError("Incomplete actual process exit verification")
        if i in (2,3):
            if stop['kind']!='controller_kill' or stop['observed_before_kill']!=grant['chain'] or stop['worker_exit']==0:
                raise ValueError("Controller did not terminate the same paused worker process")
        elif stop['kind']!='normal' or stop['observed_before_kill'] is not None or stop['worker_exit']!=0:
            raise ValueError("Continuous worker did not exit normally")
        worker_ids.add(body['worker_id']);artifact(record['console'])
        for ref,step in ((start,lo),(end,hi)):
            payload=read_resume(artifact(ref))[1]
            if (payload["step"]!=step or payload["source_index_hash"]!=e['parent_sha256'] or payload["v3_warmup_sha256"]!=e['warmup_sha256']
                    or procedure_identity(load_config(overrides=payload["config"]))!=e["recipe_sha"]):
                raise ValueError("Replay boundary payload identity mismatch")
            if ref is start:
                h=digest_state({k:payload[k] for k in EXACT_FIELDS})
                if body['restore']!=dict(step=lo,checkpoint_sha=start['sha256'],before=h,after=h,atol=0,rtol=0):
                    raise ValueError("Missing genuine exact reload at process startup")
        lines=artifact(record['log']).read_bytes().splitlines()
        if body['log_sha']!=record['log']['sha256'] or [json.loads(l)['step'] for l in lines]!=list(range(501,hi+1)):
            raise ValueError("Replay process log does not cover exact interval")
        if i in (3,4) and lines[:len(states[-1])]!=states[-1]:raise ValueError("Resumed log overwrote the prior process prefix")
        if i in (0,1,4):
            final_ref=e[{0:'full_log',1:'repeat_log',4:'resumed_log'}[i]]
            if record['log']['sha256']!=final_ref['sha256'] or artifact(final_ref).read_bytes().splitlines()!=lines:
                raise ValueError("Endpoint log differs from actual worker log")
        if i in (2,3):
            event=e['interruptions'][i-2]
            if event['event']!='controller_killed_paused_child' or event['worker']['sha256']!=record['worker']['sha256']:
                raise ValueError("Controller did not witness this worker stop")
            marker=json.loads(artifact(event['marker']).read_text())
            if marker!=dict(step=hi,sha256=end['sha256']):raise ValueError("Interrupted state did not reach committed pause")
        states.append(lines)
    return True


def verify_common_fork(e):
    # Recover the exact expected fork from the locally retained real common checkpoint and verified parent.
    from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
    from DualRep_Dual.v3.recovery import fork_warmup
    warm=artifact(e["warmup"]);seq=load_joint_trajectory(Path(e['joints']));seq.verify_integrity()
    if file_hash(warm)!=e['warmup_sha256'] or seq.index_hash!=e['parent_sha256']:raise ValueError("Replay warmup/parent changed")
    seal=verify_train_paths(Path(e['prepare']),load_config(overrides=read_resume(artifact(e['fork']))[1]['config']).data)
    if seal['sha256']!=e['train_seal'] or seal['placement_fingerprint']!=e['placement_fingerprint'] or seal['scene']!=e['scene']:
        raise ValueError("Replay source changed")
    require_current_initialization(seal)
    fork=read_resume(artifact(e["fork"]))[1]
    with tempfile.TemporaryDirectory(prefix="verify_v3_common_fork_") as td:
        expected=Path(td)/'expected500.pt';fork_warmup(warm,expected,load_config(overrides=fork['config']),seq,e['warmup_sha256'])
        exp=read_resume(expected)[1]
        if digest_state({k:exp[k] for k in EXACT_FIELDS})!=digest_state({k:fork[k] for k in EXACT_FIELDS}):
            raise ValueError("Replay fork does not reproduce the agreed common step500 state")


def recovery_metrics(e):
    validate_chain(e)
    verify_common_fork(e)
    payloads=[read_resume(artifact(e[n]))[1] for n in ("full","continuous_repeat","resumed")]
    if any(p["step"]!=509 or p["source_index_hash"]!=e["parent_sha256"] or p["v3_warmup_sha256"]!=e["warmup_sha256"]
           or procedure_identity(load_config(overrides=p["config"]))!=e["recipe_sha"] for p in payloads):raise ValueError("Replay endpoint identity")
    a,b,c=payloads
    metrics=calibrated(*[{k:p[k] for k in ("position","appearance","optimizer")} for p in payloads])
    for k in ("scheduler","rng","v3_basis_digest"):
        if not(compare(a[k],b[k],True) and compare(a[k],c[k],True)):raise ValueError("Replay discrete mismatch: "+k)
    logs=[]
    for k in ("full_log","repeat_log","resumed_log"):
        rows=[json.loads(l) for l in artifact(e[k]).read_text().splitlines()]
        if [r["step"] for r in rows]!=list(range(501,510)):raise ValueError("Incomplete sample timeline")
        logs.append(rows)
    timelines=[[(r["step"],r["frame"],r["camera"]) for r in rows] for rows in logs]
    if not timelines[0]==timelines[1]==timelines[2]:raise ValueError("Different sampled timeline")
    losses=[np.array([r["loss"] for r in rs],dtype=np.float64) for rs in logs]
    images=[np.load(artifact(e[k]),allow_pickle=False) for k in ("full_render","repeat_render","resume_render")]
    layouts=e["render_layouts"]
    if len(layouts)!=3 or not layouts[0]==layouts[1]==layouts[2] or len(layouts[0])!=2:raise ValueError("Probe native RGB layouts differ")
    expected=validate_native_layout(layouts[0],expected_render_layout(Path(e['prepare']),load_config(overrides=a['config'])))
    if any(i.shape!=(expected,) or i.dtype!=np.float32 for i in images):raise ValueError("Probe native RGB payload/layout mismatch")
    def close(x,y):
        return bool(x.shape==y.shape and x.size and np.isfinite(x).all() and np.isfinite(y).all() and np.allclose(x,y,atol=ATOL,rtol=RTOL))
    if len(e["interruptions"])!=2:raise ValueError("Require two forced interrupts")
    for i,event in enumerate(e["interruptions"]):
        ck=artifact(event["checkpoint"]);p=read_resume(ck)[1]
        if (p["step"]!=504+3*i or event["exit"]==0 or event["event"]!="controller_killed_paused_child" or p["source_index_hash"]!=e["parent_sha256"]):raise ValueError("Invalid interruption")
        receipt=json.loads(artifact(event["reload"]).read_text());h=digest_state({k:p[k] for k in EXACT_FIELDS})
        if receipt!=dict(step=p["step"],checkpoint_sha=event["checkpoint"]["sha256"],before=h,after=h,atol=0,rtol=0):raise ValueError("Missing actual byte-exact reloaded state")
    rgb = {name: native_rgb_views(images[left], images[right], layouts[0])
           for name, left, right in (("full_vs_resumed", 0, 2), ("full_vs_repeat", 0, 1),
                                      ("repeat_vs_resumed_diagnostic", 1, 2))}
    return dict(tensors=metrics,timeline_exact=True,losses=[v.tolist() for v in losses],render_metrics=rgb,
                loss_pass=close(losses[0],losses[2]),render_pass=rgb["full_vs_resumed"]["passed"],
                continuous_loss_pass=close(losses[0],losses[1]),continuous_render_pass=rgb["full_vs_repeat"]["passed"],
                render_linf=float(np.abs(images[0]-images[2]).max()),continuous_render_linf=float(np.abs(images[0]-images[1]).max()),
                loss_atol=ATOL,loss_rtol=RTOL)


def verify_recovery(e):
    if e.get("native_rgb_protocol") != RGB_PROTOCOL or e.get("code_sha") != code_identity():
        raise ValueError("Regenerate replay with the current native RGB protocol and code")
    m=recovery_metrics(e)
    failed=[k for k,v in m["tensors"].items() if not v["passed"]]
    if failed or not all(m[k] for k in ("loss_pass","render_pass","continuous_loss_pass","continuous_render_pass")):raise ValueError("Replay numeric mismatch: "+str(failed[:12])+" loss/render="+str((m["loss_pass"],m["render_pass"])))
    return True


def verify_transport_members(manifest,render_record,recovery,recovery_sha,read_member):
    """Walk verified named archive members including every parent shard, not metadata-only hashes."""
    from pathlib import PurePosixPath
    from DualRep_Dual.utils.io import object_hash
    files=manifest['files']
    if (render_record.get('schema')!=REPLAY_SCHEMA or render_record.get('step')!=509 or
            render_record['checkpoint_sha']!=recovery['full']['sha256'] or
            render_record['recovery_sha']!=recovery_sha):
        raise ValueError("Render is not at the exact representative replay full509 boundary")
    for key in ("parent_sha256","warmup_sha256","placement_fingerprint","recipe_sha","code_sha","scene","seed","arm","train_seal","revision"):
        if render_record[key]!=recovery[key]:raise ValueError("Wrong rendered recovery subject: "+key)
    for relative,sha in (('relative_checkpoint',render_record['checkpoint_sha']),('relative_parent',render_record['parent_sha256']),
                         ('relative_warmup',render_record['warmup_sha256']),('relative_recovery',recovery_sha)):
        if files.get(render_record[relative])!=sha:raise ValueError("Missing transferred "+relative)
    index=json.loads(read_member(render_record["relative_parent"]))
    prefix=PurePosixPath(render_record["relative_parent"]).parent
    from DualRep_Dual.v3.dataset import frames
    if [r['frame'] for r in index['frames']]!=list(frames(recovery['scene'])):raise ValueError("Incomplete parent inventory")
    seen=set()
    for row in index["frames"]:
        f=PurePosixPath(row['file'])
        if f.is_absolute() or '..' in f.parts or f in seen:raise ValueError("Unsafe/duplicate parent shard")
        seen.add(f)
        if files.get((prefix/f).as_posix())!=row['sha256']:raise ValueError("Parent shard not actually transported")
    seal=json.loads(read_member(render_record['relative_seal']));sha=seal.pop('sha256')
    if sha!=object_hash(seal) or sha!=recovery['train_seal']:raise ValueError("Archive train seal identity mismatch")
    return True


def verify_roundtrip(e, *, return_metrics=False):
    # Read both manifests and arrays by digest directly from verified archives. Absolute producer paths are only metadata.
    import io,zipfile
    from DualRep_Dual.v3.archive import validate_bundle
    def archive_of(label,ref,manifest_ref):
        rebound=e.get('rebound_'+label+'_bundle',ref)
        if rebound['sha256']!=ref['sha256']:raise ValueError('Rebound bundle bytes differ')
        path=artifact(rebound);m=validate_bundle(path)
        def load_exact(digest):
            candidates=[n for n,h in m['files'].items() if h==digest]
            if not candidates:raise ValueError('Required '+label+' artifact not in signed archive')
            with zipfile.ZipFile(path) as z:return z.read(candidates[0])
        data=json.loads(load_exact(manifest_ref['sha256']))
        return m,data,load_exact
    manifest,source,read_source=archive_of('source',e['bundle'],e['source'])
    dm,dest,read_dest=archive_of('destination',e['destination_bundle'],e['destination'])
    for k in ("checkpoint_sha","parent_sha256","warmup_sha256","placement_fingerprint","recipe_sha","code_sha","scene","seed","arm"):
        if source[k]!=dest[k] or k in e and source[k]!=e[k]:raise ValueError("Transport source/destination differs: "+k)
    if (manifest['files'].get(source['relative_checkpoint'])!=source['checkpoint_sha'] or manifest['files'].get(source['relative_parent'])!=source['parent_sha256']
            or source['warmup_sha256'] not in manifest['files'].values() or source['image']['sha256'] not in manifest['files'].values()):
        raise ValueError("Rendered checkpoint not bound to exchanged bytes")
    if "5080" not in dest["device"] or source["gpu"]!=e["gpu"]:raise ValueError("Requires source GPU and actual 5080 destination")
    if 'machine_name' in e and (not source.get('render_id') or not dest.get('render_id') or source['render_id']==dest['render_id']
            or (e['host']!='B' and source.get('machine_name')==dest.get('machine_name')) or source.get('machine_name')!=e['machine_name'] or manifest['host']!=e['host'] or dm['host']!='B'
            or source.get('code_sha')!=e['code_sha']):raise ValueError("Transfer source/hub identity mismatch")
    if 'machine_name' in e:
        recovery_ref=e['recovery'];r=json.loads(artifact(recovery_ref).read_text())
        if r.get('schema')!=REPLAY_SCHEMA or r.get('native_rgb_protocol')!=RGB_PROTOCOL or r.get('code_sha')!=code_identity() or any(r[k]!=e[k] for k in ("host","revision","code_sha","machine_name","gpu")):
            raise ValueError("Wrong representative recovery subject")
        equal_host=source.get('machine_name')==dest.get('machine_name')
        if (not dest.get('gpu','').startswith('GPU-') or not dest.get('machine_name') or
                source['gpu']==dest['gpu'] and not equal_host or
                e['host']=='B' and not equal_host or e['host']!='B' and equal_host):
            raise ValueError("Local loopback cannot stand for another physical host")
        if e['mode']!=('local_loopback' if e['host']=='B' else 'cross_host') or source.get('received_bundle_sha') is not None or dest.get('received_bundle_sha')!=e['bundle']['sha256']:
            raise ValueError("Destination did not bind the verified source bundle")
        for m,rr,read in ((manifest,source,read_source),(dm,dest,read_dest)):
            verify_transport_members(m,rr,r,recovery_ref['sha256'],lambda n:read(m['files'][n]))
    for label,record in (('source',source),('destination',dest)):
        image_ref=e.get('rebound_'+label+'_image')
        if image_ref is not None:
            if image_ref['sha256']!=record['image']['sha256']:raise ValueError('Rebound image digest differs')
            artifact(image_ref)
    x=np.load(io.BytesIO(read_source(source['image']['sha256'])),allow_pickle=False)
    y=np.load(io.BytesIO(read_dest(dest['image']['sha256'])),allow_pickle=False)
    if "machine_name" in e:
        layout=source["render_layout"]
        cfg=load_config(overrides=read_resume(artifact(r['full']))[1]['config'])
        expected=validate_native_layout(layout,expected_render_layout(Path(r['prepare']),cfg))
        if layout!=dest["render_layout"] or x.shape!=(expected,) or x.dtype!=np.float32 or y.dtype!=np.float32:
            raise ValueError("Transport native RGB shape/camera/step mismatch")
        metrics = native_rgb_views(x, y, layout)
        if not metrics["passed"]:
            raise ValueError("Transport native RGB triplet failed: " + str(metrics["views"]))
        if "rgb_metrics" in e and e["rgb_metrics"] != metrics:
            raise ValueError("Transport RGB metrics disagree with the bound arrays")
        return metrics if return_metrics else True

    # Historical unlabelled archive smoke: never allow it to issue admission metrics,
    # apply a tolerance, or treat a modern bundle stripped of identity as legacy.
    modern_keys = ("schema", "render_id", "machine_name", "render_layout", "recovery",
                   "received_bundle_sha", "mode", "rgb_metrics")
    if (return_metrics or any(k in obj for obj in (e, source, dest) for k in modern_keys)):
        raise ValueError("Missing transport identity for native RGB admission")
    if (x.ndim != 2 or x.shape[-1] != 3 or not x.size or x.shape != y.shape or x.dtype != y.dtype or
            x.dtype not in (np.float32, np.float64) or not np.isfinite(x).all() or not np.array_equal(x, y)):
        raise ValueError("Unlabelled archive diagnostic requires identical finite RGB triples")
    return True


def worker(args):
    from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
    from DualRep_Dual.skins.trainer import train_skins
    from DualRep_Dual.v3.replay_process import worker_handshake
    startup=worker_handshake(args.receipt,args.invocation)
    c=load_config(args.config);verify_train_paths(Path(c.data.source_path).parent,c.data)
    if Path(tempfile.gettempdir()).resolve() not in args.run.resolve().parents:raise ValueError("Replay worker requires temporary directory")
    seq=load_joint_trajectory(args.joints,c.memory.joint_cache_frames)
    import uuid
    from DualRep_Dual.v3.preflight import hardware
    run_id=args.invocation;start_sha=file_hash(args.checkpoint);start_step=read_resume(args.checkpoint)[1]['step'];hw=hardware()
    restore=None
    def record(expected,actual):
        nonlocal restore
        restore=exact_receipt(expected,actual,args.checkpoint)
        atomic_json(args.run/f"reloaded_{expected['step']}.json",restore)
    def commit(ck):
        if restore is None or args.receipt.exists():raise ValueError("Missing restore or duplicate process receipt")
        log=args.receipt.with_suffix('.jsonl')
        shutil.copyfile(args.run/"stage2/train_log.jsonl",log)
        atomic_json(args.receipt,dict(worker_id=run_id,pid=os.getpid(),startup=startup,start_step=start_step,start_checkpoint_sha=start_sha,
             end_step=read_resume(ck)[1]['step'],end_checkpoint_sha=file_hash(ck),log_sha=file_hash(log),
             code_sha=code_identity(),restore=restore,gpu=os.environ["CUDA_VISIBLE_DEVICES"],**hw))
    ck=train_skins(c,seq,args.run,resume_checkpoint=args.checkpoint,stop_at=509,record_vram=True,
                   on_replay_restore=record,on_replay_pause=commit)
    commit(ck)


def probe(args):
    from DualRep_Dual.v3.operations import recipe,seal_config
    from DualRep_Dual.v3.recovery import fork_warmup
    from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
    prep=args.prepare.resolve();seal=verify_train(prep);require_current_initialization(seal);c=recipe(seal["scene"],args.seed,prep,args.arm)
    c.train.checkpoint_every=3;c.train.log_every=1
    seq=load_joint_trajectory(args.joints);seq.verify_integrity()
    from DualRep_Dual.v3.preflight import hardware
    identity=dict(**hardware(),scene=seal["scene"],arm=args.arm,seed=args.seed,host=args.host,gpu=os.environ["CUDA_VISIBLE_DEVICES"],revision=args.revision,
        train_seal=seal["sha256"],placement_fingerprint=seal["placement_fingerprint"],recipe_sha=procedure_identity(c),
        code_sha=code_identity(),parent_sha256=seq.index_hash,warmup_sha256=file_hash(args.warmup))
    out=args.output.resolve()
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="v3_native_replay_") as tmp:
        root=Path(tmp);config=root/"config.yaml";seal_config(config,c)
        fork=out/"fork.pt";fork_warmup(args.warmup,fork,c,seq,identity["warmup_sha256"])
        interruptions=[];segments=[]
        def launch(run,resume,pause=None):
            env=os.environ.copy();env.pop("DUALREP_V3_DIAGNOSTIC_PAUSE",None)
            if pause:env["DUALREP_V3_DIAGNOSTIC_PAUSE"]=str(pause)
            console=out/f"{run.name}_{pause or 'finish'}.log"
            import uuid
            invocation=uuid.uuid4().hex
            receipt=out/f"{run.name}_{pause or 'finish'}_worker.json"
            cmd=[sys.executable,"-B","-m","DualRep_Dual.v3.replay","worker",str(config),str(args.joints),str(run),str(resume),str(receipt),invocation]
            from DualRep_Dual.v3.replay_process import authorize_worker,finish_worker,abort_worker,handshake_paths
            def add_segment(stop):
                body=json.loads(receipt.read_text())
                if body['pid']!=ready['pid'] or body['worker_id']!=invocation:raise ValueError("Controller did not launch this actual worker")
                start,go=handshake_paths(receipt)
                segment=dict(worker=bind(receipt),log=bind(receipt.with_suffix('.jsonl')),console=bind(console),exit=stop['launcher_exit'],
                             launched_worker_id=invocation,launched_pid=proc.pid,start=bind(start),grant=bind(go),stop=stop)
                segments.append(segment);return segment
            with console.open("x") as log:
                proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
                ready=grant=None
                try:
                    ready,grant=authorize_worker(proc,receipt,invocation)
                    if not pause:
                        add_segment(finish_worker(proc,ready,grant,False));return
                    marker=run/"stage2/diagnostic_paused.json";deadline=time.monotonic()+900
                    while time.monotonic()<deadline and proc.poll() is None:
                        if marker.exists():
                            body=json.loads(marker.read_text())
                            ck=run/"stage2/checkpoints/latest_resume.pt"
                            if body["step"]!=pause or body["sha256"]!=file_hash(ck):raise ValueError("Invalid pause")
                            stop=finish_worker(proc,ready,grant,True);exitcode=stop['launcher_exit']
                            dst=out/f"interrupted_{pause}.pt";shutil.copyfile(ck,dst)
                            proof=out/f"pause_{pause}.json";shutil.copyfile(marker,proof);marker.unlink()
                            segment=add_segment(stop)
                            interruptions.append(dict(checkpoint=bind(dst),exit=exitcode,event="controller_killed_paused_child",
                                                      console=bind(console),worker=segment['worker'],marker=bind(proof)))
                            return
                        time.sleep(.1)
                    raise RuntimeError("No committed pause within probe window")
                finally:
                    abort_worker(proc,ready,grant)
        full=root/"full";repeat=root/"continuous_repeat";split=root/"resumed"
        launch(full,fork);launch(repeat,fork)
        launch(split,fork,504);launch(split,split/'stage2/checkpoints/latest_resume.pt',507)
        launch(split,split/"stage2/checkpoints/latest_resume.pt")
        for i,event in enumerate(interruptions):
            dst=out/f"reloaded_{504+3*i}.json";shutil.copyfile(split/dst.name,dst);event["reload"]=bind(dst)
        refs={};layouts=[]
        for run,label,logkey,imkey in ((full,"full","full_log","full_render"),(repeat,"continuous_repeat","repeat_log","repeat_render"),(split,"resumed","resumed_log","resume_render")):
            ck=out/(label+".pt");shutil.copyfile(run/"stage2/checkpoints/latest_resume.pt",ck);refs[label]=bind(ck)
            log=out/(label+".jsonl");shutil.copyfile(run/"stage2/train_log.jsonl",log);refs[logkey]=bind(log)
            im=out/(label+".npy");raw,sz=render_probe(ck,args.joints,prep,True)
            np.save(im,raw);layouts.append(sz);refs[imkey]=bind(im)
        record=dict(schema=REPLAY_SCHEMA,native_rgb_protocol=RGB_PROTOCOL,**identity,**refs,fork=bind(fork),warmup=bind(args.warmup),joints=str(args.joints.resolve()),prepare=str(prep),segments=segments,interruptions=interruptions,render_layouts=layouts)
        atomic_json(out/"recovery.json",record)
        m=recovery_metrics(record);atomic_json(out/"calibration.json",m)
        verify_recovery(record)


def render(args):
    """Render an exact replay endpoint locally, or from the verified received source bundle."""
    from DualRep_Dual.v3.preflight import hardware
    from DualRep_Dual.v3.operations import recipe
    from DualRep_Dual.v3.archive import validate_bundle
    from zipfile import ZipFile
    r=json.loads(args.recovery.read_text());rsha=file_hash(args.recovery);hw=hardware()
    gpu=os.environ["CUDA_VISIBLE_DEVICES"]
    seal=verify_train(args.prepare);_,p=read_resume(args.checkpoint);cfg=load_config(overrides=p["config"])
    if r.get('schema')!=REPLAY_SCHEMA or r.get('native_rgb_protocol')!=RGB_PROTOCOL or r['code_sha']!=code_identity() or p['step']!=509 or file_hash(args.checkpoint)!=r['full']['sha256']:
        raise ValueError("Only the selected exact replay full509 endpoint is transportable")
    if (file_hash(args.warmup)!=r['warmup_sha256'] or p['v3_warmup_sha256']!=r['warmup_sha256'] or
            file_hash(args.joints/'index.json')!=r['parent_sha256'] or p['source_index_hash']!=r['parent_sha256'] or
            seal["sha256"]!=r['train_seal'] or seal["placement_fingerprint"]!=r['placement_fingerprint'] or
            procedure_identity(cfg)!=r['recipe_sha'] or args.arm!=r['arm'] or cfg.train.seed!=r['seed'] or seal['scene']!=r['scene'] or
            procedure_identity(recipe(r['scene'],r['seed'],args.prepare,args.arm))!=r['recipe_sha']):
        raise ValueError("Render input differs from verified representative")
    import uuid
    manifest=dict(schema=REPLAY_SCHEMA,render_id=uuid.uuid4().hex,step=509,recovery_sha=rsha,
                  checkpoint_sha=file_hash(args.checkpoint),parent_sha256=file_hash(args.joints/"index.json"),
                  warmup_sha256=file_hash(args.warmup),placement_fingerprint=seal["placement_fingerprint"],recipe_sha=procedure_identity(cfg),
                  code_sha=code_identity(),scene=seal["scene"],seed=cfg.train.seed,arm=args.arm,
                  train_seal=seal['sha256'],revision=r['revision'],gpu=gpu,relative_checkpoint=args.relative_checkpoint,
                  relative_parent=args.relative_parent,relative_warmup=args.relative_warmup,relative_seal=args.relative_seal,
                  relative_recovery=args.relative_recovery,received_bundle_sha=None,**hw)
    if args.received_bundle:
        b=validate_bundle(args.received_bundle)
        if b['host']!=r['host'] or '5080' not in hw['device'] or (r['host']=='B')!=(hw['machine_name']==r['machine_name']):
            raise ValueError("Received evidence must be rendered on the designated 5080; only B may loop back")
        with ZipFile(args.received_bundle) as z:verify_transport_members(b,manifest,r,rsha,z.read)
        manifest['received_bundle_sha']=file_hash(args.received_bundle)
    else:
        if r['machine_name']!=hw['machine_name'] or gpu!=r['gpu']:raise ValueError("Source render not on the actual representative device")
        verify_recovery(r)
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    image=args.output/"rgb.npy";rgb,layout=render_probe(args.checkpoint,args.joints,args.prepare,True);np.save(image,rgb)
    manifest.update(render_layout=layout,image=bind(image))
    atomic_json(args.output/"render.json",manifest)


def main():
    parser=argparse.ArgumentParser();subs=parser.add_subparsers(dest="mode",required=True)
    p=subs.add_parser("worker");p.add_argument("config",type=Path);p.add_argument("joints",type=Path);p.add_argument("run",type=Path);p.add_argument("checkpoint",type=Path);p.add_argument("receipt",type=Path);p.add_argument("invocation")
    p=subs.add_parser("probe");p.add_argument("prepare",type=Path);p.add_argument("joints",type=Path);p.add_argument("warmup",type=Path);p.add_argument("output",type=Path);p.add_argument("--arm",required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--host",required=True);p.add_argument("--revision",required=True);p.add_argument("--execute",action="store_true")
    p=subs.add_parser("render");p.add_argument("prepare",type=Path);p.add_argument("joints",type=Path);p.add_argument("checkpoint",type=Path);p.add_argument("output",type=Path);p.add_argument("--arm",required=True);p.add_argument("--relative-checkpoint",required=True);p.add_argument("--relative-parent",required=True)
    p.add_argument("--warmup",required=True,type=Path);p.add_argument("--recovery",required=True,type=Path)
    p.add_argument("--relative-warmup",required=True);p.add_argument("--relative-recovery",required=True);p.add_argument("--relative-seal",required=True)
    p.add_argument("--received-bundle",type=Path,help="Verified source ZIP required on the 5080 receiver (including B local loopback)")
    a=parser.parse_args()
    if a.mode=="worker":worker(a)
    elif a.mode=="render":render(a)
    elif a.execute:probe(a)
    else:print("No updates: --execute is required for the temporary 9-step control + twice-killed replay")


if __name__=="__main__":main()
