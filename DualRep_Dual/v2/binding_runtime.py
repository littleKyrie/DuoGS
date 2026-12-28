"""Instance-local M3 trainer hooks. No global patch, renderer mutation or random draw."""
import hashlib
import io
import json
import math
import os
import time as clock
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
import torch

from .binding import GROUPS,GATES,ROUTES,build_operators,directional_audit,gate_value,local_terms
from .binding_evidence import FORMAT,LOW_SUPPORT_Q,mapping_hash,seeds_hash,validate_ownership
from .field import unpacked
from .inputs import child


class BindingRuntime:
    def __init__(self,evidence,group,gate,run,config,traj,*,inputs_hash,warm_sha,expected_field_index,route="F_M",
                 alpha=.5,conservative=False,radius_multiplier=2., cache_mib=None, mapping_frames=None):
        if group not in GROUPS or gate not in GATES or route not in ROUTES or type(conservative)!=bool:
            raise ValueError("Unknown M3 variant")
        if (not 0<=alpha<1 or not math.isfinite(radius_multiplier) or radius_multiplier<=0 or
                config.train.relocation):
            raise ValueError("Invalid M3 recipe or unsafe relocation")
        self.root = Path(evidence).resolve(strict=True)
        blob=(self.root/"index.json").read_bytes()
        if hashlib.sha256(blob).hexdigest()!=expected_field_index:
            raise ValueError("Frozen field index hash differs from signed branch parent")
        self.index=json.loads(blob)
        idx=self.index
        expected = dict(format=FORMAT,inputs_hash=inputs_hash,archive_hash=traj.index_hash,warm_sha=warm_sha,
                        route=route,generation=0,low_support_q=LOW_SUPPORT_Q,warm_step=config.train.warmup_steps)
        if any(idx.get(k)!=v for k,v in expected.items()) or [r["frame"] for r in idx["records"]]!=traj.frames:
            raise ValueError("M3 evidence archive, inputs, warm generation, route, step or frames differ")
        self.records = {r["frame"]:r for r in idx["records"]}
        self.frame_for_time = {traj.time(f):f for f in traj.frames}
        if len(self.frame_for_time)!=len(traj.frames):
            raise ValueError("Nonunique archive times")
        self.run = Path(run)
        self.group,self.gate,self.route,self.alpha,self.low = group,gate,route,alpha,conservative
        self.multiplier,self.traj = radius_multiplier,traj
        self.step = idx["warm_step"]
        self.model=None
        # Operational knobs only: no change to signed scientific hyperparameters.
        # 0 MiB preserves the historical one-frame path, useful for replay.
        self.cache_mib = self._budget(cache_mib, "DUALREP_BINDING_CACHE_MIB", 0)
        self.mapping_frames = self._budget(mapping_frames, "DUALREP_BINDING_MAPPING_FRAMES", 0)
        self.cache = None
        self.frame_cache = OrderedDict()
        self.cache_used = self.cache_peak = 0
        self.profile = Counter()
        self.profile_calls = Counter()
        self.profile["hits"] = self.profile["misses"] = 0
        self.active_entry = None
        self.log_every=max(1,config.train.log_every)
        self.final_step=config.train.iterations

    @staticmethod
    def _budget(value, name, default):
        value = os.getenv(name, str(default)) if value is None else value
        if isinstance(value, str) and value.isdecimal():
            value = int(value)
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
        return value

    def _mark(self, name, start):
        self.profile[name] += clock.perf_counter()-start
        self.profile_calls[name] += 1

    def cache_report(self):
        return dict(operator_cache_mib=self.cache_mib, mapping_cache_frames=self.mapping_frames,
                    retained_frames=len(self.frame_cache), retained_peak_bytes=self.cache_peak,
                    counts=dict(self.profile_calls), times_and_hits=dict(self.profile))

    def attach(self,model):
        if self.model is model:
            return
        if self.model is not None:
            raise ValueError("Cannot reuse binding runtime with another model")
        p=model.position
        if p.strategy_id!="local_anchor" or seeds_hash(p)!=self.index["seeds_hash"]:
            raise ValueError("Stale skin seed identity or generation")
        if self.group=="U":
            # The configured A warmup freezes offsets. Changing R is discontinuous
            # for nonzero z; do not rewrite offsets, Adam moments or the signed recipe.
            native = (p.seeds.spacing*p.config.offset_radius).to(p.radius)
            desired = native*self.multiplier
            if torch.equal(p.radius,native):
                if self.multiplier!=1 and torch.count_nonzero(p.offset.detach()).item():
                    raise ValueError("Uniform-radius fork requires zero warmup offsets")
                with torch.no_grad():
                    p.radius.copy_(desired)
            elif not torch.equal(p.radius,desired):
                raise ValueError("Unrecognized radius in U checkpoint")
        if self.mapping_frames:
            # LocalMapping contains CPU-only deterministic, frozen frame mappings.
            # Never use an unbounded option or change the signed neighbor recipe.
            p.mapping.cache.capacity = min(len(self.records), self.mapping_frames)
        self.model=model
        if self.cache_mib or self.mapping_frames:
            print("Binding operational cache: "+json.dumps(self.cache_report()), flush=True)

    def _frame(self,p,f):
        r = self.records[f]
        start = clock.perf_counter()
        mapping = p.mapping.get(f)
        self._mark("mapping_get_s", start)
        start = clock.perf_counter()
        # Mapping is CPU-only: compare concrete neighbor/owner/transport layout
        # rather than assuming shape, identity count, or a shared timestamp is enough.
        if mapping_hash(mapping)!=r["map_hash"]:
            raise ValueError(f"Mapping changed since warm evidence: frame {f}")
        owners=p.seeds.context["owners"].numpy()
        refs=p.seeds.context["ref_frames"].numpy()
        validate_ownership(owners,refs,self.traj.count,self.traj.frames)
        # Cached tensors already derive from bytes authenticated on the cache miss.
        # Disk replacements do not change the active cached frame.
        self._mark("mapping_owner_hash_s", start)
        if self.cache_mib and f in self.frame_cache:
            entry = self.frame_cache[f]
            self.frame_cache.move_to_end(f)
            if not np.array_equal(owners,entry["owners"]) or not np.array_equal(refs,entry["refs"]):
                raise ValueError("Owner/reference changed")
            if entry["result"][0][0].device != p.offset.device or entry["result"][0][0].dtype != p.offset.dtype:
                raise ValueError("Model device or dtype changed inside Binding run")
            self.profile["hits"] += 1
            self.active_entry = entry
            self.audit_source = entry["source"]
            self.audit_pair = entry["pair"]
            self.cache = (f,entry["owners"],entry["refs"],entry["result"])
            return entry["result"]
        if self.cache is not None and self.cache[0]==f:
            if not np.array_equal(owners,self.cache[1]) or not np.array_equal(refs,self.cache[2]):
                raise ValueError("Owner/reference changed")
            self.profile["hits"] += 1
            return self.cache[-1]
        self.profile["misses"] += 1
        path=child(self.root,r["file"])
        if r["file"]!=f"frame_{f}.npz":
            raise ValueError("Binding frame path mismatch")
        start = clock.perf_counter()
        blob=path.read_bytes()
        self._mark("field_read_s", start)
        start = clock.perf_counter()
        if hashlib.sha256(blob).hexdigest()!=r["sha256"]:
            raise ValueError("Binding frame file mismatch")
        self._mark("field_sha_s", start)
        start = clock.perf_counter()
        with np.load(io.BytesIO(blob),allow_pickle=False) as a:
            if any(a[name].dtype.kind not in "iu" or a[name].shape!=owners.shape
                   for name in ("owner","reference","skin_id","generation")):
                raise ValueError("Invalid owner/identity/generation vector layout")
            if (int(a["frame_id"])!=f or not np.array_equal(a["owner"],owners) or
                    not np.array_equal(a["reference"],refs) or not np.array_equal(a["joint_id"],self.traj.frame(f).ids.numpy()) or
                    not np.array_equal(a["skin_id"],np.arange(len(owners))) or not np.all(a["generation"]==0) or
                    not np.array_equal(a["mapping_valid"], ~mapping.fallback.numpy())):
                raise ValueError(f"Stale owner/ID/generation/mapping in frame {f}")
            fj,fs=unpacked(a["joint_"+self.route][owners]),unpacked(a["skin_"+self.route])
            qj,qs=a["joint_q"][owners],a["skin_q"]
            g=gate_value(self.gate,a["mapping_valid"],a["joint_valid"][owners],a["skin_valid"],
                         a["joint_n"][owners],a["skin_n"],qj,qs,a["skin_r"],
                         (qj<LOW_SUPPORT_Q)&(qs<LOW_SUPPORT_Q) if self.low else None)
            # Copy this input so a cached operator never aliases a mutable mapping.
            t=mapping.offset_transform.numpy().copy() if self.cache_mib else mapping.offset_transform.numpy()
            self._mark("field_unpack_gate_s", start)
            start = clock.perf_counter()
            b,k,extra=build_operators(fj,fs,t,g,self.group,self.alpha)
            self._mark("numpy_operator_s", start)
            start = clock.perf_counter()
            # X uses the same T, gate and eigenvalue handling as the actual X arm.
            # Capture counterfactuals only for logged steps (including cache hits).
            self.audit_source=(fj,fs,t,g)
            self.audit_pair=None
            stats=dict(gate_mean=float(g.mean()),active_fraction=float((g>0).mean()),
                       delta_K_mean=float(extra["delta_K"].mean()),K_norm_mean=float(np.linalg.norm(k,axis=(1,2)).mean()),
                       changed_direction_fraction=float((extra["delta_K"]>1e-7).mean()) if self.group=="X" else None,
                       separated_fraction=float(extra["separated"].mean()),
                       valid_mapping_fraction=float(a["mapping_valid"].mean()),
                       dual_low_fraction=float(((qj<LOW_SUPPORT_Q)&(qs<LOW_SUPPORT_Q)).mean()))
        self._mark("operator_stats_s", start)
        start = clock.perf_counter()
        result = ([torch.as_tensor(v,dtype=p.offset.dtype,device=p.offset.device) for v in (b,k,g,t)],stats)
        self._mark("tensor_transfer_host_wall_s", start)
        owned, reference = owners.copy(), refs.copy()
        self.cache = (f,owned,reference,result)
        self.active_entry = None
        if self.cache_mib:
            # Conservative retained-byte count: source arrays + ready tensors +
            # a full two-counterfactual reserve (regardless of operator aliasing).
            # The single active frame remains mandatory even if the user chooses
            # an undersized budget. Additional cached entries always fit.
            size = (owned.nbytes + reference.nbytes
                    + sum(v.nbytes for v in self.audit_source)
                    + sum(v.numel()*v.element_size() for v in result[0])
                    + 2*result[0][1].numel()*result[0][1].element_size())
            budget = self.cache_mib*1024**2
            if size > budget:
                # Do not retain smaller old frames on top of one oversized
                # mandatory active frame.
                self.frame_cache.clear()
                self.cache_used = 0
            else:
                while self.frame_cache and self.cache_used + size > budget:
                    _, old = self.frame_cache.popitem(last=False)
                    self.cache_used -= old["size"]
                entry = dict(owners=owned, refs=reference, result=result,
                             source=self.audit_source, pair=None, size=size)
                self.frame_cache[f] = entry
                self.cache_used += size
                self.cache_peak = max(self.cache_peak,self.cache_used)
                self.active_entry = entry
        return result

    def _append(self,name,record):
        with (self.run/name).open("a",encoding="utf8") as fh:
            fh.write(json.dumps(record,allow_nan=False)+"\n")

    def regularize(self,model,state,time,neighbor_state,base_regularization):
        # Call the original terms exactly once. Shape, temporal and appearance terms
        # keep their original semantics; hooks are attached after model.at().
        if self.model is not model:
            if self.group=="U":
                raise ValueError("Call attach(model) before evaluating U forward")
            self.attach(model)
        f=self.frame_for_time[time]
        (b,k,g,t),stats=self._frame(model.position,f)
        terms=base_regularization(model,state,time,neighbor_state)
        p=model.position
        # D002 Add control: match the native local lambda, never a fixture default.
        local_weight=p.config.loss_weights["local"]
        terms=local_terms(p.offset,terms,self.group,k,b,g,t,local_weight,local_weight)
        self.step+=1
        if self.step%self.log_every==0 or self.step in (self.index["warm_step"]+1,self.final_step):
            step=self.step
            with torch.no_grad():
                z=p.offset.tanh()
                delta=z/math.sqrt(3)
                kd=torch.einsum("nij,nj->ni",k,delta)
                increment=-kd
                if self.group=="Add":
                    td=torch.einsum("nij,nj->ni",t,delta)
                    remain=td-torch.einsum("nij,nj->ni",b,td)
                    increment=g[:,None]*torch.einsum("nji,nj->ni",t,remain)
                deriv=delta+increment
                # Raw-offset gradient of the reported binding loss(es): native local
                # plus Add for that control; unchanged dimensionless local for U.
                raw_grad=2*local_weight*deriv/len(z)*(1-z*z)/math.sqrt(3)
                if self.audit_pair is None:
                    audit_start = clock.perf_counter()
                    fj,fs,mt,mg=self.audit_source
                    both=[]
                    for arm in ("D","X"):
                        op=k if self.group==arm else torch.as_tensor(
                            build_operators(fj,fs,mt,mg,arm,self.alpha)[1],device=z.device,dtype=z.dtype)
                        both.append(op)
                    self.audit_pair=both
                    if self.active_entry is not None:
                        self.active_entry["pair"] = both
                    self._mark("audit_operator_s", audit_start)
                audit=directional_audit(z,*self.audit_pair,increment,local_weight)
                ratio=(state.xyz-state.baseline_xyz).norm(dim=1)/p.radius[:,0]
                # Compare adjacent-frame residuals at identical z, not consecutive
                # random draws or a physical trajectory ground truth.
                if neighbor_state is not None:
                    flicker=float((state.local_residual-neighbor_state.local_residual).norm(dim=1).mean())
                else:
                    flicker=None
                record=dict(step=step,frame=f,group=self.group,gate=self.gate,**stats,**audit,
                            bound_offset_ratio_mean=float(ratio.mean()),bound_offset_ratio_max=float(ratio.max()),
                            offset_world_mean=float((state.xyz-state.baseline_xyz).norm(dim=1).mean()),
                            saturated_component_fraction=float((z.abs()>=.95).float().mean()),
                            local_loss=float(terms["position/local"].detach()),binding_grad_norm=float(raw_grad.norm()),
                            direction_gradient_kind="analytic_same_state_raw_offset",
                            add_loss=float(terms["position/binding_add"].detach()) if self.group=="Add" else None,
                            binding_local_weight=float(local_weight),
                            zero_local_weight=not bool(p.config.loss_weights["local"]),
                            adjacent_local_residual_change_mean=flicker)
                self._append("binding_steps.jsonl",record)
            if state.xyz.requires_grad:
                # No loss term reads xyz directly; this hook sees render-space dL/dx.
                def position_grad(dx):
                    with torch.no_grad():
                        grad=torch.einsum("nji,nj->ni",t,dx.detach())
                        sat=z.abs()>=.95
                        self._append("binding_rgb_gradients.jsonl",dict(step=step,frame=f,
                             world_rgb_grad_norm=float(dx.norm()),outward_saturated_components=int((sat&(z*grad<0)).sum()),
                             saturated_components=int(sat.sum()),components=int(z.numel())))
                state.xyz.register_hook(position_grad)
            # One backward per forward. Remove any pending hook if the trainer skipped backward.
            old=getattr(self,"_offset_hook",None)
            if old is not None:
                old.remove()
            def total_grad(dz):
                self._append("binding_gradients.jsonl",dict(step=step,frame=f,total_offset_grad_norm=float(dz.detach().norm())))
                self._offset_hook.remove()
                self._offset_hook=None
            self._offset_hook=p.offset.register_hook(total_grad)
        if self.step == self.final_step and (self.cache_mib or self.mapping_frames):
            print("Binding operational cache final: "+json.dumps(self.cache_report()), flush=True)
        return terms

    def post_backward(self,model):
        # Measured in autograd hooks to support the untouched original trainer.
        if model is not self.model:
            raise ValueError("Unexpected post-backward model")

