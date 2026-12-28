"""Opt-in V2 adapter: observe completed frames; write diagnostic-only sidecars.

This changes only the warp read by the following Scene. The original optimizer,
loss, sampled camera sequence, graph and saved PLY are not changed here.
"""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from .field import FieldSpec, field
from .inputs import dump
from .motion import GROUPS, MotionSpec, predict_completed, _stats


def milestones(iteration, total):
    """Map nominal milestones to actual optimizer updates (last step has none)."""
    if not 0 <= iteration <= total or total < 1:
        raise ValueError("Invalid joint iteration")
    labels = []
    if iteration == 0:
        labels.append("initial")
    if total > 1:
        for label, frac in (("10%", .1), ("50%", .5)):
            if iteration == math.ceil(frac*(total-1)):
                labels.append(label)
    if iteration == total:
        labels.append("100%")
    return labels


def _fp(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(memoryview(a).cast("B")).hexdigest() if a.size else hashlib.sha256(b"").hexdigest()


class MotionRuntime:
    """Checkpointable motion probes and completed-frame predictor state."""
    def __init__(self, group, route, run, m, config, *, resume=False):
        from DualRep_Dual.utils.data import StreamingDataset
        if group not in GROUPS:
            raise ValueError("Unknown M2 group")
        self.spec = MotionSpec(filter_name=route.split("+")[0],
                               support_name="q_count" if route == "F_H+q_count" else "q")
        if route not in ("F_M", "F_H", "F_H+q_count"):
            raise ValueError("Unknown M2 recipe")
        self.group = group
        self.data = StreamingDataset(config.data)
        self.names = tuple(m["train_files"])
        if tuple(self.data.train_names) != self.names or self.data.eval_names:
            raise ValueError("M2 requires audited train-only cameras")
        self.frames = tuple(map(int, m["spec"]["frames"]))
        self.ref = tuple(m["spec"]["reference_size"])
        self.bg_value = float(config.data.white_background)
        self.step = int(config.data.frame_step)
        if not self.frames or any(b-a != self.step for a, b in zip(self.frames, self.frames[1:])):
            raise ValueError("M2 requires known fixed sampling interval")
        self.path = Path(run)/"motion"
        self.path.mkdir(exist_ok=resume)
        self.last_iter = -1
        self.wall_marks = set()
        self.completed = 0
        self.prev_xyz = self.prev_ids = self.prev_pred = None
        self.fixed_graph = None
        self.has_kernel_gate = False
        self.run_start = time.perf_counter()
        self.prefix_states = {}
        self.resume_count = 0

    def capture(self):
        """Save explicit mutable state, never a renderer/cache or device identifier."""
        import torch
        now = time.perf_counter()
        arrays = {name: None if getattr(self, name) is None else torch.from_numpy(
            getattr(self, name).copy()) for name in ("prev_xyz", "prev_ids", "prev_pred")}
        return dict(format="motion-resume/1", completed=self.completed, last_iter=self.last_iter,
                    wall_marks=sorted(self.wall_marks), fixed_graph=self.fixed_graph,
                    has_kernel_gate=self.has_kernel_gate, prefix_states=self.prefix_states.copy(),
                    frame_elapsed=now-self.start if self.last_iter>=0 else 0.,
                    run_elapsed=now-self.run_start, resume_count=self.resume_count, **arrays)

    def restore(self, state, payload):
        if state.get("format")!="motion-resume/1":
            raise ValueError("Legacy Motion checkpoint lacks treatment state")
        complete = len(payload["completed"])
        want_iter = payload["iteration"] if payload["phase"]=="in_frame" else -1
        if (state["completed"]!=complete or state["last_iter"]!=want_iter
                or complete>len(self.frames) or not set(state["wall_marks"])<={1,10,60}
                or not all(math.isfinite(state[k]) and state[k]>=0 for k in ("frame_elapsed","run_elapsed"))):
            raise ValueError("Motion recovery state and checkpoint boundary disagree")
        for name in ("prev_xyz","prev_ids","prev_pred"):
            value = state[name]
            setattr(self,name,None if value is None else value.detach().cpu().numpy().copy())
        if complete:
            if (self.prev_xyz is None or self.prev_ids is None or
                    self.prev_xyz.shape!=(len(self.prev_ids),3) or
                    not np.isfinite(self.prev_xyz).all() or
                    not np.array_equal(self.prev_ids,np.arange(len(self.prev_ids))) or
                    (complete<len(self.frames) and (self.prev_pred is None or
                      not np.array_equal(self.prev_pred,payload["warp"]["xyz_velocity"].detach().cpu().numpy())))):
                raise ValueError("Invalid persisted motion history or inherited displacement")
            graph=payload["graph"]
            want=(_fp(graph["indices_"].detach().cpu().numpy()),_fp(graph["dist_"].detach().cpu().numpy()))
            if tuple(state["fixed_graph"])!=want:
                raise ValueError("Committed Motion fixed graph fingerprint differs")
        elif any(getattr(self,n) is not None for n in ("prev_xyz","prev_ids","prev_pred")):
            raise ValueError("Unexpected motion history before first completed frame")
        expected_prefix = {"initial"} | {f"before_{f}" for f in self.frames[:min(2,complete)]}
        if set(state["prefix_states"])!=expected_prefix:
            raise ValueError("Invalid Motion control prefix")
        self.completed=complete
        self.last_iter=want_iter
        self.wall_marks=set(state["wall_marks"])
        self.fixed_graph=state["fixed_graph"]
        self.has_kernel_gate=state["has_kernel_gate"]
        self.prefix_states=state["prefix_states"].copy()
        self.resume_count=int(state["resume_count"])+1
        now=time.perf_counter()
        self.run_start=now-state["run_elapsed"]
        if want_iter>=0:
            self.start=now-state["frame_elapsed"]

    def _cameras(self, scene):
        cams = scene.getTrainCameras()
        by_name = {c.image_name: c for c in cams}
        stems = [Path(name).stem for name in self.names]
        if len(by_name) != len(cams) or set(by_name) != set(stems) or scene.getTestCameras():
            raise ValueError("Scene contains unapproved, duplicate or missing cameras")
        return [by_name[stem] for stem in stems]

    def probe(self, model, scene, iteration, total, frame, *, pipe):
        import torch
        from gaussian_renderer import render
        if self.completed >= len(self.frames) or self.frames[self.completed] != frame:
            raise ValueError("Unexpected M2 probe frame")
        if iteration != self.last_iter+1:
            raise ValueError("Missing/duplicate M2 probe iteration")
        self.last_iter = iteration
        if iteration == 0:
            self.start = time.perf_counter()
            self.wall_marks.clear()
        elapsed = time.perf_counter()-self.start
        labels = milestones(iteration, total)
        # First *completed* update at or after each fixed frame wall budget, with
        # overshoot, never interpolated scores. This includes prior probe overhead.
        for s in (1, 10, 60):
            if elapsed >= s and s not in self.wall_marks:
                labels.append(f"wall_{s}s")
                self.wall_marks.add(s)
        if not labels:
            return
        with torch.no_grad():
            device = model.get_xyz.device
            torch.cuda.synchronize(device)
            wall = time.perf_counter()-self.start
            bg = torch.full((3,), self.bg_value, device=device)
            metrics = []
            for cam in self._cameras(scene):
                im = render(cam, model, pipe, bg)["render"]
                gt = cam.original_image.to(device)
                if im.shape != gt.shape or not torch.isfinite(im).all() or not torch.isfinite(gt).all():
                    raise ValueError("Invalid M2 training-only diagnostic render")
                d = im-gt
                metrics.append(dict(camera=cam.image_name, mae=float(d.abs().mean()), mse=float(d.square().mean())))
            row = dict(schema="dualrep-motion-probe/1", group=self.group, frame=int(frame),
                       iteration=int(iteration), optimizer_updates=min(iteration, total-1),
                       total_iterations=int(total), labels=labels, points=len(model.get_xyz),
                       train_rgb_mae=float(np.mean([x["mae"] for x in metrics])),
                       train_rgb_mse=float(np.mean([x["mse"] for x in metrics])),
                       camera_aggregation="equal training cameras, raw render, full RGB",
                       wall_seconds=wall, run_wall_seconds=time.perf_counter()-self.run_start,
                       probe_seconds=time.perf_counter()-self.start-wall, resume_count=self.resume_count,
                       wall_overshoot={str(s):wall-s for s in (1, 10, 60) if f"wall_{s}s" in labels},
                       cuda_peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
                       cameras=[x["camera"] for x in metrics], per_camera=metrics)
            with (self.path/"curve.jsonl").open("a", encoding="utf8") as f:
                f.write(json.dumps(row, allow_nan=False)+"\n")

    def _observations(self, model, scene, pipe, frame, xyz, ids):
        import torch
        from gaussian_renderer import render
        from .observe import kernel_check, local_errors
        if not self.has_kernel_gate:
            dump(self.path/"kernel_gate.json", kernel_check())
            self.has_kernel_gate = True
        device = model.get_xyz.device
        bg = torch.full((3,), self.bg_value, device=device)
        C, E, valid, centers, area = [], [], [], [], []
        for name, cam in zip(self.names, self._cameras(scene)):
            target = cam.original_image.to(device)
            h, w = target.shape[1:]
            if h < 2:
                raise ValueError("Contribution kernel needs multiple pixel weights")
            out = render(cam, model, pipe, bg, pixel_weights=torch.ones((h, w), device=device))
            c = out["accum_blend"].reshape(-1).detach().cpu().numpy()
            e, good, _, z, _, _, _ = local_errors(out["render"], target, xyz, cam,
                                                    self.data.by_name[name], w, h, self.ref)
            if c.shape != (len(ids),) or np.any((z <= 0) & (c > 0)):
                raise ValueError("Invalid contributor identity/depth")
            C.append(c); E.append(e); valid.append(good)
            centers.append(cam.camera_center.detach().cpu().numpy())
            area.append(w*h/(self.ref[0]*self.ref[1]))
        values = field(xyz, centers, C, E, valid, self.names, area_ratio=area)
        return dict(frame_id=frame, ids=ids, **values)

    def complete(self, model, scene, graph, warp, frame, *, pipe):
        import torch
        if self.completed >= len(self.frames) or self.frames[self.completed] != frame:
            raise ValueError("M2 duplicate/out-of-order completed frame")
        start = time.perf_counter()
        with torch.no_grad():
            if self.completed < 2:
                from .motion_controls import prefix_state
                self.prefix_states[f"before_{frame}"] = prefix_state(model,graph,warp,scene,pipe)
            xyz = model.get_xyz.detach().cpu().numpy().copy()
            if not np.isfinite(xyz).all():
                raise ValueError("Nonfinite completed Joints position")
            ids = np.arange(len(xyz), dtype=np.int64)
            measured = warp.xyz_velocity.detach().cpu().numpy().copy()
            if (not np.array_equal(measured, np.zeros_like(xyz)) if self.prev_xyz is None else
                    (self.prev_xyz.shape != xyz.shape or not np.array_equal(measured, xyz-self.prev_xyz))):
                raise ValueError("Warp does not contain motion between the two completed snapshots")
            nb = graph.indices_.detach().cpu().numpy()
            dist = graph.dist_.detach().cpu().numpy()
            immutable = (_fp(nb), _fp(dist))
            if self.fixed_graph is not None and immutable != self.fixed_graph:
                raise ValueError("Fixed first-frame topology or graph distance changed")
            self.fixed_graph = immutable
            terminal = self.completed+1 == len(self.frames)
            if terminal:
                rec = dict(source="terminal_no_prediction", group=self.group, frame=int(frame))
                delta = None
            else:
                obs = None
                if self.group not in ("A-safe", "Robust") and self.prev_ids is not None:
                    obs = self._observations(model, scene, pipe, frame, xyz, ids)
                delta, rec = predict_completed(frame=frame, next_frame=self.frames[self.completed+1],
                        frame_step=self.step, ids=ids, previous_ids=self.prev_ids, xyz=xyz, velocity=measured,
                        neighbors=nb, distances=dist, observation=obs, group=self.group, spec=self.spec)
                if delta is not None:
                    warp.xyz_velocity = torch.as_tensor(delta, device=warp.xyz_velocity.device,
                                                       dtype=warp.xyz_velocity.dtype)
                rec["field_sampled"] = obs is not None
                if obs is not None:
                    rec["field_config"] = asdict(FieldSpec())
                    rec["field_hash"] = {k:_fp(obs[k]) for k in (self.spec.filter_name, self.spec.support_name, "r", "ids")}
            if self.prev_pred is not None:
                # Fitted reference, NOT true motion. Signed residual magnitude and
                # angle proxy are retained separately; zero directions undefined.
                applied = self.prev_pred
                speed = np.linalg.norm(measured, axis=1)
                pred_norm = np.linalg.norm(applied, axis=1)
                valid = (speed > 0) & (pred_norm > 0)
                rec.update(fitted_update_norm=_stats(speed),
                           fitted_minus_initial_norm=_stats(np.linalg.norm(measured-applied, axis=1)),
                           predicted_minus_fitted_speed=_stats(pred_norm-speed),
                           motion_cos_valid=int(valid.sum()),
                           motion_cos=_stats(np.clip(np.einsum("ij,ij->i", applied[valid], measured[valid])
                                                  /(speed[valid]*pred_norm[valid]), -1, 1)) if valid.any() else None)
            self.prev_pred = None if terminal else warp.xyz_velocity.detach().cpu().numpy().copy()
            self.prev_xyz, self.prev_ids = xyz, ids
            self.completed += 1
            self.last_iter = -1
            rec.update(points=len(ids), frame=int(frame), fixed_indices_sha256=immutable[0],
                       fixed_distances_sha256=immutable[1], measured_sha256=_fp(measured),
                       applied_sha256=None if terminal else _fp(self.prev_pred),
                       cameras=list(self.names), complete_seconds=time.perf_counter()-start,
                       run_wall_seconds=time.perf_counter()-self.run_start, resume_count=self.resume_count)
            dump(self.path/f"frame_{frame}.json", rec)

