"""Byte fingerprints of the actual causal prefix, never a model restore path."""
import hashlib
from pathlib import Path

import numpy as np

from .inputs import digest, sha

KEYS = ("xyz", "gaussian", "optimizer", "graph_arap", "warp", "rng", "camera_order", "pipeline")


def value_hash(value):
    """Canonical typed leaves; optimizer integer parameter IDs aren't object addresses."""
    import torch

    def encode(x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().contiguous().numpy()
        if isinstance(x, np.ndarray):
            a = np.ascontiguousarray(x)
            return ["array", a.dtype.str, list(a.shape), hashlib.sha256(a.tobytes()).hexdigest()]
        if isinstance(x, np.generic):
            return encode(x.item())
        if isinstance(x, dict):
            return ["mapping", [[encode(k), encode(v)] for k,v in sorted(x.items(), key=lambda kv:(type(kv[0]).__name__,str(kv[0])))]]
        if isinstance(x, (list, tuple)):
            return [type(x).__name__, [encode(v) for v in x]]
        if x is None or isinstance(x,(str,int,float,bool)):
            return [type(x).__name__, x]
        raise TypeError(f"Unsupported Joints state leaf: {type(x).__name__}")
    return digest(encode(value))


def prefix_state(model, graph, warp, scene, pipe):
    from DualRep_Dual.training_resume.state_utils import capture_rng
    c = model.capture()
    # capture() contains Adam state at index 10. The final stack is dead across
    # frames; next frame uses a new stack. Capture RNG before any optional prediction.
    return {k:value_hash(v) for k,v in dict(
        xyz=model.get_xyz, gaussian=(c[:10], c[11:], {k:getattr(model,k) for k in ("kernel_sum","last_frame_points") if hasattr(model,k)}),
        optimizer=c[10],graph_arap=vars(graph),warp=vars(warp),rng=capture_rng(),
        camera_order=[cam.image_name for cam in scene.getTrainCameras()],pipeline=vars(pipe)).items()}


def valid_hash(v):
    return isinstance(v,str) and len(v)==64 and all(c in '0123456789abcdef' for c in v)


def comparable_prefix(evidence, entries):
    """Recheck sidecars against the index-bound manifest; missing historical data is unknown."""
    if not isinstance(evidence,dict) or evidence.get("format") != "motion-control-prefix/1":
        return None
    frames=evidence.get("frames")
    if not isinstance(frames,list) or len(frames)<3 or frames!=list(range(74,74+len(frames))):
        return None
    rows={e["data"].get("frame"):e for e in entries or []}
    if len(entries or [])!=len(frames) or set(rows)!=set(frames):
        return None
    states=evidence.get("states",{})
    if set(states)!={"initial","before_74","before_75"} or any(
            set(v)!=set(KEYS) or not all(valid_hash(h) for h in v.values()) for v in states.values()):
        return None
    graph=None
    for f in frames:
        e=rows[f]; r=e["data"]
        if (e.get("path")!=f"motion/frame_{f}.json" or not valid_hash(e.get("sha256"))
                or evidence.get("frame_files",{}).get(str(f))!=e["sha256"]):
            return None
        pair=(r.get("fixed_indices_sha256"),r.get("fixed_distances_sha256"))
        if not all(valid_hash(h) for h in pair) or (graph is not None and pair!=graph):
            return None
        graph=pair
    first=rows[75]["data"]
    hashes=first.get("field_hash")
    config=first.get("field_config")
    field=(dict(hashes=hashes,config=config) if first.get("field_sampled") is True and
           isinstance(hashes,dict) and len(hashes)==4 and {"ids","r"}<=hashes.keys()
           and all(valid_hash(h) for h in hashes.values()) and isinstance(config,dict) and config else None)
    return dict(states=states,graph=list(graph),frames=frames,first_treatment_field=field)


def control_manifest(path,frames,states):
    return dict(format="motion-control-prefix/1",frames=list(frames),states=states,
                frame_files={str(f):sha(Path(path)/f"frame_{f}.json") for f in frames})
