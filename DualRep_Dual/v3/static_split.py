"""Split sealed training views and RoMa seeds before any joint optimization."""
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from DualRep_Dual.utils.io import atomic_json, file_hash, write_point_ply


def motion_mask(rgb, background):
    import cv2
    delta = np.abs(rgb.astype(np.int16) - background).max(axis=2)
    mask = (delta > 20).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask.fill(0)
    for contour in contours:
        if cv2.contourArea(contour) >= 64:
            cv2.drawContours(mask, [contour], -1, 1, -1)
    return mask.astype(bool)


def partition(points, projections, masks):
    from DualRep_Dual.v3.roma import project
    hits = np.zeros(len(points), dtype=int)
    seen = np.zeros_like(hits)
    for P, mask in zip(projections, masks, strict=True):
        uv, z = project(P, points)
        h, w = mask.shape
        ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        x, y = uv[ok].astype(int).T
        hits[ok] += mask[y, x]
        seen += ok
    # Discard ambiguous points instead of filling the foreground with background.
    return hits >= 3, (seen >= 3) & (hits == 0)


def prepare_split(cfg, run, seal):
    from plyfile import PlyData
    from DualRep_Dual.utils.data import StreamingDataset
    from DualRep_Dual.v3.roma import projs

    src = Path(cfg.data.source_path)
    dest = run / "split"
    if dest.exists():
        report = json.loads((dest / "split.json").read_text())
        if report["seal"] != seal["sha256"] or report["files"] != inventory(dest):
            raise ValueError("Changed C foreground inputs")
        return dest, report

    import tempfile
    run.mkdir(parents=True, exist_ok=True)
    ds = StreamingDataset(cfg.data)
    projections, _ = projs(ds)
    masks, counts = [], {}
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        root = Path(tmp) / "split"
        root.mkdir()
        shutil.copyfile(src / "transforms.json", root / "transforms.json")
        for name in ds.train_names:
            stack = np.stack([np.asarray(Image.open(src / str(f) / name).convert("RGB")) for f in cfg.data.frames])
            background = np.median(stack, axis=0).astype(np.int16)
            counts[name] = []
            for f, rgb in zip(cfg.data.frames, stack, strict=True):
                mask = motion_mask(rgb, background)
                if not mask.any() or mask.all():
                    raise ValueError(f"Degenerate C mask {name} frame {f}")
                counts[name].append(int(mask.sum()))
                if f == 0:
                    masks.append(mask)
                (root / str(f)).mkdir(exist_ok=True)
                Image.fromarray(np.where(mask[..., None], rgb, 0)).save(root / str(f) / name)
        v = PlyData.read(str(src / "points3d.ply"))["vertex"]
        xyz = np.stack([v[k] for k in ("x", "y", "z")], axis=1)
        rgb = np.stack([v[k] for k in ("red", "green", "blue")], axis=1)
        fg, bg = partition(xyz, projections, masks)
        if fg.sum() <= cfg.joints.graph_k or bg.sum() < 2:
            raise ValueError(f"Insufficient C seeds: foreground={fg.sum()}, background={bg.sum()}")
        write_point_ply(root / "points3d.ply", xyz[fg], rgb[fg])
        np.savez(root / "background.npz", xyz=xyz[bg], rgb=rgb[bg])
        report = dict(seal=seal["sha256"], pixels=counts, foreground=int(fg.sum()),
                      background=int(bg.sum()), files=inventory(root))
        atomic_json(root / "split.json", report)
        root.rename(dest)
    return dest, report


def inventory(root):
    return {p.relative_to(root).as_posix(): file_hash(p) for p in root.rglob("*")
            if p.is_file() and p != root / "split.json"}


def background_file(sequence):
    report = sequence.index["metadata"]["joint_training"]["split"]
    path = sequence.directory.parent.parent / "split/background.npz"
    if file_hash(path) != report["files"]["background.npz"]:
        raise ValueError("Wrong C background for joint archive")
    return path


def append_background(seeds, sequence, count, seed):
    from scipy.spatial import cKDTree
    from DualRep_Dual.core.types import SkinSeeds

    with np.load(background_file(sequence), allow_pickle=False) as data:
        xyz, rgb = data["xyz"], data["rgb"]
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(xyz), count, replace=count > len(xyz))
    # Use distinct samples for spacing even when the slot budget exceeds support.
    spacing = cKDTree(xyz).query(xyz[ids], k=2)[0][:, 1:]
    if not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("Invalid static seed spacing")
    scale = torch.tensor(spacing, dtype=torch.float32)
    centers = torch.tensor(xyz[ids], dtype=torch.float32)
    if count > len(xyz):
        centers += torch.tensor(rng.normal(size=centers.shape), dtype=torch.float32) * scale * .15
    features = torch.zeros(count, *seeds.features.shape[1:])
    features[:, 0] = (torch.tensor(rgb[ids]).float() / 255 - .5) / .28209479177387814
    extra = dict(xyz=centers, rotations=torch.tensor([[1., 0., 0., 0.]]).repeat(count, 1),
                 log_scales=scale.log().expand(-1, 3), opacity_logits=torch.full((count, 1), -2.1972246),
                 features=features, times=torch.linspace(0., sequence.max_time, count)[:, None], spacing=scale)
    context = {k: torch.cat([v, torch.full((count,), -1, dtype=torch.long)]) for k, v in seeds.context.items()}
    return SkinSeeds(context=context, **{k: torch.cat([getattr(seeds, k), v]) for k, v in extra.items()})
