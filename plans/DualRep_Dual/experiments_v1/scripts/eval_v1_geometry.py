"""Evaluate Actor4 Bass V1 expected-depth geometry on the fixed held-out views."""

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from actor4_bass_v1 import (
    END, HELD_OUT, REPO, START, complete_frame_plys, markdown_table,
    read_run_manifest, torch_checkpoint_written, write_json,
)

Z_MAX = 20.0
EXPERIMENT = "actor4_bass_v1_074_115"
RUN_ROOT = REPO / "output/DualRep_Dual" / EXPERIMENT
DUOGS_ROOT = REPO / "output/DualGS" / EXPERIMENT
FTGSPP_ROOT = REPO.parent / "FreeTimeGSPlusPlus/output" / EXPERIMENT
SOURCE = REPO / "data/DualGS_Dataset/4K_Actor4_Bass" / EXPERIMENT / "heldout"
VIEW_NAMES = tuple(f"{view}.png" for view in HELD_OUT)
LAYOUTS = {
    "dense": ("duogs", "A", "A0", "ftgspp_dense", "joints_dense"),
    "ring8": ("duogs_ring8", "A_ring8", "ftgspp_ring8", "joints_ring8"),
    "ring4": ("duogs_ring4", "A_ring4", "ftgspp_ring4", "joints_ring4"),
}
SELF_METRICS = (
    "reproj_med_cm", "reproj_p90_cm", "reproj_inlier_1cm", "reproj_inlier_2cm",
    "best2_med_cm", "best2_inlier_1cm", "best2_inlier_2cm",
    "front_viol_2cm_pct", "bg_ghost_pct",
)
REFERENCE_METRICS = (
    "vs_duogs_med_cm", "vs_duogs_inlier_1cm", "vs_duogs_inlier_2cm",
    "vs_ftgspp_med_cm", "vs_ftgspp_inlier_1cm", "vs_ftgspp_inlier_2cm",
    "vs_cons_med_cm", "vs_cons_p90_cm", "vs_cons_inlier_1cm", "vs_cons_inlier_2cm",
    "cons_cov_pct",
)
AGREEMENT_METRICS = ("med_cm", "p90_cm", "inlier_1cm", "inlier_2cm", "cons_ratio")
MARKER_START = b"<!-- GAP1_GEOMETRY_START -->"
MARKER_END = b"<!-- GAP1_GEOMETRY_END -->"


@dataclass(frozen=True)
class DepthView:
    depth: torch.Tensor
    alpha: torch.Tensor

    @property
    def foreground(self):
        return self.alpha >= 0.5


def unproject_pixels(uv, depth, camera):
    """Unproject pixel-center indices and camera z to homogeneous row vectors."""
    size = depth.new_tensor((camera.image_width, camera.image_height))
    tan_fov = depth.new_tensor((math.tan(camera.FoVx / 2), math.tan(camera.FoVy / 2)))
    ndc = 2.0 * (uv + 0.5) / size - 1.0
    z = depth[:, None]
    points = torch.cat((ndc * tan_fov * z, z, torch.ones_like(z)), dim=1)
    return points @ torch.linalg.inv(camera.world_view_transform)


def reproject_points(world, camera):
    """Return rasterizer NDC coordinates and camera-space z."""
    camera_points = world @ camera.world_view_transform
    clip = world @ camera.full_proj_transform
    return clip[:, :2] / clip[:, 3:4], camera_points[:, 2]


def sample_view(view, ndc):
    if not ndc.numel():
        return view.depth.new_empty((0,)), view.alpha.new_empty((0,))

    # Interpolate accumulated depth so empty pixels do not pull the surface toward zero.
    pixels = torch.stack((view.depth * view.alpha, view.alpha))[None]
    sampled_premul, sampled_alpha = F.grid_sample(
        pixels, ndc.reshape(1, 1, -1, 2), mode="bilinear",
        padding_mode="zeros", align_corners=False,
    )[0, :, 0]
    return sampled_premul / sampled_alpha.clamp(min=1e-6), sampled_alpha


def angular_neighbors(cameras, origin=None):
    """Fit the scene center from camera look axes, then rank angular distances."""
    names = sorted(cameras)
    poses = np.stack([
        torch.linalg.inv(cameras[name].world_view_transform).detach().cpu().double().numpy()
        for name in names
    ])
    centers = poses[:, 3, :3]
    axes = poses[:, 2, :3].copy()
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    if origin is None:
        # Fit the intersection of the look axes by minimizing squared perpendicular distances.
        offset = centers.mean(axis=0)
        perpendicular = np.eye(3) - axes[:, :, None] * axes[:, None, :]
        rhs = (perpendicular @ (centers - offset)[:, :, None]).sum(axis=0)[:, 0]
        origin = offset + np.linalg.lstsq(perpendicular.sum(axis=0), rhs, rcond=1e-6)[0]
    origin = np.asarray(origin)
    directions = centers - origin
    lengths = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = np.where(lengths > 1e-8, directions / np.maximum(lengths, 1e-8), -axes)
    cosine = directions @ directions.T
    neighbors = {
        name: [names[j] for j in sorted(
            (j for j in range(len(names)) if j != i), key=lambda j: (-cosine[i, j], names[j]),
        )[:2]]
        for i, name in enumerate(names)
    }
    return neighbors, origin.tolist()


def error_metrics(errors, prefix="", p90=True):
    fields = ("med_cm", "p90_cm", "inlier_1cm", "inlier_2cm") if p90 else (
        "med_cm", "inlier_1cm", "inlier_2cm",
    )
    if not errors.numel():
        return {prefix + field: None for field in fields}

    quantiles = torch.quantile(errors, errors.new_tensor([0.5, 0.9] if p90 else [0.5]))
    inliers = torch.stack(((errors < 0.01).float().mean(), (errors < 0.02).float().mean()))
    values = torch.cat((quantiles * 100, inliers)).tolist()
    return dict(zip((prefix + field for field in fields), values))


def reprojection_metrics(view, camera, neighbors, *, error_map=False):
    """Score both directed neighbors, and keep one best valid error per source pixel."""
    y, x = view.foreground.nonzero(as_tuple=True)
    best_map = torch.full_like(view.depth, torch.nan) if error_map else None
    if not x.numel():
        return dict.fromkeys(SELF_METRICS), best_map

    world = unproject_pixels(torch.stack((x, y), dim=1), view.depth[y, x], camera)
    best = torch.full_like(view.depth[y, x], torch.inf)
    errors = []
    counts = torch.zeros(3, dtype=torch.int64, device=view.depth.device)
    for neighbor_camera, neighbor_view in neighbors:
        ndc, z = reproject_points(world, neighbor_camera)
        # The image extends half a pixel beyond its outermost centers.
        in_bounds = (ndc.abs() <= 1).all(dim=1) & (z > 0)
        sample_depth, sample_alpha = sample_view(neighbor_view, ndc[in_bounds])
        delta = z[in_bounds] - sample_depth
        covered = sample_alpha >= 0.5
        valid = covered & delta.isfinite()
        errors.append(delta[valid].abs())
        in_bounds_indices = in_bounds.nonzero(as_tuple=True)[0]
        indices = in_bounds_indices[valid]
        best[indices] = torch.minimum(best[indices], errors[-1])
        counts += torch.stack((in_bounds.sum(), (covered & (delta < -0.02)).sum(), (~covered).sum()))

    valid_best = best.isfinite()
    if best_map is not None:
        best_map[y[valid_best], x[valid_best]] = best[valid_best]
    total, front, ghost = counts.tolist()
    scores = error_metrics(torch.cat(errors), "reproj_")
    scores.update(error_metrics(best[valid_best], "best2_", p90=False))
    scores.update(front_viol_2cm_pct=100 * front / total if total else None,
                  bg_ghost_pct=100 * ghost / total if total else None)
    return scores, best_map


def consensus_reference(duogs, ftgspp):
    overlap = duogs.foreground & ftgspp.foreground
    errors = (duogs.depth - ftgspp.depth).abs()
    mask = overlap & (errors < 0.01)
    depth = (duogs.depth + ftgspp.depth) * 0.5
    agreement = error_metrics(errors[overlap])
    count, union = torch.stack((mask.sum(), (duogs.foreground | ftgspp.foreground).sum())).tolist()
    agreement["cons_ratio"] = count / union if union else None
    return depth, mask, agreement


def reference_metrics(view, duogs, ftgspp, consensus):
    depth, mask = consensus
    foreground = view.foreground
    scores = {}
    for name, ref in (("duogs", duogs), ("ftgspp", ftgspp)):
        overlap = foreground & ref.foreground
        scores.update(error_metrics((view.depth[overlap] - ref.depth[overlap]).abs(),
                                    f"vs_{name}_", p90=False))

    overlap = foreground & mask
    scores.update(error_metrics((view.depth[overlap] - depth[overlap]).abs(), "vs_cons_"))
    count, total = torch.stack((overlap.sum(), mask.sum())).tolist()
    scores["cons_cov_pct"] = 100 * count / total if total else None
    return scores


@dataclass(frozen=True)
class ModelSpec:
    name: str
    path: Path
    joints: Path | None = None

    @property
    def split(self):
        return next((split for split in ("ring8", "ring4") if self.name.endswith(f"_{split}")), "dense")


def discover_models(run_root, duogs_root, ftgspp_root, names):
    """Check published V1 artifacts using the same completeness rules as the launcher."""
    result = {}
    full_frames = tuple(range(START, END))
    frame_keys = {str(frame) for frame in full_frames}
    for split, known_names in LAYOUTS.items():
        requested = [name for name in known_names if name in names]
        if not requested:
            continue
        stem = "" if split == "dense" else f"_{split}"
        layout = run_root / split
        if not layout.exists():
            layout = run_root / "DualRep_Dual" / split
        joint_run = layout / "Joints"
        if not joint_run.exists():
            joint_run = run_root / f"joints_{split}"
        archive = joint_run / "stage1/joints"
        archive_ready = False
        if any(name.startswith(("A", "joints")) for name in requested):
            index = read_run_manifest(archive / "index.json")
            expected = [(frame, f"frames/frame_{frame}.pt") for frame in full_frames]
            records = index.get("frames")
            archive_ready = (
                index.get("format") == "DualRep_Dual-joints" and index.get("version") == 1
                and isinstance(records, list) and all(isinstance(record, dict) for record in records)
                and [(record.get("frame"), record.get("file")) for record in records] == expected
                and all(torch_checkpoint_written(archive / file) for _, file in expected)
            )

        for name in requested:
            if name.startswith("A"):
                run = layout / name.removesuffix(stem)
                if not run.exists():
                    run = run_root / name
                checkpoint = run / "stage2/checkpoints/step_030000.pt"
                if archive_ready and torch_checkpoint_written(checkpoint):
                    result[name] = ModelSpec(name, checkpoint, archive)
                continue

            if name.startswith("joints"):
                path = joint_run / "stage1/track/ckt"
                if not archive_ready:
                    continue
            elif name.startswith("duogs"):
                run = duogs_root / split
                if not run.exists():
                    run = run_root / "DualGS" / split
                if not run.exists():
                    run = run_root / ("DuoGS_shared" if split == "dense" else f"DuoGS_{split}")
                path = run / "ckt"
            else:
                path = ftgspp_root / split / "ply"
                if not path.exists():
                    path = run_root / "FreeTimeGSPlusPlus" / split / "ply"
                if not path.exists():
                    path = run_root / f"ftgspp_{split}_ply"
                exported = read_run_manifest(path / "export.json").get("frame_times_seconds")
                if not isinstance(exported, dict) or set(exported) != frame_keys:
                    continue
            if complete_frame_plys(path):
                result[name] = ModelSpec(name, path)
    return result


def render_depth(camera, gaussians, render, pipe_depth, bg):
    xyz = gaussians.get_xyz
    p_cam = torch.cat((xyz, torch.ones_like(xyz[:, :1])), dim=1) @ camera.world_view_transform
    z_norm = p_cam[:, 2].clamp(0.0, Z_MAX) / Z_MAX
    override_color = torch.stack((z_norm, torch.ones_like(z_norm), torch.zeros_like(z_norm)), dim=-1)
    out = render(camera, gaussians, pipe_depth, bg, override_color=override_color)["render"]
    alpha = out[1].clamp(0.0, 1.0)
    return DepthView((out[0] / alpha.clamp(min=1e-6)) * Z_MAX, alpha)


def run_evaluation(args, models, reference_specs, frames):
    from DualRep_Dual.joints.joint_trajectory import load_joint_trajectory
    from DualRep_Dual.training_resume.skin_resume import SkinTrainingResume
    from DualRep_Dual.utils.config import load_config
    from DualRep_Dual.utils.data import StreamingDataset
    from gaussian_renderer import render
    from scene.gaussian_model import GaussianModel

    if not torch.cuda.is_available():
        raise RuntimeError("This evaluator requires the repository CUDA environment")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    dataset = StreamingDataset(load_config(overrides={"data": {
        "source_path": str(args.source.resolve()), "format": "colmap",
        "frame_st": args.start, "frame_ed": args.end, "frame_step": args.frame_step,
        "resolution": 2, "eval": False,
    }}).data)
    if set(dataset.train_names) != set(VIEW_NAMES):
        raise ValueError("Use the V1 heldout dataset as the evaluation source")

    # Keep only the renderer's camera fields. RGB targets are streamed separately.
    cameras = {}
    camera_fields = ("world_view_transform", "full_proj_transform", "camera_center",
                     "FoVx", "FoVy", "image_width", "image_height")
    for name in VIEW_NAMES:
        camera, _ = dataset.camera(frames[0], name, device)
        cameras[name] = SimpleNamespace(**{key: getattr(camera, key) for key in camera_fields})
    del camera, _
    neighbors, origin = angular_neighbors(cameras, args.scene_origin)
    pipe_depth = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False,
                                 separate_sh=False, debug=False)
    bg = torch.zeros(3, device=device)

    skins, trajectories = {}, {}
    for spec in models:
        if spec.joints is None:
            continue
        archive = spec.joints.resolve()
        if archive not in trajectories:
            trajectory = load_joint_trajectory(archive)
            trajectory.verify_integrity()
            if not set(frames).issubset(trajectory.frames):
                raise ValueError(f"Evaluation frames are absent from {archive}")
            trajectories[archive] = trajectory
        model, _, payload = SkinTrainingResume().load_model(spec.path, trajectories[archive], device)
        skins[spec] = (model.eval(), trajectories[archive])
        del payload

    def render_frame(spec, frame):
        if spec.joints is None:
            gaussians = GaussianModel(3)
            gaussians.load_ply(str(spec.path / f"point_cloud_{frame}.ply"), 1.0)
        else:
            model, trajectory = skins[spec]
            gaussians, _ = model.at(frame, trajectory)
        return {name: render_depth(camera, gaussians, render, pipe_depth, bg)
                for name, camera in cameras.items()}

    rows = {spec.name: [] for spec in models}
    agreement_rows = []
    args.output.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for frame in frames:
            gt_foreground = {name: dataset.image(frame, name).amin(0).to(device) < 245 / 255
                             for name in VIEW_NAMES}
            references = {spec.path.resolve(): render_frame(spec, frame) for spec in reference_specs}
            reference_pair = [references[spec.path.resolve()] for spec in reference_specs]
            consensus = {}
            if reference_pair:
                for name in VIEW_NAMES:
                    depth, mask, agreement = consensus_reference(*(views[name] for views in reference_pair))
                    consensus[name] = (depth, mask)
                    agreement_rows.append({"frame": frame, "camera": name, **agreement})

            panels = {}
            for spec in models:
                views = references.get(spec.path.resolve()) if spec.joints is None else None
                if views is None:
                    views = render_frame(spec, frame)
                for name, view in views.items():
                    visualize = frame in args.vis_frames and name in args.vis_views
                    nearby = [(cameras[n], views[n]) for n in neighbors[name]]
                    scores, error = reprojection_metrics(
                        view, cameras[name], nearby, error_map=visualize and not consensus,
                    )
                    if consensus:
                        duogs, ftgspp = (ref[name] for ref in reference_pair)
                        scores.update(reference_metrics(view, duogs, ftgspp, consensus[name]))
                        if visualize:
                            depth, mask = consensus[name]
                            error = (view.depth - depth).abs().masked_fill(~(view.foreground & mask), torch.nan)
                    foreground = view.foreground
                    predicted, target = torch.stack((foreground.sum(), gt_foreground[name].sum())).tolist()
                    rows[spec.name].append({"frame": frame, "camera": name, **scores,
                                            "pred_fg_pixels": predicted, "gt_fg_pixels": target})
                    if visualize:
                        panels.setdefault(name, {})[spec.name] = thumbnail(view, error)
                # References and the current model are the only frame-sized depth sets retained.
                del views, view, nearby, error, foreground

            for name, by_model in panels.items():
                for layout in dict.fromkeys(spec.split for spec in models):
                    members = [spec.name for spec in models if spec.split == layout]
                    write_grid(args.output / "visuals" / f"{frame}_{Path(name).stem}_{layout}.png",
                               frame, name, layout, {key: by_model[key] for key in members}, bool(consensus))
            print(f"Scored depth geometry for frame {frame}", flush=True)
            del references, reference_pair, consensus, gt_foreground

    return rows, agreement_rows, neighbors, origin


def thumbnail(view, error):
    height, width = view.depth.shape
    scale = min(1.0, 400 / width, 300 / height)
    size = (max(1, round(height * scale)), max(1, round(width * scale)))
    values = torch.stack((view.depth.masked_fill(~view.foreground, torch.nan), error))
    return F.interpolate(values[None], size=size, mode="nearest-exact")[0].cpu().numpy()


def colorize(values, low, high, palette):
    valid = np.isfinite(values)
    normalized = np.zeros_like(values)
    normalized[valid] = np.clip((values[valid] - low) / (high - low), 0, 1)
    ramps = np.asarray(palette)
    rgb = np.stack([np.interp(normalized, [0, 0.5, 1], channel) for channel in ramps.T], axis=-1)
    rgb[~valid] = (24, 28, 36)
    return Image.fromarray(rgb.astype(np.uint8))


def write_grid(path, frame, view, split, panels, has_consensus):
    """Use one depth scale across rows and a fixed centimeter scale for errors."""
    finite_depths = [depth[np.isfinite(depth)] for depth, _ in panels.values()]
    samples = np.concatenate(finite_depths)
    low, high = np.quantile(samples, (0.02, 0.98)) if samples.size else (0.0, Z_MAX)
    high = max(high, low + 0.01)
    order = sorted(panels, key=lambda name: (not name.startswith("joints"),
                                            not name.startswith("duogs"),
                                            not name.startswith("A"), name))
    _, height, width = panels[order[0]].shape
    margin, label, header, gap = 12, 118, 68, 8
    image = Image.new("RGB", (2 * margin + label + 2 * width + gap,
                              header + len(order) * (height + gap) + margin), (15, 18, 24))
    draw = ImageDraw.Draw(image)
    draw.text((margin, 10), f"{split.upper()}   Frame {frame}   Camera {view}", fill="white")
    left = margin + label
    right = left + width + gap
    depth_palette = ((56, 32, 111), (35, 161, 174), (248, 229, 83))
    error_palette = ((36, 111, 154), (249, 215, 91), (209, 46, 67))
    draw.text((left, 33), f"Expected depth ({low:.2f}-{high:.2f} m)", fill="white")
    error_label = "Consensus abs. error" if has_consensus else "Best-neighbor abs. error"
    draw.text((right, 33), f"{error_label} (0-5+ cm)", fill="white")
    ramp = np.tile(np.linspace(0, 1, width), (6, 1))
    image.paste(colorize(ramp, 0, 1, depth_palette), (left, 50))
    image.paste(colorize(ramp, 0, 1, error_palette), (right, 50))
    for row, name in enumerate(order):
        depth, error = panels[name]
        y = header + row * (height + gap)
        draw.text((margin, y + height // 2 - 6), name, fill="white")
        image.paste(colorize(depth, low, high, depth_palette), (left, y))
        image.paste(colorize(error, 0, 0.05, error_palette), (right, y))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, metrics):
    result = {}
    valid_rows = {}
    for key in metrics:
        values = [row[key] for row in rows if row.get(key) is not None]
        result[key] = mean(values) if values else None
        valid_rows[key] = len(values)
    return {**result, "valid_rows": valid_rows}


def summary_markdown(model_scores, agreement, reference_models=()):
    def fmt(value, scale=1):
        return "—" if value is None else f"{value * scale:.2f}"

    sections = [
        "## Gap 1 · Held-out depth geometry",
        "Each score averages the defined frame-camera values. Reprojection pools covisible pixels "
        "over two neighbors per camera. Best-2 uses each pixel's minimum valid error. "
        "Front and ghost rates use all in-image projections in front of the neighbor camera. "
        "Consensus coverage uses the cross-architecture consensus mask.",
    ]
    columns = ("Model", "Reproj med / P90 (cm)", "Reproj <1 / <2 cm (%)", "Best-2 med (cm)",
               "Front >2 cm (%)", "Ghost (%)", "vs DuoGS / FTGS++ med (cm)",
               "vs consensus med / P90 (cm)", "Consensus cov. (%)")
    for layout, title in (("dense", "Dense"), ("ring8", "Ring8"), ("ring4", "Ring4")):
        table = []
        for name, scores in model_scores.items():
            if scores["split"] != layout:
                continue
            label = f"{name} (ref)" if name in reference_models else name
            table.append((label, f"{fmt(scores['reproj_med_cm'])} / {fmt(scores['reproj_p90_cm'])}",
                          f"{fmt(scores['reproj_inlier_1cm'], 100)} / {fmt(scores['reproj_inlier_2cm'], 100)}",
                          fmt(scores["best2_med_cm"]), fmt(scores["front_viol_2cm_pct"]), fmt(scores["bg_ghost_pct"]),
                          f"{fmt(scores['vs_duogs_med_cm'])} / {fmt(scores['vs_ftgspp_med_cm'])}",
                          f"{fmt(scores['vs_cons_med_cm'])} / {fmt(scores['vs_cons_p90_cm'])}",
                          fmt(scores["cons_cov_pct"])))
        sections.extend((f"### {title}", markdown_table(columns, table) if table else "No model scores available."))

    partial = []
    for name, scores in model_scores.items():
        total = scores["rows"]
        minimum = min(scores["valid_rows"].values())
        if minimum < total:
            partial.append(f"{name} ({minimum}/{total} minimum)")
    if partial:
        sections.append("Some metrics use fewer valid rows than the total for " + ", ".join(partial)
                        + ". See `valid_rows` in the JSON summary for per-metric counts.")

    sections.append("### Inter-reference agreement")
    if agreement:
        sections.append(markdown_table(
            ("Pair", "Median (cm)", "P90 (cm)", "<1 cm (%)", "<2 cm (%)", "Consensus / foreground union (%)"),
            [("DuoGS / FTGS++", fmt(agreement["med_cm"]), fmt(agreement["p90_cm"]),
              fmt(agreement["inlier_1cm"], 100), fmt(agreement["inlier_2cm"], 100),
              fmt(agreement["cons_ratio"], 100))],
        ))
    else:
        sections.append("Both dense depth references are required for agreement and reference metrics.")
    return "\n\n".join(sections) + "\n"


def update_results_md(path, markdown):
    """Replace only the marker block, preserving surrounding bytes and line endings."""
    existing = path.read_bytes() if path.exists() else b""
    newline = b"\r\n" if b"\r\n" in existing else b"\n"
    body = markdown.strip().encode("utf-8").replace(b"\n", newline)
    block = newline.join((MARKER_START, body, MARKER_END))
    starts, ends = [list(re.finditer(rb"^" + marker + rb"(?=\r?$)", existing, re.MULTILINE))
                    for marker in (MARKER_START, MARKER_END)]
    if not starts and not ends:
        # Reuse existing trailing line breaks and preserve the original bytes.
        separator = b"" if not existing or existing.endswith(newline * 2) else (
            newline if existing.endswith(newline) else newline * 2
        )
        amended = existing + separator + block + newline
    elif len(starts) == len(ends) == 1 and starts[0].start() < ends[0].start():
        start = starts[0].start()
        end = ends[0].end()
        amended = existing[:start] + block + existing[end:]
    else:
        raise ValueError(f"Malformed Gap 1 marker block in {path}")
    if amended != existing:
        path.write_bytes(amended)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ply", type=Path, help="Directory of point_cloud_<frame>.ply files")
    mode.add_argument("--checkpoint", type=Path, help="DualRep_Dual skins checkpoint")
    mode.add_argument("--batch-default", action="store_true", help="Discover completed V1 runs")
    parser.add_argument("--joints", type=Path, help="Joints archive paired with --checkpoint")
    parser.add_argument("--model-name", help="Output label for a single model")
    parser.add_argument("--source", type=Path, default=SOURCE, help="V1 heldout split directory")
    parser.add_argument("--output", "--output-dir", dest="output", type=Path, default=RUN_ROOT / "geometry")
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--duogs-root", type=Path, default=DUOGS_ROOT)
    parser.add_argument("--ftgspp-root", type=Path, default=FTGSPP_ROOT)
    parser.add_argument("--models", nargs="+", choices=tuple(name for names in LAYOUTS.values() for name in names))
    parser.add_argument("--start", type=int, default=START)
    parser.add_argument("--end", type=int, default=END, help="Exclusive frame end")
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--vis-frames", type=int, nargs="*", default=[96])
    parser.add_argument("--vis-views", nargs="*", choices=VIEW_NAMES, default=["2.png", "28.png", "74.png"])
    parser.add_argument("--scene-origin", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--ref-duogs", type=Path, help="Dense DuoGS reference PLY directory")
    parser.add_argument("--ref-ftgspp", type=Path, help="Dense FTGS++ reference PLY directory")
    parser.add_argument("--update-results-md", type=Path, help="Insert or replace the Gap 1 results block")
    args = parser.parse_args(argv)
    if bool(args.checkpoint) != bool(args.joints):
        parser.error("--checkpoint and --joints must be used together")
    if (args.models and not args.batch_default) or (args.model_name and args.batch_default):
        parser.error("Use --models for batch mode and --model-name for single-model mode")
    if not START <= args.start < args.end <= END or args.frame_step < 1:
        parser.error(f"Use an increasing range within [{START}, {END}) and a positive --frame-step")
    if args.scene_origin and not all(map(math.isfinite, args.scene_origin)):
        parser.error("--scene-origin must contain three finite coordinates")
    if args.model_name and not re.fullmatch(r"[A-Za-z0-9_-]+", args.model_name):
        parser.error("--model-name must contain only letters, numbers, underscores, or hyphens")
    return args


def main(argv=None):
    args = parse_args(argv)
    frames = list(range(args.start, args.end, args.frame_step))
    requested = args.models or [name for names in LAYOUTS.values() for name in names]
    reference_paths = {"duogs": args.ref_duogs, "ftgspp_dense": args.ref_ftgspp}
    lookup = {name for name, path in reference_paths.items() if path is None}
    if args.batch_default:
        lookup.update(requested)
    discovered = discover_models(args.run_root, args.duogs_root, args.ftgspp_root, lookup)

    if args.batch_default:
        models = [discovered[name] for name in dict.fromkeys(requested) if name in discovered]
        missing = sorted(set(requested) - discovered.keys())
        if missing:
            print(f"Skipping missing or incomplete V1 models: {', '.join(missing)}", flush=True)
        if not models:
            raise ValueError("No completed models matched the V1 batch selection")
    else:
        models = [ModelSpec(args.model_name or "model", args.ply or args.checkpoint, args.joints)]

    refs = [ModelSpec(name, path) if path else discovered.get(name) for name, path in reference_paths.items()]
    if None in refs:
        if any(reference_paths.values()):
            raise ValueError("Both dense references are required. Supply the missing reference directory.")
        refs = []
    if refs and refs[0].path.resolve() == refs[1].path.resolve():
        raise ValueError("Use separate DuoGS and FTGS++ depth reference directories")
    for spec in (*models, *refs):
        paths = [spec.path] if spec.joints else [spec.path / f"point_cloud_{frame}.ply" for frame in frames]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)

    rows, agreement_rows, neighbors, origin = run_evaluation(args, models, refs, frames)
    model_scores = {}
    used_references = {spec.name: spec.path.resolve() for spec in refs}
    reference_models = set()
    for spec in models:
        model_rows = rows[spec.name]
        model_path = spec.path.resolve()
        if spec.joints is None and used_references.get(spec.name) == model_path:
            reference_models.add(spec.name)

        csv_path = Path(spec.name) / "depth_metrics.csv"
        write_csv(args.output / csv_path, ("frame", "camera", "pred_fg_pixels", "gt_fg_pixels",
                                          *SELF_METRICS, *REFERENCE_METRICS), model_rows)
        scores = summarize(model_rows, (*SELF_METRICS, *REFERENCE_METRICS))
        area_ratios = [row["pred_fg_pixels"] / row["gt_fg_pixels"]
                       for row in model_rows if row["gt_fg_pixels"] > 0]
        scores["pred_fg_ratio"] = mean(area_ratios) if area_ratios else None
        scores["valid_rows"]["pred_fg_ratio"] = len(area_ratios)
        model_scores[spec.name] = {
            "split": spec.split, "rows": len(model_rows), "csv": csv_path.as_posix(),
            "path": str(model_path), "joints": str(spec.joints.resolve()) if spec.joints else None,
            **scores,
        }
    agreement = summarize(agreement_rows, AGREEMENT_METRICS) if agreement_rows else None
    write_json(args.output / "summary.json", {
        "source": str(args.source.resolve()), "frames": frames, "views": VIEW_NAMES,
        "scene_origin": origin, "neighbors": neighbors, "aggregation": "mean of defined frame-camera scores",
        "models": model_scores, "references": {name: str(path) for name, path in used_references.items()},
        "inter_reference_agreement": agreement, "inter_reference_frame_views": agreement_rows,
    })
    markdown = summary_markdown(model_scores, agreement, reference_models)
    (args.output / "summary.md").write_text(markdown, encoding="utf-8")
    if args.update_results_md:
        update_results_md(args.update_results_md, markdown)


if __name__ == "__main__":
    main()
