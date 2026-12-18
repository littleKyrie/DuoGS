"""Q1 diagnostics, not a training loss, trajectory evaluation or gate on NVS gains."""
import csv
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from xml.sax.saxutils import escape

import numpy as np

from .field import FieldSpec, field, unpacked
from .inputs import digest, dump, load, output_path, sha


STRATA = ("support", "contribution", "scale", "opacity", "texture", "degeneracy")
HELDOUT = {2, 4, 8, 11, 15, 17, 21, 28, 38, 74}


def write_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def bars(path, title, entries):
    """Dependency-free labeled horizontal plot; never rescale groups independently."""
    h = max(84, len(entries) * 23 + 58)
    mx = max((val for _, val in entries), default=0) or 1
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="890" height="{h}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="10" y="22" font-family="sans-serif">{escape(title)}</text>']
    for i, (label, val) in enumerate(entries):
        y = 40 + 23 * i
        lines += [f'<text x="10" y="{y+10}" font-family="monospace">{escape(label)}</text>',
                  f'<rect x="390" y="{y}" height="12" width="{400*val/mx:.3f}" fill="#216c83"/>',
                  f'<text x="798" y="{y+10}">{val:.5g}</text>']
    if not entries:
        lines.append('<text x="10" y="52">No estimable group</text>')
    path.write_text("\n".join(lines + ["</svg>"]), encoding="utf8")


def _unit(x):
    a = np.asarray(x, dtype=np.float64)
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def projections(centers, target, focal):
    """Known pinhole cameras. DLT below gets only 3x4 cameras and observed (u,v)."""
    cameras = []
    for c in centers:
        z = _unit(target - c)
        up = np.eye(3)[np.argmin(abs(z))]
        x = _unit(np.cross(up, z))
        r = np.stack([x, np.cross(z, x), z])
        cameras.append(np.diag([focal, focal, 1.]) @ np.column_stack([r, -r @ c]))
    return np.stack(cameras)


def triangulate(P, uv):
    """Homogeneous DLT with a design matrix built solely from 2D correspondences."""
    P, uv = np.asarray(P), np.asarray(uv)
    if len(P) < 2 or P.shape != (len(P), 3, 4) or uv.shape != (len(P), 2):
        raise ValueError("DLT needs at least two calibrated 2D observations")
    A = (uv[:, :, None] * P[:, None, 2] - P[:, :2]).reshape(-1, 4)
    _, sv, vt = np.linalg.svd(A, full_matrices=False)
    if sv[-2] <= sv[0] * 1e-12 or abs(vt[-1, 3]) <= 1e-12:
        raise ValueError("Triangulation not identifiable")
    return vt[-1, :3] / vt[-1, 3]


def synthetic(out, seed=0, trials=512, focal=700., radius=4., noise=.35):
    tic = time.perf_counter()
    if trials < 2 or seed < 0 or not all(math.isfinite(s) and s > 0 for s in (focal, radius, noise)):
        raise ValueError("Require trials >=2 and positive finite focal, radius, pixel noise")
    out = output_path(out)
    out.mkdir(parents=True)
    target = np.array([.4, -.23, .76])
    R = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])
    ring = np.array([[1., 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
    tetra = np.array([[1., 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    narrow = _unit([[.08, 0, 1], [-.08, 0, 1], [0, .04, 1], [0, -.04, 1]])
    layouts = dict(single=[[0, 0, 1]], narrow=narrow, ring=ring, dispersed=tetra,
                   rotated=narrow @ R.T, empty=ring, collinear=[[0, 0, 1], [0, 0, 1]],
                   antipodal=[[0, 0, 1], [0, 0, -1]], near_isotropic=tetra + np.eye(4, 3) * 1e-3)
    rng = np.random.default_rng(seed)
    spec = FieldSpec()
    reports, samples, errors, matrices = {}, [], [], {}
    for name, layout in layouts.items():
        dirs = _unit(layout)
        C = target + radius * dirs
        c = np.full((len(C), 1), 0. if name == "empty" else 4.)
        ans = field(target[None], C, c, np.zeros_like(c), c > 0, list(range(len(C))))
        H, M, fm, fh = [unpacked(ans[k])[0] for k in ("H", "M", "F_M", "F_H")]
        matrices[name] = (H, M, fm, fh)
        w = (c / (c + spec.c0)).ravel()
        expected = sum((v * (np.eye(3) - np.outer(u, u)) for v, u in zip(w, dirs)), np.zeros((3, 3)))
        denom = float(w.sum())
        expected_m = expected / denom if denom else expected
        fm_ref = np.linalg.solve(expected_m + spec.tau * np.eye(3), expected_m)
        fh_ref = np.linalg.solve(expected + spec.tau * spec.reference_support * np.eye(3), expected)
        eig = np.linalg.eigvalsh(M)
        expected_rank = 0 if name == "empty" else (2 if name in ("single", "collinear", "antipodal") else 3)
        checks = dict(H=np.allclose(H, expected), M=np.allclose(M, expected_m), F_M=np.allclose(fm, fm_ref),
                      F_H=np.allclose(fh, fh_ref), symmetric=np.allclose(M, M.T), psd=eig.min() >= -1e-12,
                      rank=np.linalg.matrix_rank(M, tol=1e-10) == expected_rank,
                      trace=np.isclose(eig.sum(), 2 if denom else 0))
        expected_dim = dict(single=1, narrow=1, ring=2, dispersed=0, rotated=1, empty=0,
                            collinear=1, antipodal=1, near_isotropic=0)
        checks["degeneracy"] = int(ans["weak_dimension"][0]) == expected_dim[name]
        if name == "rotated":
            checks["rotation_equivariance"] = all(np.allclose(b, R @ a @ R.T)
                                                   for a, b in zip(matrices["narrow"], matrices[name]))
        errors.extend(f"{name}/{k}" for k, v in checks.items() if not v)
        rep = reports[name] = dict(centers_world=C.tolist(), normalized_ray_weight=w.tolist(), checks={k: bool(v) for k, v in checks.items()}, eigen=eig.tolist(),
                                   weak_dimension=int(ans["weak_dimension"][0]), F_M=fm.tolist(), F_H=fh.tolist(),
                                   trials=0, failures=0)
        if expected_rank < 3:
            rep["reason"] = "No unique triangulation from noise-free image correspondences"
            continue
        P = projections(C, target, focal)
        obs = P @ np.r_[target, 1.]
        uv = obs[:, :2] / obs[:, 2:]
        if not np.allclose(triangulate(P, uv), target, atol=1e-10, rtol=1e-10):
            errors.append(f"{name}/noiseless_DLT")
        delta = []
        for i in range(trials):
            noisy = uv + rng.normal(0, noise, size=uv.shape)
            try:
                estimate = triangulate(P, noisy)
            except ValueError as exc:
                rep["failures"] += 1
                samples.append(dict(layout=name, trial=i, dx="", dy="", dz="", norm="", failure=str(exc)))
                continue
            d = estimate - target
            delta.append(d)
            samples.append(dict(layout=name, trial=i, dx=d[0], dy=d[1], dz=d[2],
                                norm=np.linalg.norm(d), failure=""))
        rep["trials"] = trials
        rep["success_count"] = len(delta)
        if len(delta) >= 2:
            E = np.asarray(delta)
            cov = np.cov(E.T)
            weak = unpacked(ans["weak_projector"])[0]
            dim = int(ans["weak_dimension"][0])
            rep.update(empirical_error_cov=cov.tolist(), rmse_world=float(np.sqrt((E**2).sum(1).mean())),
                       p95_world=float(np.quantile(np.linalg.norm(E, axis=1), .95)),
                       weak_energy_fraction=(float(np.sum((E @ weak)**2)/np.sum(E**2)) if dim and np.sum(E**2) > 0 else None),
                       isotropic_null_fraction=dim / 3 if dim else None)
        else:
            errors.append(f"{name}/insufficient_DLT_returns")
    write_rows(out / "samples.csv", samples)
    bars(out / "diagnostic.svg", "DLT RMSE (world units); known point, independent 2D pixel noise",
         [(k, v["rmse_world"]) for k, v in reports.items() if "rmse_world" in v])
    report = dict(kind="M1-A/1", seed=seed, trials=trials, focal_px=focal, radius_world=radius,
                  noise_sigma_px=noise, target=target.tolist(), layouts=reports, failures=errors,
                  seconds=time.perf_counter()-tic, code_sha256=sha(__file__),
                  field_sha256=sha(Path(__file__).with_name("field.py")), numpy=np.__version__,
                  files={f: sha(out/f) for f in ("samples.csv", "diagnostic.svg")},
                  scope="Synthetic calibrated pinhole only; not Actor4 or H4a")
    dump(out / "m1_summary.json", report)
    if errors:
        raise ArithmeticError("M1-A invariant failed: " + ", ".join(errors))
    return report


def axis_labels(record, gap):
    """For repeated eigenvalues rank only the isolated axes; no arbitrary tied basis."""
    return np.stack([record["gaps"][:, 0] > gap, (record["gaps"] > gap).all(1),
                     record["gaps"][:, 1] > gap], axis=1) & record["valid"][:, None]


def strata_labels(record, scales, opacity, keys=STRATA, gap=.05):
    if not keys or len(set(keys)) != len(keys) or set(keys) - set(STRATA):
        raise ValueError("Unknown/empty/duplicate strata")
    c = record["contribution"]
    tex = record["texture"]
    available = (c > 0) & np.isfinite(tex)
    t = np.where(available, tex, 0.).sum(0)/np.maximum(1, available.sum(0))
    t[available.sum(0) == 0] = np.nan
    columns = dict(contribution=c.sum(0), scale=scales, opacity=opacity, texture=t)
    bins, bounds = {}, {}
    for key, v in columns.items():
        finite = np.isfinite(v)
        q = np.quantile(v[finite], [1/3, 2/3]) if finite.any() else []
        bounds[key] = list(map(float, q))
        bins[key] = np.where(finite, np.searchsorted(q, v, side="left").astype(str), "missing")
    bins["support"] = record["n"].astype(str)
    ranks = axis_labels(record, gap)
    bins["degeneracy"] = ["".join("wms"[j] for j in range(3) if r[j]) or "unranked" for r in ranks]
    names = ["|".join(str(bins[k][i]) for k in keys) for i in range(c.shape[1])]
    return names, bounds, t, ranks


def stratified_draw(names, count, rng):
    """One draw per randomly permuted occupied cell per round; never outcome-selected."""
    if count < 1:
        raise ValueError("samples-per-frame must be >=1")
    groups = defaultdict(list)
    for i, key in enumerate(names):
        groups[key].append(i)
    cells = sorted(groups)
    for k in cells:
        rng.shuffle(groups[k])
    selected = []
    while cells and len(selected) < count:
        rng.shuffle(cells)
        for k in cells:
            selected.append(groups[k].pop())
            if len(selected) >= count:
                break
        cells = [k for k in cells if groups[k]]
    return selected


def _audit_actor(s, frames):
    train = set(s["train"])
    ring4 = {"0.png", "24.png", "30.png", "60.png"}
    ring8 = ring4 | {"3.png", "37.png", "50.png", "56.png"}
    if (s["scene"] != "Actor4_Bass" or s["unit"] != "Actor4_world" or s["fps"] != 30
            or s["background"] != "white" or train not in (ring4, ring8)
            or set(s["heldout"]) != {f"{n}.png" for n in HELDOUT}
            or not set(frames) <= set(s["frames"]) or not set(frames) <= set(range(74, 116))
            or not frames or list(frames) != sorted(set(frames))):
        raise ValueError("Require Actor4 train-only ring4/ring8 prepared inputs and increasing frames within 74..115")


def strict_draw(render, cam, g, pipe, bg):
    import torch
    value = render(cam, g, pipe(True), bg)["render"]
    if not torch.isfinite(value).all():
        raise FloatingPointError("Nonfinite render; no metric published")
    return value


def perturb(inputs, archive, out, legacy_source=None, frames=(74, 94, 115), seed=0,
            samples_per_frame=8, epsilon_scales=(.1, .3), strata=STRATA):
    tic = time.perf_counter()
    if (seed < 0 or samples_per_frame < 1 or not epsilon_scales or len(set(epsilon_scales)) != len(epsilon_scales)
            or any(not math.isfinite(k) or k <= 0 for k in epsilon_scales)
            or not strata or len(set(strata)) != len(strata) or set(strata) - set(STRATA)):
        raise ValueError("Invalid sampling configuration")
    root, archive = Path(inputs).resolve(), Path(archive).resolve()
    # Check the advertised split before reading even a single training image.
    raw = load(root / "v2_inputs.json")
    _audit_actor(raw["spec"], frames)
    from .actor4_contract import protected_paths, verified
    out = output_path(out, root, archive, legacy_source, raw["source"], *protected_paths(root, raw))
    # Authenticate the known train bytes and reject holdout aliases before any staged PNG read.
    m = verified(root)
    if m != raw:
        raise ValueError("Actor4 input manifest changed during verification")
    import torch
    from scipy.spatial import cKDTree
    from DualRep_Dual.joints.joint_trajectory import FrozenJointTrajectory
    from DualRep_Dual.utils.data import StreamingDataset
    from DualRep_Dual.utils.config import DataConfig
    from gaussian_renderer import render
    from utils.camera_utils import loadCam
    from .observe import extract, view, pipe, active_degree
    from .training import joints_camera_info
    tr = FrozenJointTrajectory(archive)
    if set(frames) - set(tr.frames):
        raise ValueError("Joints archive does not cover the requested frames")
    out.mkdir(parents=True)
    # C004 handles training/archive authentication, true T*alpha, field and CPU IDs.
    idx = extract(root, archive, out / "field", list(frames), None, 2, legacy_source=legacy_source)
    if idx["input_hash"] != digest(m) or idx["trajectory_hash"] != tr.index_hash:
        raise ValueError("Field and perturbation inputs/archive disagree")
    data = StreamingDataset(DataConfig(source_path=str(root), format="transforms", frame_st=frames[0],
                                       frame_ed=frames[-1]+1, fps=30., resolution=2, white_background=True, eval=False))
    if data.train_names != idx["camera_names"] or data.eval_names:
        raise ValueError("Training cameras differ from authenticated extraction")
    bg = torch.ones(3, device="cuda")
    rows, blocks, baselines, failures = [], [], [], []
    summary_groups = defaultdict(list)
    pairs = defaultdict(dict)
    with torch.no_grad():
        for fr in idx["frames"]:
            f = int(fr["frame"])
            ft = time.perf_counter()
            a = tr.frame(f)
            g = view(a, active_degree(tr.index, f)[0])
            xyz0 = g.get_xyz.clone()
            archive_xyz = a.xyz.numpy()
            shard = out / "field" / fr["file"]
            if sha(shard) != fr["sha256"]:
                raise IOError("Observation shard hash mismatch")
            with np.load(shard, allow_pickle=False) as z:
                rec = {k: z[k] for k in ("ids", "xyz", "eigenvectors", "gaps", "n", "S", "valid",
                                          "eigen", "texture", "contribution")}
            if not np.array_equal(a.ids.numpy(), rec["ids"]) or not np.array_equal(archive_xyz, rec["xyz"]):
                raise ValueError("Field IDs/geometry differ from frozen snapshot")
            scale = np.exp(a.log_scales.numpy().mean(1))  # per-Gaussian geometric mean, world units
            opacity = g.get_opacity.reshape(-1).cpu().numpy()
            labels, cuts, texture, ranks = strata_labels(rec, scale, opacity, strata, idx["thresholds"]["gap"])
            rng = np.random.default_rng([seed, f])
            selected = stratified_draw(labels, samples_per_frame, rng)
            # Local spacing is measured at this frame, not inherited from a different frame.
            coords = archive_xyz.astype(float)
            k = min(7, len(coords))
            distances = cKDTree(coords).query(coords[selected], k=list(range(1, k+1)))[0]
            spacings = np.median(distances[:, 1:], axis=1) if k > 1 else np.zeros(len(selected))
            cameras = []
            for uid, name in enumerate(data.train_names):
                ci = joints_camera_info(data.by_name[name], root / str(f) / name, uid)
                cam = loadCam(SimpleNamespace(resolution=2, data_device="cuda"), uid, ci, 1)
                i0 = strict_draw(render, cam, g, pipe, bg)
                path = out / f"I0_{f}_{Path(name).stem}.npz"
                with path.open("xb") as st:
                    np.savez_compressed(st, rgb=i0.cpu().numpy())
                baselines.append(dict(frame=f, camera=name, file=path.name, sha256=sha(path)))
                cameras.append((name, cam, i0))
            for j, spacing in zip(selected, spacings):
                if not np.isfinite(spacing) or spacing <= 0:
                    failures.append(dict(frame=f, joint=j, reason="nonpositive local spacing")); continue
                dirs = [(tag, rec["eigenvectors"][j, :, ix]) for ix, tag in enumerate(("weak", "middle", "strong")) if ranks[j, ix]]
                dirs.append(("random", _unit(np.random.default_rng([seed, f, j, 1001]).normal(size=3))))
                for tag, direction in dirs:
                    for mult in epsilon_scales:
                        eps = spacing * mult
                        values = {}
                        try:
                            for sign in (1, -1):
                                # Only one center changes in a disposable GPU view; all learned parameters stay frozen.
                                g.spatial.xyz[j].copy_(xyz0[j] + xyz0.new_tensor(sign * eps * direction))
                                actual = (g.spatial.xyz[j].double() - xyz0[j].double()).cpu().numpy()
                                if np.linalg.norm(actual - sign * eps * direction) > .02 * eps:
                                    raise ArithmeticError("Requested epsilon not representable at this coordinate")
                                for n, cam, i0 in cameras:
                                    im = strict_draw(render, cam, g, pipe, bg)
                                    values[n, sign] = float((im.double()-i0.double()).square().sum().item())
                        finally:
                            g.spatial.xyz[j].copy_(xyz0[j])
                        per_view = {n: (values[n, 1] + values[n, -1]) / (2 * eps**2) for n, _, _ in cameras}
                        rows.append(dict(frame=f, joint_id=j, stratum=labels[j], axis=tag, epsilon_scale=mult,
                                         epsilon_world=eps, spacing_world=spacing, xyz_direction=json.dumps(direction.tolist()),
                                         support_views=int(rec["n"][j]), sum_C=float(rec["contribution"][:, j].sum()),
                                         S=float(rec["S"][j]), gaussian_scale=float(scale[j]), opacity=float(opacity[j]),
                                         texture=(float(texture[j]) if np.isfinite(texture[j]) else ""),
                                         eigen=json.dumps(rec["eigen"][j].tolist()), identifiable="".join(np.array(["w","m","s"])[ranks[j]]) or "none",
                                         mean_view_sensitivity=np.mean(list(per_view.values())),
                                         per_view=json.dumps(per_view), squared_norm_plus=json.dumps({n: values[n,1] for n in per_view}),
                                         squared_norm_minus=json.dumps({n: values[n,-1] for n in per_view})))
                        summary_groups[(tag, mult)].append(rows[-1]["mean_view_sensitivity"])
                        pairs[(f, j, mult)][tag] = rows[-1]["mean_view_sensitivity"]
            if not torch.equal(xyz0, g.get_xyz):
                raise RuntimeError("Position restoration failed")
            for _, cam, i0 in cameras:
                if not torch.equal(i0, strict_draw(render, cam, g, pipe, bg)):
                    raise RuntimeError("Restored render differs from I0 (do not interpret perturbations)")
            blocks.append(dict(frame=f, N=len(labels), n_sampled=len(selected), selected_ids=selected,
                               population=dict(Counter(labels)), sample=dict(Counter(labels[i] for i in selected)),
                               tertile_cutpoints=cuts, seconds=time.perf_counter()-ft, restored=True))
    tr.verify_integrity()
    if not rows:
        dump(out/"failed.json", dict(failures=failures, reason="No computable perturbations"))
        raise ValueError("No computable perturbations")
    write_rows(out / "samples.csv", rows)
    grouped = [dict(axis=k[0], epsilon_scale=k[1], n=len(v), median=float(np.median(v)),
                    p10=float(np.quantile(v,.1)), p90=float(np.quantile(v,.9))) for k,v in sorted(summary_groups.items())]
    ordered = [x for x in pairs.values() if "weak" in x and "strong" in x]
    bars(out / "diagnostic.svg", "Frozen Joints: median unweighted training-camera RGB sensitivity (selected sample)",
         [(f"{d['axis']} / {d['epsilon_scale']}x spacing", d["median"]) for d in grouped])
    marginals = defaultdict(list)
    for row in rows:
        for key, label in zip(strata, row["stratum"].split("|")):
            marginals[(key, label, row["axis"], row["epsilon_scale"])].append(row["mean_view_sensitivity"])
    stratified_summary = [
        dict(stratum=k[0], bin=k[1], axis=k[2], epsilon_scale=k[3], n=len(v),
             median=float(np.median(v)), p10=float(np.quantile(v,.1)), p90=float(np.quantile(v,.9)))
        for k,v in sorted(marginals.items())
    ]
    report = dict(kind="M1-B/1", per_marginal_stratum=stratified_summary, source_provenance=idx["source_provenance"], training_cameras=data.train_names,
                  aggregation="mean over ALL training views including zero responses; squared L2 over all raw float RGB entries",
                  scope="Single-point frozen-Joints render sensitivity only, not a 3D accuracy estimate or loss gradient",
                  selection="seeded round-robin over permuted nonempty joint strata; descriptive sample medians, not population estimates",
                  strata=list(strata), seed=seed, samples_per_frame=samples_per_frame, epsilon_scales=list(epsilon_scales),
                  resolution=2, frames=blocks, input_hash=digest(m), archive_hash=tr.index_hash,
                  field_index_sha256=sha(out/"field"/"index.json"), code_sha256=sha(__file__),
                  files={f: sha(out/f) for f in ("samples.csv", "diagnostic.svg")}, baselines=baselines,
                  failures=failures, restore="all selected frames: exact xyz and repeated I0, plus final archive integrity",
                  per_axis=grouped, comparable_joint_scales=len(ordered),
                  weak_gt_strong=sum(int(x["weak"] > x["strong"]) for x in ordered),
                  weak_eq_strong=sum(int(x["weak"] == x["strong"]) for x in ordered),
                  seconds=time.perf_counter()-tic, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
    dump(out / "m1_summary.json", report)
    return report

