"""Causal one-step Joints initialization. No renderer, file I/O, RNG or optimizer.

Coordinates and clipping are in world length per *sampled step*, not m/s.
The trainer snapshots the completed frame after regular_term_setup and replaces
warp.xyz_velocity once (Scene, not this module, adds it to the next position).
"""
from dataclasses import asdict, dataclass
import numpy as np

from .field import unpacked


GROUPS = ("A-safe", "Robust", "V+res", "G", "D", "X")


@dataclass(frozen=True)
class MotionSpec:
    filter_name: str = "F_M"
    support_name: str = "q"
    graph_scale: float = 0.02  # Same world unit and scale as the fixed V1 graph.
    kappa_a: float = 2.
    epsilon_a: float = 1e-6
    cap_a: float = 10.
    # Explicit, unoptimized development choices where D002 gives no number.
    max_edge_a: float = 4.
    stretch_a: float = 2.
    max_dispersion_a: float = 4.
    min_neighbors: int = 2
    min_weight: float = 1e-6
    spectrum_gap: float = 1e-5

    def __post_init__(self):
        if self.filter_name not in ("F_M", "F_H") or self.support_name not in ("q", "q_count"):
            raise ValueError("Unknown filter/support recipe")
        if self.filter_name == "F_M" and self.support_name == "q_count":
            raise ValueError("Only predefined D002 filter/gate pairs are admitted")
        if type(self.min_neighbors) is not int or self.min_neighbors < 1:
            raise ValueError("min_neighbors must be a positive integer")
        for key, value in asdict(self).items():
            if key not in ("filter_name", "support_name", "min_neighbors"):
                if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                    raise ValueError("Expected positive finite " + key)


def _ids(values, name):
    a = np.asarray(values)
    if a.ndim != 1 or not len(a) or a.dtype.kind not in "iu" or np.unique(a).size != a.size:
        raise ValueError("Expected unique integer " + name)
    return a


def _bool_mask(values, shape):
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind != "b":
        raise ValueError("Invalid boolean mask")
    return a


def _field(frame, ids, obs, spec):
    if obs is None or np.asarray(obs["frame_id"]).shape != () or obs["frame_id"] != frame:
        raise ValueError("Field must be from this completed frame")
    if not np.array_equal(ids, _ids(obs["ids"], "field IDs")):
        raise ValueError("Field persistent IDs/order differ")
    n = len(ids)
    valid = _bool_mask(obs["valid"], (n,))
    q, r = (np.asarray(obs[name], dtype=np.float64) for name in (spec.support_name, "r"))
    F = np.asarray(obs[spec.filter_name], dtype=np.float64)
    if F.shape == (n, 6):
        F = unpacked(F)
    if F.shape != (n, 3, 3) or q.shape != (n,) or r.shape != (n,):
        raise ValueError("Malformed world field")
    if not all(np.isfinite(a).all() for a in (F, q, r)):
        raise ValueError("Nonfinite field, including invalid placeholders")
    if np.any((q < 0) | (q > 1) | (r < 0) | (r > 1)):
        raise ValueError("Reliability outside [0,1]")
    if np.max(np.abs(F-F.swapaxes(-1, -2))) > 1e-7:
        raise ValueError("Nonsymmetric filter")
    eig, axes = np.linalg.eigh((F+F.swapaxes(-1, -2))*0.5)
    if np.min(eig) < -1e-7 or np.max(eig) > 1+1e-7:
        raise ValueError("Filter outside PSD contraction bounds")
    eig = np.clip(eig, 0, 1)
    return np.where(valid, q*r, 0.), eig, axes


def _prior(ids, xyz, v, hist, nb, dist, pqr, spec, a, counters):
    n, k = nb.shape
    prior = np.zeros((n, 3))
    available = np.zeros(n, dtype=bool)
    if not k:
        return prior, available
    # Chunk pairwise medoid costs; no N x N matrix. Invalid indices never gather.
    for lo in range(0, n, 1024):
        rows = np.arange(lo, min(n, lo+1024))
        ind, d = nb[rows], dist[rows]
        legal = (ind >= 0) & (ind < n) & (ind != rows[:, None]) & np.isfinite(d) & (d >= 0)
        safe = np.where(legal, ind, 0)
        counters["bad_index_or_distance_edges"] += int((~legal).sum())
        for j in range(1, k):
            dup = legal[:, j] & np.any((safe[:, :j] == safe[:, j, None]) & legal[:, :j], axis=1)
            counters["duplicate_edges"] += int(dup.sum())
            legal[:, j] &= ~dup
        far = legal & (d > spec.max_edge_a*a)
        counters["overlong_edges"] += int(far.sum())
        legal &= ~far
        # Geometry-only p on fixed admissible graph, BEFORE reliability weighting.
        nearest = np.min(np.where(legal, d, np.inf), axis=1, keepdims=True)
        nearest = np.where(np.isfinite(nearest), nearest, 0)
        dd = np.where(legal, d, nearest)
        with np.errstate(over="ignore", invalid="ignore"):
            delta = ((dd-nearest)/spec.graph_scale)*((dd+nearest)/spec.graph_scale)
        delta = np.where(dd == nearest, 0, delta)
        raw = np.where(legal, np.exp(-delta), 0)
        sums = raw.sum(axis=1, keepdims=True)
        p = raw / np.where(sums > 0, sums, 1)
        edge = xyz[rows, None, :] - xyz[safe]
        nbr_v = v[safe]
        # If own motion history is absent, compare completed edge with the fixed
        # first-frame edge. Never invent a previous position from an invalid v.
        old_len = np.linalg.norm(edge-v[rows, None, :]+nbr_v, axis=2)
        ref_len = np.where(hist[rows, None], old_len, dd)
        stretch = np.abs(np.linalg.norm(edge, axis=2)-ref_len)
        bad_stretch = legal & hist[safe] & (stretch > spec.stretch_a*a)
        counters["incompatible_edges"] += int(bad_stretch.sum())
        eligible = legal & hist[safe] & ~bad_stretch
        base = np.where(eligible, p*pqr[safe], 0.)
        used = base > 0
        counters["eligible_weighted_edges"] += int(used.sum())
        costs = np.linalg.norm(nbr_v[:, :, None, :]-nbr_v[:, None, :, :], axis=3)
        cost = np.einsum("bij,bj->bi", costs, base)
        cost = np.where(used, cost, np.inf)
        tied = used & (cost == cost.min(axis=1, keepdims=True))
        # Select the lowest persistent ID among exact minimizers (not KNN order).
        order = np.argsort(ids[safe], axis=1, kind="stable")
        pick = order[np.arange(len(rows)), np.argmax(np.take_along_axis(tied, order, axis=1), axis=1)]
        res = costs[np.arange(len(rows)), pick]
        b = base*np.minimum(1., spec.kappa_a*a/np.maximum(res, spec.epsilon_a*a))
        total = b.sum(axis=1)
        untrimmed = base.sum(axis=1)
        rms = np.sqrt((base*res**2).sum(axis=1)/np.where(untrimmed > 0, untrimmed, 1))
        insufficient = used.sum(axis=1) < spec.min_neighbors
        low_mass = total < spec.min_weight
        dispersed = rms > spec.max_dispersion_a*a
        ok = ~(insufficient | low_mass | dispersed)
        counters["insufficient_neighbor_rows"] += int(insufficient.sum())
        counters["low_neighbor_mass_rows"] += int(low_mass.sum())
        counters["high_dispersion_rows"] += int(dispersed.sum())
        available[rows] = ok
        prior[rows[ok]] = np.einsum("bi,bij->bj", b[ok], nbr_v[ok])/total[ok, None]
    return prior, available


def _stats(x):
    return dict(zip(("p50", "p90", "p99", "max"), map(float, np.percentile(x, [50, 90, 99, 100]))))


def predict_completed(*, frame, next_frame, frame_step, ids, previous_ids, velocity,
                      neighbors, distances, observation, group, xyz=None, spec=MotionSpec(),
                      history_valid=None):
    """Return detached next-step displacement + JSON diagnostics; never return xyz.

    All point arrays are in persistent row order. Graph entries are *row indices*,
    previous_ids is positionally paired with the already measured velocity, and
    None denotes no previous measured frame. A-safe returns None (keep native
    warp exactly). The caller must verify previous-frame provenance, frozen
    trained-only camera set and equal sampling interval; no future input API.
    """
    if group not in GROUPS:
        raise ValueError("Unknown M2 group")
    if not all(isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))
               for x in (frame, next_frame, frame_step)) or frame_step <= 0 or next_frame-frame != frame_step:
        raise ValueError("Require one known positive fixed sampling step")
    frame, next_frame, frame_step = map(int, (frame, next_frame, frame_step))
    info = dict(schema="dualrep-motion/1", group=group, frame=frame, next_frame=next_frame,
                frame_step=frame_step, units="world_length_per_sampled_step", config=asdict(spec))
    if group == "A-safe":
        return None, dict(info, source="unmodified_native_warp")
    ids = _ids(ids, "persistent IDs")
    n = len(ids)
    xyz, vel, dist = (np.asarray(x, dtype=np.float64) for x in (xyz, velocity, distances))
    nb = np.asarray(neighbors)
    if (xyz.shape != (n, 3) or not np.isfinite(xyz).all() or vel.shape != (n, 3)
            or nb.ndim != 2 or nb.shape[0] != n or nb.shape != dist.shape or nb.dtype.kind not in "iu"):
        raise ValueError("Malformed completed snapshot or fixed graph")
    # a is frozen by using the original first-frame graph distances at every call.
    legal = np.isfinite(dist) & (dist > 0) & (nb >= 0) & (nb < n) & (nb != np.arange(n)[:, None])
    for j in range(1, nb.shape[1]):
        legal[:, j] &= ~np.any((nb[:, :j] == nb[:, j, None]) & legal[:, :j], axis=1)
    if not legal.any():
        raise ValueError("Cannot calibrate D002 scale: no finite positive first-frame neighbor distance")
    a = float(np.median(dist[legal]))
    finite_v = np.isfinite(vel).all(axis=1)
    hist = finite_v.copy()
    if history_valid is not None:
        hist &= _bool_mask(history_valid, (n,))
    if previous_ids is None:
        hist[:] = False
    else:
        prev = _ids(previous_ids, "previous IDs")
        if prev.shape != ids.shape:
            raise ValueError("Changed topology: pair previous persistent IDs before giving displacement")
        hist &= ids == prev
    v = np.where(hist[:, None], vel, 0.)
    info.update(points=n, spacing=a, kappa=spec.kappa_a*a, epsilon=spec.epsilon_a*a, cap=spec.cap_a*a,
                history_valid_rows=int(hist.sum()), invalid_history_rows=int((~hist).sum()),
                nonfinite_velocity_rows=int((~finite_v).sum()), no_previous_frame=previous_ids is None)
    counters = dict.fromkeys(("bad_index_or_distance_edges", "duplicate_edges", "overlong_edges",
                              "incompatible_edges", "eligible_weighted_edges", "insufficient_neighbor_rows",
                              "low_neighbor_mass_rows", "high_dispersion_rows"), 0)
    if group == "Robust" or previous_ids is None:
        qr, eig, axes = np.ones(n), None, None
    else:
        qr, eig, axes = _field(frame, ids, observation, spec)
    prior, ok = _prior(ids, xyz, v, hist, nb, dist, qr, spec, a, counters)
    # D002: K = qrF; G takes trace AFTER the gate and spectral filter.
    strength = np.where(hist, qr, 0.)
    innovation = v-prior
    raw = prior.copy()
    mdiff = np.zeros(n)
    x_effect = np.zeros_like(raw)
    distinct = np.zeros(n, bool)
    if group != "Robust" and previous_ids is not None:
        distinct = (np.diff(eig, axis=1) > spec.spectrum_gap).all(axis=1)
        def apply(spectrum):
            coeff = np.einsum("nji,nj->ni", axes, innovation)
            return strength[:, None]*np.einsum("nij,nj->ni", axes, spectrum*coeff)
        true = apply(eig)
        # Keep degenerate rows unchanged rather than use an unstable eigenspace.
        swap = np.where(distinct[:, None], eig[:, ::-1], eig)
        wrong = apply(swap)
        mdiff = strength*np.linalg.norm(eig-swap, axis=1)
        x_effect = true-wrong
        if group == "V+res":
            raw += strength[:, None]*innovation
        elif group == "G":
            raw += (strength*eig.mean(axis=1))[:, None]*innovation
        else:
            raw += true if group == "D" else wrong
    if not np.isfinite(raw).all():
        raise FloatingPointError("Nonfinite next-step displacement")
    def cap(z):
        length = np.linalg.norm(z, axis=1)
        return z*np.minimum(1., spec.cap_a*a/np.maximum(length, spec.epsilon_a*a))[:, None]
    pred = cap(raw)
    changed = np.linalg.norm(x_effect, axis=1)
    if group in ("D", "X") and previous_ids is not None:
        actual_dx = np.linalg.norm(cap(prior+true)-cap(prior+wrong), axis=1)
    else:
        actual_dx = np.zeros(n)
    norm = np.linalg.norm(raw, axis=1)
    info.update(counters, neighbor_prior_rows=int(ok.sum()), zero_prior_rows=int((~ok).sum()),
                own_supported_rows=int((strength > 0).sum()) if group != "Robust" else 0,
                fallback_zero_rows=int((~ok & ((strength == 0) | (group == "Robust"))).sum()),
                spectrum_rows=(n if eig is not None else 0),
                degenerate_spectrum_rows=(int((~distinct).sum()) if eig is not None else 0),
                separable_spectrum_rows=int(distinct.sum()), operator_change_fro=_stats(mdiff),
                operator_changes=int((mdiff > spec.spectrum_gap*1e-3).sum()),
                dx_counterfactual_raw=_stats(changed), dx_counterfactual_capped=_stats(actual_dx),
                dx_applied_changed_rows=int((actual_dx > spec.epsilon_a*a).sum()),
                changed_from_measured_rows=int((np.linalg.norm(pred-v, axis=1) > spec.epsilon_a*a).sum()),
                clipped_rows=int((norm > spec.cap_a*a).sum()), measured_norm=_stats(np.linalg.norm(v, axis=1)),
                pre_cap_norm=_stats(norm), predicted_norm=_stats(np.linalg.norm(pred, axis=1)))
    return pred, info

