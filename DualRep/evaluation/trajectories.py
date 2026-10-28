# Reference trajectory metrics for position, final drift, and velocity.

import numpy as np


def trajectory_errors(predicted, reference, times, valid=None, threshold=0.01):
    p, r, times = np.asarray(predicted), np.asarray(reference), np.asarray(times)
    if p.shape != r.shape or p.ndim != 3 or p.shape[-1] not in (2, 3) or times.shape != (len(p),):
        raise ValueError("Expected matching [T,N,2|3] tracks and [T] times")
    if threshold <= 0 or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError("Require positive threshold and increasing finite times")
    valid = np.ones(p.shape[:-1], bool) if valid is None else np.asarray(valid, bool)
    if valid.shape != p.shape[:-1]:
        raise ValueError("Track visibility mask has incorrect shape")
    if not np.isfinite(p[valid]).all() or not np.isfinite(r[valid]).all():
        raise ValueError("Visible track samples must be finite")

    # Velocity errors require valid observations in both adjacent frames.
    error = np.linalg.norm(p - r, axis=-1)
    values = error[valid]
    pair_valid = valid[1:] & valid[:-1]

    # Use time differences in seconds to support arbitrary frame steps.
    dt = np.diff(times)[:, None, None]
    velocity_error = np.linalg.norm(
        (np.diff(p, axis=0) - np.diff(r, axis=0)) / dt, axis=-1
    )[pair_valid]
    final = error[-1][valid[-1]] if len(error) else np.asarray([])

    # Return None for missing measurements rather than reporting zero error.
    return dict(
        count=int(len(values)),
        mean=float(values.mean()) if len(values) else None,
        median=float(np.median(values)) if len(values) else None,
        p95=float(np.percentile(values, 95)) if len(values) else None,
        pck=float((values <= threshold).mean()) if len(values) else None,
        threshold=float(threshold),
        final_drift=float(final.mean()) if len(final) else None,
        velocity_error=float(velocity_error.mean()) if len(velocity_error) else None
    )
