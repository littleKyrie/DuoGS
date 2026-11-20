# Reference metrics for point clouds, depth maps, and silhouettes.

import numpy as np


def point_cloud_errors(predicted, reference, threshold=0.01):
    """Symmetric mean Euclidean Chamfer (not squared), in input coordinate units."""
    from scipy.spatial import cKDTree
    p, r = np.asarray(predicted), np.asarray(reference)
    if p.ndim != 2 or r.ndim != 2 or p.shape[1:] != (3,) or r.shape[1:] != (3,) or threshold <= 0:
        raise ValueError("Expected Nx3 point clouds and positive distance threshold")
    if not np.isfinite(p).all() or not np.isfinite(r).all():
        raise ValueError("Point clouds must be finite")
    if not len(p) or not len(r):
        return dict(chamfer=None, precision=None, recall=None, fscore=None, threshold=threshold)

    # Query both directions to measure prediction and reference coverage.
    to_reference = cKDTree(r).query(p)[0]
    to_prediction = cKDTree(p).query(r)[0]
    precision, recall = float((to_reference <= threshold).mean()), float((to_prediction <= threshold).mean())
    return dict(
        chamfer=float((to_reference.mean() + to_prediction.mean()) / 2),
        precision=precision,
        recall=recall,
        fscore=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        threshold=threshold
    )


def depth_errors(predicted, reference, valid=None):
    p, r = np.asarray(predicted), np.asarray(reference)
    if p.shape != r.shape:
        raise ValueError("Depth maps must have the same shape")

    # Intersect valid reference depths with the optional visibility mask.
    mask = np.isfinite(p) & np.isfinite(r) & (r > 0)
    if valid is not None:
        mask &= np.asarray(valid, bool)
    errors = (p - r)[mask]
    return dict(
        count=int(len(errors)),
        mae=float(np.abs(errors).mean()) if len(errors) else None,
        rmse=float(np.sqrt((errors ** 2).mean())) if len(errors) else None
    )


def silhouette_iou(predicted, reference):
    p, r = np.asarray(predicted, bool), np.asarray(reference, bool)
    if p.shape != r.shape:
        raise ValueError("Silhouette shapes differ")

    # Treat two empty silhouettes as a perfect match.
    union = (p | r).sum()
    return float((p & r).sum() / union) if union else 1.0
