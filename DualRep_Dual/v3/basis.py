"""Frozen, reconstructible owner/time signals; never touch the sampling RNG."""
import hashlib
import math

import numpy as np
import torch


def bounded(x, c):
    return x.tanh() if c == 1 else c * (x / c).tanh()


def upper_bounded(x, c):
    return x.tanh() if c == 1 else torch.where(x >= 0, bounded(x, c), x.tanh())


def polynomial(frames, k):
    x = torch.as_tensor(frames, dtype=torch.float64)
    if len(x) < k + 1 or not (x[1:] > x[:-1]).all():
        raise ValueError("The requested basis requires k+1 distinct ordered frames")
    x = 2 * (x - x[0]) / (x[-1] - x[0]) - 1
    columns = []
    for n in range(1, k + 1):
        q = x.pow(n)
        q = q - q.mean()
        for col in columns:
            q = q - (q * col).mean() * col
        columns.append(q / q.square().mean().sqrt())
    return torch.stack(columns, dim=-1)


def strain(sequence):
    graph = torch.as_tensor(sequence.graph()[0], dtype=torch.long)
    if graph.shape != (sequence.count, 8):
        raise ValueError("PSD requires exactly eight first-frame neighbors")
    def lengths(frame):
        xyz = sequence.frame(frame).xyz.detach().cpu().double()
        return torch.linalg.vector_norm(xyz[graph] - xyz[:, None], dim=-1).clamp_min(1e-4)
    reference = lengths(sequence.frames[0])
    rows = []
    for frame in sequence.frames:
        e = (lengths(frame) / reference).log().clamp(-.5, .5).sort(-1).values[:, 1:-1]
        rows.append(torch.stack([e.mean(-1), (e.var(-1, unbiased=False) + 1e-8).sqrt()], -1))
    values = torch.stack(rows)
    centered = values - values.mean(0)
    variance = centered.square().mean(0)
    valid = variance >= 1e-8
    # Center each joint, but use one effective scene RMS per channel.
    # Otherwise every tiny joint motion is artificially promoted to unit RMS.
    effective = (variance * valid).sum(0) / valid.sum(0).clamp_min(1)
    return torch.where(valid[None], centered / effective.sqrt().clamp_min(1e-4), 0.)


def make_basis(mode, sequence, count, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    if mode == "psd":
        values = strain(sequence)
    elif mode == "tstat":
        values = torch.from_numpy(rng.integers(0, 2, size=(count, 2)) * 2 - 1)
    elif mode == "ttie":
        values = torch.zeros((len(sequence.frames), 2))
    else:
        values = polynomial(sequence.frames, 1 if mode == "tlin" else 2)
        if mode == "tperm":
            values = values[rng.permutation(len(values))]
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite temporal basis")
    values = values.float().contiguous()
    return values, hashlib.sha256(values.numpy().tobytes()).hexdigest()


def local_code(position, frame):
    mode = position.config.temporal_offset_mode
    if mode == "none":
        return position.offset
    basis = position.temporal_basis
    if mode != "tstat":
        basis = basis[position.sequence.frames.index(frame)]
    if mode == "psd":
        basis = basis[position.temporal_owner]
    return position.offset + (position.temporal_coeff * basis.unsqueeze(-1)).sum(-2) / math.sqrt(basis.shape[-1])
