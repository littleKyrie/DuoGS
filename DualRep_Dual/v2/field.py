"""Single-frame directional observability; NumPy CPU, world axes, no training state."""
from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class FieldSpec:
    tau: float = 0.1
    reference_support: float = 2.0
    c0: float = 4.0
    w_min: float = 0.05
    s_min: float = 1e-6
    s0: float = 1.0
    e0: float = 0.05
    gap: float = 0.05
    tie: float = 1e-9

    def __post_init__(self):
        for k, v in asdict(self).items():
            if isinstance(v, bool) or not np.isfinite(v) or v <= 0:
                raise ValueError(f"Invalid positive finite {k}: {v}")
        if self.w_min >= 1 or self.gap >= 1:
            raise ValueError("w_min and gap must be below 1")


def weak_subspace(matrix, valid, gap=0.05, tie=1e-9):
    """Largest unique adjacent eigengap, sorted ascending; d=0 means unavailable."""
    vals, axes = np.linalg.eigh(matrix)
    diff = np.diff(vals, axis=-1)
    ok = valid & (diff.max(axis=-1) > gap) & (np.abs(diff[..., 0] - diff[..., 1]) > tie)
    dim = np.where(ok, 1 + np.argmax(diff, axis=-1), 0)
    selected = np.arange(3) < dim[..., None]
    proj = (axes * selected[..., None, :]) @ axes.swapaxes(-1, -2)
    return vals, diff, dim, proj


def packed(matrix):
    return matrix[..., (0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2)]


def unpacked(six):
    return six[..., [[0, 1, 2], [1, 3, 4], [2, 4, 5]]]


def field(xyz, centers, contribution, residual, residual_valid, cameras, *,
          area_ratio=None, spec=FieldSpec(), weight_mode="contribution", chunk=8192):
    """[N,3], [V,3], [V,N] per-view T*alpha sums & local mean RGB errors.

    Invalid residuals have an independent boolean mask; do not censor contributions.
    All matrices are world-frame dimensionless, H is scaled by camera-weight sum.
    """
    xyz, centers, c, e = (np.asarray(a, dtype=np.float64) for a in (xyz, centers, contribution, residual))
    good = np.asarray(residual_valid)
    if xyz.ndim != 2 or xyz.shape[1:] != (3,) or centers.shape != (len(cameras), 3):
        raise ValueError("Invalid world xyz/camera center shape")
    if not len(cameras) or len(set(cameras)) != len(cameras) or not len(xyz):
        raise ValueError("Empty geometry or duplicate/empty camera IDs")
    if c.shape != (len(cameras), len(xyz)) or e.shape != c.shape or good.shape != c.shape or good.dtype != bool:
        raise ValueError("Expected V x N per-point observations and boolean residual_valid")
    if not all(np.isfinite(a).all() for a in (xyz, centers, c)) or np.any(c < 0):
        raise ValueError("Nonfinite geometry or invalid contribution")
    if np.any(~np.isfinite(e[good])) or np.any((e[good] < 0) | (e[good] > 1)):
        raise ValueError("Invalid observed RGB residual")
    area = np.ones(len(cameras)) if area_ratio is None else np.asarray(area_ratio, dtype=np.float64)
    if area.shape != (len(cameras),) or not np.isfinite(area).all() or np.any(area <= 0):
        raise ValueError("Actual/reference image area must be positive")
    if chunk < 1 or weight_mode not in ("contribution", "equal_supported"):
        raise ValueError("Invalid chunk/weight mode")
    rows = []
    for start in range(0, len(xyz), chunk):
        sl = slice(start, start + chunk)
        ray = xyz[None, sl] - centers[:, None]
        dist = np.linalg.norm(ray, axis=2)
        if not np.isfinite(dist).all() or np.any((dist == 0) & (c[:, sl] > 0)):
            raise ValueError("Invalid distance or contributing point coincides with camera")
        u = np.divide(ray, dist[..., None], out=np.zeros_like(ray), where=dist[..., None] > 0)
        w = c[:, sl] / (c[:, sl] + spec.c0 * area[:, None])
        if weight_mode == "equal_supported":
            w = (w > 0).astype(np.float64)
        S = w.sum(0)
        valid = S > spec.s_min
        H = S[:, None, None] * np.eye(3) - np.einsum("vni,vnj,vn->nij", u, u, w)
        M = np.divide(H, S[:, None, None], out=np.zeros_like(H), where=valid[:, None, None])
        eigen, axes = np.linalg.eigh(M)
        if np.any(eigen < -1e-10) or np.any(eigen > 1 + 1e-10):
            raise ArithmeticError("Observation matrix outside PSD bounds")
        # Matrices are bounded and double precision. Values below eigensolver
        # backward error cannot distinguish geometric zero from roundoff.
        eigen=np.where(eigen<=8*np.finfo(np.float64).eps,0.,np.minimum(eigen,1.))
        gaps=np.diff(eigen,axis=1)
        selected=valid & (gaps.max(1)>spec.gap)&(np.abs(gaps[:,0]-gaps[:,1])>spec.tie)
        dim=np.where(selected,1+np.argmax(gaps,axis=1),0)
        U=axes.swapaxes(-1,-2)
        P=(axes*(np.arange(3)<dim[:,None])[:,None,:])@U
        # Avoid ill-conditioned dense solves for tiny tau. The stable half
        # spectrum is used directly and exact zero modes stay unresponsive.
        def filtered(lamb,reg):
            if np.isinf(reg):return np.zeros_like(M)
            ratio=np.divide(lamb,lamb+reg,out=np.zeros_like(lamb),where=lamb>0)
            return (axes*ratio[:,None,:])@U
        I = np.eye(3)
        FM=filtered(eigen,spec.tau)
        FH=filtered(eigen*S[:,None],spec.tau*spec.reference_support)
        n = (w > spec.w_min).sum(0)
        neff = np.divide(S*S, (w*w).sum(0), out=np.zeros_like(S), where=valid)
        qcount = (n >= 2) * np.clip(neff-1, 0, 1)
        q = S/(S+spec.s0) * qcount
        mask = good[:, sl] & (w > 0)
        order = np.argsort(np.where(mask, e[:, sl], np.inf), axis=0, kind="stable")
        ew = np.take_along_axis(np.where(mask, w, 0), order, axis=0)
        total = ew.sum(0)
        i = (np.cumsum(ew, axis=0) >= 0.5*total).argmax(0)
        med = np.take_along_axis(e[:, sl], order[i, np.arange(len(S))][None, :], axis=0)[0]
        has = valid & (total > 0)
        med[~has] = np.nan
        reliab = np.zeros_like(S)
        reliab[has] = 1 / (1 + (med[has]/spec.e0)**2)
        rows.append(dict(S=S,n=n,n_eff=neff,e=med,q=q,q_count=qcount,r=reliab,valid=valid,
                         H=packed(H),M=packed(M),F_M=packed(FM),F_H=packed(FH),
                         W_M=packed(I-FM),W_H=packed(I-FH),eigen=eigen,gaps=gaps,
                         weak_dimension=dim,weak_projector=packed(P),residual_available=has,
                         eigenvectors=axes,trace_M=np.trace(M,axis1=1,axis2=2),
                         M_symmetry_error=np.max(np.abs(M-M.swapaxes(-1,-2)),axis=(1,2)),
                         FM_solve_residual=np.max(np.abs((M+spec.tau*I)@FM-M),axis=(1,2)),
                         FH_solve_residual=np.max(np.abs(H@FH+spec.tau*(spec.reference_support*FH)-H),axis=(1,2))))
    return {key:np.concatenate([row[key] for row in rows]) for key in rows[0]}
