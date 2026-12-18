"""D002 binding operators. Frozen evidence is in world axes; d is dimensionless local."""
import math
import numpy as np
import torch

GROUPS = ("A", "G", "D", "X", "D-same", "U", "Add")
GATES = ("strict", "valid", "hybrid")
ROUTES = ("F_M", "F_H")
EYE = np.eye(3)


def contraction(a, name, tolerance=3e-6):
    a = np.asarray(a, np.float64)
    if a.ndim != 3 or a.shape[1:] != (3, 3) or not len(a) or not np.isfinite(a).all():
        raise ValueError(f"Invalid {name}: expected finite nonempty [N,3,3]")
    if np.max(np.abs(a-a.transpose(0, 2, 1))) > tolerance:
        raise ValueError(f"Non-symmetric {name}")
    a = (a+a.transpose(0, 2, 1))*0.5
    ev = np.linalg.eigvalsh(a)
    if ev.min() < -tolerance or ev.max() > 1+tolerance:
        raise ValueError(f"{name} is not a PSD contraction")
    return a


def gate_value(mode, mapping_valid, joint_valid, skin_valid, nj, ns, qj, qs, rs, low_support=None):
    if mode not in GATES:
        raise ValueError("Unknown gate")
    nj, ns, qj, qs, rs = map(np.asarray, (nj, ns, qj, qs, rs))
    flags = [np.asarray(x) for x in (mapping_valid, joint_valid, skin_valid)]
    if any(x.dtype != bool for x in flags) or nj.dtype.kind not in 'iu' or ns.dtype.kind not in 'iu':
        raise ValueError("Invalid validity/count types")
    if nj.ndim != 1 or any(x.shape != nj.shape for x in [ns, qj, qs, rs, *flags]):
        raise ValueError("Gate columns must align")
    if (nj < 0).any() or (ns < 0).any() or any(not np.isfinite(x).all() or (x<0).any() or (x>1).any() for x in (qj,qs,rs)):
        raise ValueError("Invalid reliability, support or residual")
    on = flags[0] & flags[1] & flags[2] & (nj>=1) & (ns>=2)
    if low_support is not None:
        low = np.asarray(low_support)
        if low.dtype != bool or low.shape != nj.shape:
            raise ValueError("Invalid low support flag")
        on &= ~low
    factor = qj if mode=="strict" else (np.where(nj==1, 1., qj) if mode=="hybrid" else 1.)
    return on*factor*qs*rs


def build_operators(fj, fs, transform, gate, group, alpha=.5, gap=1e-7):
    if group not in GROUPS or isinstance(alpha, bool) or not 0 <= alpha < 1 or not np.isfinite(gap) or gap<=0:
        raise ValueError("Invalid binding group/alpha/gap")
    j, s = contraction(fj, "F_J"), contraction(fs, "F_S")
    t, g = np.asarray(transform, np.float64), np.asarray(gate, np.float64)
    if s.shape!=j.shape or t.shape!=j.shape or g.shape!=(len(j),) or not np.isfinite(t).all() or not np.isfinite(g).all() or (g<0).any() or (g>1).any():
        raise ValueError("Mismatched T or gate")
    if np.linalg.svd(t, compute_uv=False)[:, 0].max() > 1+3e-6:
        raise ValueError("Local-to-world offset_transform expands")
    # D-same substitutes only the Skin matrix, never a reliability, mask or gate.
    w = EYE-j
    b = contraction(w @ (j if group=="D-same" else s) @ w, "B")
    if group=="D-same" and np.linalg.eigvalsh(b)[:, -1].max() > 4/27+3e-6:
        raise ArithmeticError("Same-field spectral bound violated")
    direct = contraction((alpha*g)[:, None, None]*(t.transpose(0,2,1) @ b @ t), "K")
    vals, axes = np.linalg.eigh(direct)
    unique = (np.diff(vals,axis=-1)>gap).all(1)
    if group=="G":
        k = vals.mean(1)[:,None,None]*EYE
    elif group=="X":
        # Swap extremal eigenresponses for separated spectra. For ties, avoid an
        # arbitrary LAPACK basis: rigidly permute coordinates in the local frame.
        wrong = (axes*vals[:, None, ::-1]) @ axes.transpose(0,2,1)
        permuted = direct[:, [2,0,1], :][:, :, [2,0,1]]
        k = np.where(unique[:,None,None], wrong, permuted)
    elif group in ("A", "U", "Add"):
        k = np.zeros_like(direct)
    else:
        k = direct
    return b, k, {"separated": unique, "direct_eigen": vals,
                  "delta_K": np.linalg.norm(direct-k, axis=(1,2))}


def directional_audit(z, kd_matrix, kx_matrix, actual_increment, weight):
    """Same-state derivatives w.r.t. raw local offsets; z=tanh(raw). Diagnostics only."""
    d=z/math.sqrt(3)
    factor=(2*weight/(len(z)*math.sqrt(3)))*(1-z*z)
    a=factor*d
    kd=torch.einsum("nij,nj->ni",kd_matrix,d)
    # Subtract operators before projection: projected differences can round
    # to zero even when the FP32 operator contrast is representable.
    mapped_dx=torch.einsum("nij,nj->ni",kd_matrix-kx_matrix,d)
    da=-factor*kd
    dx=-factor*mapped_dx
    actual=factor*actual_increment
    # Exact nonzero means numerical trigger, not a scientific threshold.
    def nz(v): return int(torch.any(v!=0,dim=1).sum())
    denom=float(a.norm())
    return dict(slots=len(z),active_d_minus_a_rows=nz(da),zero_d_minus_a_rows=len(z)-nz(da),
        zero_baseline_rows=len(z)-nz(a),baseline_grad_norm=denom,d_minus_a_grad_norm=float(da.norm()),
        d_minus_a_relative=(float(da.norm())/denom if denom else None),
        mapped_d_minus_x_norm=float(mapped_dx.norm()),mapped_d_minus_x_rows=nz(mapped_dx),
        d_minus_x_grad_norm=float(dx.norm()),d_minus_x_active_grad_rows=nz(dx),
        d_minus_x_zero_grad_rows=len(z)-nz(dx),arm_minus_a_grad_norm=float(actual.norm()),
        arm_minus_a_active_rows=nz(actual))


def local_terms(raw, terms, group, k, b, gate, transform, local_weight, add_weight):
    """Keep the native term object intact for exact off/A/U recovery, including gradients."""
    if group not in GROUPS or "position/local" not in terms or "position/binding_add" in terms:
        raise ValueError("Invalid group or unexpected base regularizer contract")
    if group in ("A","U"):
        return terms
    if not (math.isfinite(local_weight) and local_weight>=0 and math.isfinite(add_weight) and add_weight>=0):
        raise ValueError("Invalid loss weights")
    terms = dict(terms)
    d = raw.tanh()/math.sqrt(3)
    if group=="Add":
        # u/R = T d; never double the adaptive local penalty. Add is intentional.
        td = torch.einsum("nij,nj->ni",transform,d)
        remain = td-torch.einsum("nij,nj->ni",b,td)
        terms["position/binding_add"] = add_weight*(gate*(td*remain).sum(1)).mean()
    else:
        if local_weight==0 or not torch.any(k):
            return terms
        kd = torch.einsum("nij,nj->ni", k,d)
        # Use exactly the baseline arithmetic for inactive rows.
        terms["position/local"] = local_weight*(d.square().sum(1)-(d*kd).sum(1)).mean()
    return terms

