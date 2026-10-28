# Device-neutral quaternion math, frozen rotation projection, and covariance.

"""Device-neutral quaternion math; original baseline helpers allocate CUDA tensors."""
import math

import torch


def quaternion_matrix(q):
    q = torch.nn.functional.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
    ), -1).reshape(*q.shape[:-1], 3, 3)


def quaternion_product(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw
    ), -1)


def rotation_vector_quaternion(vector):
    angle = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    return torch.cat((torch.cos(angle / 2), 0.5 * torch.sinc(angle / (2 * math.pi)) * vector), -1)


@torch.no_grad()
def project_rotations(matrices):
    """Project frozen blended matrices to SO(3); SVD is never differentiated."""
    u, _, vh = torch.linalg.svd(matrices)

    # Correct reflections so projected rotations have positive determinants.
    correction = torch.ones((*matrices.shape[:-2], 3), dtype=matrices.dtype, device=matrices.device)
    correction[..., -1] = torch.linalg.det(u @ vh)
    return (u * correction.unsqueeze(-2)) @ vh


@torch.no_grad()
def matrix_quaternion(matrix):
    from scipy.spatial.transform import Rotation

    # Convert SciPy xyzw quaternions to the project's wxyz convention.
    xyzw = Rotation.from_matrix(matrix.detach().cpu().numpy()).as_quat()
    return torch.from_numpy(xyzw[..., [3, 0, 1, 2]].copy()).to(matrix)


def packed_covariance(scales, rotations, modifier=1.0):
    r = quaternion_matrix(rotations)
    l = r * (scales * modifier).unsqueeze(-2)

    # Pack the symmetric covariance in renderer order while preserving gradients.
    c = l @ l.transpose(-1, -2)
    return torch.stack((
        c[..., 0, 0], c[..., 0, 1], c[..., 0, 2],
        c[..., 1, 1], c[..., 1, 2], c[..., 2, 2]
    ), -1)
