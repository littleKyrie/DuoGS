# Atomic saves, provenance hashes, COLMAP parsing, and PLY conversion.

import hashlib
import importlib.util
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Write a sibling temporary file before atomically replacing the destination.
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8"
    )
    tmp.replace(path)


def atomic_torch(path, data):
    import torch

    # Use the same commit boundary for checkpoint files.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def object_hash(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load_colmap_parser():
    """Reuse the pure parser without importing scene.__init__ and CUDA GaussianModel."""
    name = "_dualrep_dual_colmap_parser"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scene" / "colmap_loader.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def read_gaussian_ply(path):
    import numpy as np
    import torch
    from plyfile import PlyData
    from DualRep_Dual.core.types import JointFrame

    # Read the 3DGS PLY attributes and sort numbered suffixes numerically.
    vertices = PlyData.read(str(path))["vertex"]
    names = vertices.data.dtype.names

    def columns(prefix, expected=None):
        selected = sorted((n for n in names if n.startswith(prefix)), key=lambda n: int(n[len(prefix):]))
        if expected is not None and len(selected) != expected:
            raise ValueError("Invalid PLY attributes for " + prefix + ": " + str(path))
        return np.stack([vertices[n] for n in selected], -1).astype("float32") if selected else np.empty((len(vertices), 0), "float32")

    # Convert SH channel layout to [N, SH, RGB] without changing row identities.
    xyz = np.stack([vertices[n] for n in ("x", "y", "z")], -1).astype("float32")
    dc, rest = columns("f_dc_", 3), columns("f_rest_")
    if rest.shape[1] % 3:
        raise ValueError("PLY SH layout is invalid")
    features = np.concatenate(
        (dc.reshape(-1, 3, 1), rest.reshape(len(xyz), 3, -1)), -1
    ).transpose(0, 2, 1).copy()

    # Validate and normalize quaternions for frozen CPU archive tensors.
    q = torch.from_numpy(columns("rot_", 4))
    if (q.norm(dim=-1) < 1e-8).any():
        raise ValueError("PLY contains zero quaternions")
    return JointFrame(
        torch.from_numpy(xyz),
        torch.nn.functional.normalize(q, dim=-1),
        torch.from_numpy(columns("scale_", 3)),
        torch.from_numpy(np.asarray(vertices["opacity"]).astype("float32").copy()).reshape(-1, 1),
        torch.from_numpy(features),
        torch.arange(len(xyz))
    ).validate()


def write_gaussian_ply(path, xyz, rotations, log_scales, opacity_logits, features):
    import numpy as np
    from plyfile import PlyData, PlyElement

    # Use the original 3DGS SH flattening order for renderer/viewer compatibility.
    arrays = [v.detach().cpu().numpy() for v in (xyz, rotations, log_scales, opacity_logits, features)]
    xyz, q, scales, opacity, sh = arrays
    dc = sh[:, :1].transpose(0, 2, 1).reshape(len(xyz), -1)
    rest = sh[:, 1:].transpose(0, 2, 1).reshape(len(xyz), -1)
    names = ["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)]
    names += [f"f_rest_{i}" for i in range(rest.shape[1])] + ["opacity"]
    names += [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]

    # Assemble vertex attributes without reordering Gaussians.
    data = np.empty(len(xyz), dtype=[(n, "f4") for n in names])
    values = np.concatenate((xyz, np.zeros_like(xyz), dc, rest, opacity, scales, q), -1)
    for index, name in enumerate(names):
        data[name] = values[:, index]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(data, "vertex")]).write(str(path))


def write_point_ply(path, xyz, rgb):
    import numpy as np
    from plyfile import PlyData, PlyElement

    # Write positions, zero normals, and RGB for first-frame point initialization.
    data = np.empty(
        len(xyz),
        dtype=[(n, "f4") for n in ("x", "y", "z", "nx", "ny", "nz")]
        + [(n, "u1") for n in ("red", "green", "blue")]
    )
    for i, name in enumerate(("x", "y", "z")):
        data[name] = xyz[:, i]
    for name in ("nx", "ny", "nz"):
        data[name] = 0
    for i, name in enumerate(("red", "green", "blue")):
        data[name] = np.clip(rgb[:, i], 0, 255).astype("uint8")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(data, "vertex")]).write(str(path))
