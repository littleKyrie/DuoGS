"""Audit an already prepared development cube using training calibration and PLY only.

The 16x16 grid describes its projected image footprint, not surface coverage.
No evaluator or GT paths are consumed; no hyperparameters are selected here.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
from plyfile import PlyData

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from DualRep_Dual.v2.inputs import dump, load, output_path, sha, verify

TRAIN = ["view_0", "view_1", "view_2"]


def geometry(x, rows):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite nonempty [N,3] world points")
    seen = np.zeros(len(x), dtype=np.int32)
    cams = {}
    for row in rows:
        w, h = row["w"], row["h"]
        c2w = np.asarray(row["transform_matrix"], dtype=np.float64)
        cv = np.linalg.inv(c2w @ np.diag([1., -1., -1., 1.]))
        if (not np.allclose(cv[3], [0,0,0,1], atol=1e-8, rtol=0) or
            not np.allclose(cv[:3,:3] @ cv[:3,:3].T, np.eye(3), atol=2e-6, rtol=0) or
            not np.isclose(np.linalg.det(cv[:3,:3]), 1., atol=2e-6, rtol=0)):
            raise ValueError("Improper training camera extrinsic")
        q = x @ cv[:3,:3].T + cv[:3,3]
        positive = q[:,2]>0
        uv = np.zeros((len(x),2))
        uv[positive] = q[positive,:2]/q[positive,2,None]*[row["fl_x"],row["fl_y"]] + [row["cx"],row["cy"]]
        inside = positive & (uv>=0).all(axis=1) & (uv<[w,h]).all(axis=1)
        seen += inside
        tiles = np.floor(16*uv[inside]/[w,h]).astype(int)
        cams[row["file_path"]] = dict(in_front=int(positive.sum()),in_image=int(inside.sum()),
            occupied_16x16_tiles=len(np.unique(tiles,axis=0)),total_tiles=256,
            uv_p05_p50_p95=np.percentile(uv[inside],[5,50,95],axis=0).tolist() if inside.any() else None)
    return dict(xyz_min=x.min(0).tolist(),xyz_max=x.max(0).tolist(),count=len(x),
                cameras=cams,frusta_count_histogram=np.bincount(seen,minlength=len(rows)+1).tolist())


def audit(inputs,out):
    inputs=Path(inputs).resolve(strict=True)
    m=verify(inputs);s=m["spec"]
    if (s["scene"] not in ("90068","90094") or s["train"]!=TRAIN or s["development"]!=["view_3"] or
        s["heldout"]!=[f"view_{i}" for i in range(4,10)] or s["frames"]!=list(range(24)) or
        s["reference_size"]!=[512,512] or s["calibration"]["format"]!="mvkubric" or
        s["initialization"]["kind"]!="random"):
        raise ValueError("Expected this release's two val 24-frame 512px three-camera random-init development recipe")
    out=output_path(out,inputs,m["source"])
    rows=load(inputs/"transforms.json")["frames"]
    data=PlyData.read(str(inputs/"points3d.ply"))["vertex"]
    x=np.column_stack([data[n] for n in ("x","y","z")])
    diag=geometry(x,rows)
    if (diag["count"]!=s["initialization"]["count"] or
        np.abs(x).max() > np.float32(s["initialization"]["extent"]) or
        not all(v["in_image"] for v in diag["cameras"].values())):
        raise ValueError("Incorrect count, initialization bounds, or no projected points in a training camera")
    report=dict(schema="kubric-train-geometry/1",scene=s["scene"],split={k:s[k] for k in ("train","development","heldout")},
                frames=s["frames"],time_basis=s.get("time_basis","physical_seconds_supplied"),
                cadence_value=s["fps"],initialization=s["initialization"],streams=m["streams"],
                normalization=m["normalization"],split_sha256=sha(inputs/"v2_inputs.json"),
                ply_sha256=m["files"]["points3d.ply"],geometry=diag,
                caveat="Only train camera frustum support; this is not a test of occupied ground-truth volume or metric reconstruction.")
    dump(out,report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    print(audit(a.inputs,a.out)["geometry"])
