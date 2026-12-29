"""Offline RoMa inference. The dense path needs no FTGS++ imports."""
import argparse
import hashlib
import json
import socket
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Fixed before scene evaluation: optical-domain confidence and forward/back round trip,
# not held-camera reprojection, choose reliable correspondence tracks.
GRID_STRIDE = 3
CONF_MIN = 0.5
CYCLE_MAX_PX = 2.0


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load_engine(repo, directory, model):
    def offline(*a, **kw):
        raise RuntimeError("Only supplied local checkpoints are permitted")
    socket.socket.connect=offline
    torch.hub.download_url_to_file=offline
    if repo is not None:
        sys.path.insert(0,str(repo.resolve()))
    import romatch
    files = [directory/("roma_"+model+".pth"), directory/"dinov2_vitl14_pretrain.pth"]
    for f in files:
        if not f.is_file():raise FileNotFoundError(f)
    torch.manual_seed(17); np.random.seed(17)
    # Explicit weights go through the official RoMa factory; no global hub/cache writes.
    factory={"indoor":romatch.roma_indoor,"outdoor":romatch.roma_outdoor}[model]
    raw=factory("cuda",weights=torch.load(files[0],map_location="cpu",weights_only=True),
                dinov2_weights=torch.load(files[1],map_location="cpu",weights_only=True),
                upsample_preds=True,symmetric=True)
    raw.sample_mode="threshold"
    return raw.eval(), {f.name:digest(f) for f in files}


def dense_direction(grid, field, reverse, conf, revconf, a, b):
    from torch.nn.functional import grid_sample
    grid=grid[::GRID_STRIDE,::GRID_STRIDE].float()
    uv=field[::GRID_STRIDE,::GRID_STRIDE].float()
    qry=uv.unsqueeze(0)
    def sample(im):
        return grid_sample(im.permute(2,0,1)[None].float(),qry,mode="bilinear",
                           padding_mode="zeros",align_corners=False)[0].permute(1,2,0)
    back=sample(reverse); backc=sample(revconf[...,None])[...,0]
    da=grid.new_tensor(a.size)*0.5;db=grid.new_tensor(b.size)*0.5
    cycle=((back-grid)*da).norm(dim=-1)
    mask=((grid.abs()<1).all(-1)&(uv.abs()<1).all(-1)&torch.isfinite(back).all(-1)&
          (conf[::GRID_STRIDE,::GRID_STRIDE]>=CONF_MIN)&(backc>=CONF_MIN)&(cycle<=CYCLE_MAX_PX))
    # Common rectangular pixel-centre lattice; row index is the pivot identifier.
    return ((grid+1)*da).reshape(-1,2).cpu().numpy(),((uv+1)*db).reshape(-1,2).cpu().numpy(),mask.reshape(-1).cpu().numpy()


def main():
    spec=json.loads(Path(sys.argv[1]).read_text("utf8"))
    repo = Path(spec["repo"]) if spec["repo"] else None
    out = Path(spec["out"])
    if repo is None:
        sys.path.insert(0, spec["modules"])
    elif Path(sys.prefix).resolve() != (repo/".venv").resolve():
        raise RuntimeError("Expected the selected FTGS++ virtual environment")
    engine,weights=load_engine(repo,Path(spec["checkpoints_dir"]),spec["model"])
    if not spec["dense"]:
        from ftgspp.init.matcher import RoMaV1Matcher
        wrapper = RoMaV1Matcher.__new__(RoMaV1Matcher)
        wrapper._model = engine
    with torch.inference_mode():
        for i,(fa,fb) in enumerate(spec["pairs"]):
            with Image.open(fa) as a0,Image.open(fb) as b0:
                a,b=a0.convert("RGB"),b0.convert("RGB")
                if spec["dense"]:
                    warp,conf=engine.match(a,b)
                    if warp.ndim==4 and conf.ndim==3 and warp.shape[0]==conf.shape[0]==1:
                        warp,conf=warp[0],conf[0]
                    if warp.ndim!=3 or warp.shape[-1]!=4 or warp.shape[1]%2!=0 or warp.shape[:2]!=conf.shape:raise ValueError(f"Expected symmetric H x 2W warp; got {tuple(warp.shape)}, {tuple(conf.shape)}")
                    w=warp.shape[1]//2
                    f,r=warp[:,:w],warp[:,w:];fc,rc=conf[:,:w],conf[:,w:]
                    for key,(g,u,v,c,d,im1,im2) in enumerate(((f[...,:2],f[...,2:],r[...,:2],fc,rc,a,b),(r[...,2:],r[...,:2],f[...,2:],rc,fc,b,a))):
                        x,y,mask=dense_direction(g,u,v,c,d,im1,im2)
                        np.savez(out/(str(i)+"_"+str(key)+".npz"),src=x,dst=y,valid=mask)
                else:
                    x,y=wrapper.match_points(a,b,32000,background_color=None)
                    np.savez(out/(str(i)+".npz"),src=x.numpy(),dst=y.numpy())
    (out/"worker.json").write_text(json.dumps(dict(executable=sys.executable,model=spec["model"],
      weights=weights,seed=17,symmetric=True,upsample_preds=True,dense=spec["dense"],
      grid_stride=GRID_STRIDE,certainty_min=CONF_MIN,cycle_max_px=CYCLE_MAX_PX)),encoding="utf8")


if __name__=="__main__":main()
