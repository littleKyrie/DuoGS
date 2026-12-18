"""Stable weights only: never invent a finite edge for an isolated point."""
import numpy as np


def neighborhood(xyz,k=8,scale=.02):
    from sklearn.neighbors import NearestNeighbors
    p=np.asarray(xyz,dtype=np.float64)
    if p.ndim!=2 or p.shape[1]!=3 or not len(p) or not np.isfinite(p).all():
        raise ValueError("Expected finite nonempty N x 3 points")
    if type(k)is not int or k < 1 or not np.isfinite(scale) or scale<=0:
        raise ValueError("Invalid graph parameters")
    width=min(k,len(p)-1)
    if not width:
        return np.empty((1,0),int),np.empty((1,0)),np.empty((1,0))
    d,ids=NearestNeighbors(n_neighbors=width+1,algorithm="kd_tree").fit(p).kneighbors(p)
    # Match V1's exact algorithm and ranking for ordinary rows (including ties).
    neighbors=ids[:,1:].copy();distances=d[:,1:].copy()
    for row in np.flatnonzero(np.any(neighbors==np.arange(len(p))[:,None],axis=1)):
        keep=ids[row]!=row
        neighbors[row]=ids[row,keep][:width]
        distances[row]=d[row,keep][:width]
    if not np.isfinite(distances).all():
        raise ValueError("Nonfinite finite-KNN distance")
    near=distances.min(axis=1,keepdims=True)
    # Subtract squared nearest distance before exponentiation; equal minima get equal weight.
    with np.errstate(over="ignore"):
        delta=((distances-near)/scale)*((distances+near)/scale)
    delta[distances==np.broadcast_to(near,distances.shape)]=0
    a=np.exp(-delta)
    w=a/a.sum(axis=1,keepdims=True)
    if not np.isfinite(w).all():
        raise ArithmeticError("Invalid stabilized graph weights")
    return neighbors,distances,w


def graph_type():
    from utils.graph_utils import node_graph
    import torch

    class SafeGraph(node_graph):
        def graph_init(self,xyz,k=8,load_graph_path=None,filename=None,l=.02):
            if load_graph_path:
                raise ValueError("External graph injection is outside A-safe")
            ids,d,w=neighborhood(xyz.detach().cpu().numpy(),k,l)
            self.indices_=torch.as_tensor(ids,device=xyz.device)
            self.dist_=torch.as_tensor(d,dtype=torch.float32,device=xyz.device)
            raw=torch.exp(-1 * self.dist_ ** 2 / l ** 2)
            sum_raw=raw.sum(dim=1,keepdim=True)
            good=(sum_raw>0)&torch.isfinite(sum_raw)
            # Preserve V1 CUDA FP32 bit patterns wherever normalization was valid.
            self.graph_weights_=torch.where(good,raw/torch.where(good,sum_raw,1),
                torch.as_tensor(w,dtype=torch.float32,device=xyz.device)).unsqueeze(-1)
            self.empty_rows=int(len(xyz) if ids.shape[1]==0 else 0)
            self.v1_underflow=int((~good).sum().item())-self.empty_rows
            if filename:
                self.save_graph_to_file(filename,xyz.detach().cpu().numpy(),self.indices_)
    return SafeGraph
