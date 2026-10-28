import json
from pathlib import Path

import torch

from DualRep.core.types import JointFrame, SkinSeeds
from DualRep.joints.sequence import JointSequence
from DualRep.utils.config import load_config
from DualRep.utils.io import atomic_json, atomic_torch, file_hash


def tiny_config():
    return load_config(overrides=dict(data=dict(frame_st=0, frame_ed=3, fps=10.0),
        joints=dict(graph_k=3), skins=dict(budget=12, sh_degree=1, position=dict(k=2, candidate_limit=8)),
        train=dict(device="cpu", iterations=4, warmup_steps=1), memory=dict(query_chunk=2)))


def joint_frame(xyz, rotations=None):
    xyz = torch.as_tensor(xyz, dtype=torch.float32).detach().cpu().clone()
    n = len(xyz)
    rotations = torch.tensor([[1., 0, 0, 0]]*n) if rotations is None else rotations.clone().detach().cpu()
    return JointFrame(xyz, rotations, torch.full((n, 3), -2.0), torch.zeros(n, 1),
                      torch.arange(n*12, dtype=torch.float32).reshape(n, 4, 3)/100,
                      torch.arange(n)).validate()


def archive(directory, frames=None, cache=2, graph_k=3):
    directory = Path(directory)
    if frames is None:
        original = torch.tensor([[0., 0, 0], [1., 0, 0], [0., 1, 0], [1., 1, 0]])
        frames = {f: joint_frame(original+torch.tensor([f*0.1, 0, 0])) for f in range(3)}
    records = []
    for f, value in frames.items():
        path = directory/"frames"/f"frame_{f}.pt"
        atomic_torch(path, value.state())
        records.append(dict(frame=f, time=(f-min(frames))/10, file=f"frames/frame_{f}.pt", sha256=file_hash(path)))
    atomic_json(directory/"index.json", dict(format="DualRep-joints", version=1, fps=10.0,
        joint_count=len(next(iter(frames.values())).xyz), graph_k=graph_k, frames=records))
    return JointSequence(directory, cache_frames=cache)


def explicit_seeds(xyz, owners=None, refs=None):
    xyz = torch.tensor(xyz, dtype=torch.float32)
    n = len(xyz)
    return SkinSeeds(xyz, torch.tensor([[1., 0, 0, 0]]*n), torch.full((n, 3), -2.0),
                     torch.zeros(n, 1), torch.zeros(n, 4, 3), torch.zeros(n, 1), torch.ones(n, 1),
                     dict(owners=torch.tensor(owners if owners is not None else [0]*n, dtype=torch.long),
                          ref_frames=torch.tensor(refs if refs is not None else [0]*n, dtype=torch.long)))
