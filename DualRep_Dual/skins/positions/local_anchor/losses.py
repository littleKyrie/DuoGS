# Local correction penalties; the position strategy applies their weights.

import torch


def local_regularizers(offset, scale_delta, rotation_delta):
    return {"local": offset.square().sum(-1).mean(),
            "shape": scale_delta.square().mean() + rotation_delta.square().sum(-1).mean()}
