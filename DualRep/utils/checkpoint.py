# Save and restore skins, strategy construction state, optimizers, and RNG state.

import random

import numpy as np
import torch

from DualRep.skins.positions.factory import create_position
from DualRep.skins.temporal import SkinSystem, TemporalAppearance
from DualRep.utils.config import load_config
from DualRep.utils.io import atomic_torch, object_hash


def cpu_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_state(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_state(v) for v in value)
    return value


def capture_rng():
    state = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(state[0], state[1].tolist(), *state[2:]),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    )


def restore_rng(state):
    random.setstate(state["python"])
    name, keys, pos, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, gaussian, cached))
    torch.set_rng_state(state["torch"].cpu())

    # Exact CUDA RNG restoration requires the original visible-device layout.
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Exact resume requires the original CUDA RNG device layout")
        torch.cuda.set_rng_state_all(state["cuda"])


def training_signature(config):
    state = config.state()

    # Exclude device and logging frequencies from the algorithm signature.
    training = {k: v for k, v in state["train"].items() if k not in ("device", "log_every", "checkpoint_every")}
    return object_hash(dict(data=state["data"], skins=state["skins"], train=training))


def save_checkpoint(path, model, sequence, config, step=0, optimizer=None, scheduler=None):
    atomic_torch(path, dict(
        format="DualRep-skins",
        version=1,
        step=int(step),
        config=config.state(),
        training_signature=training_signature(config),
        source_index_hash=sequence.index_hash,
        appearance=cpu_state(model.appearance.state_dict()),
        position=dict(
            strategy_id=model.position.strategy_id,
            schema_version=model.position.schema_version,
            construction=cpu_state(model.position.construction_state()),
            state=cpu_state(model.position.state_dict())
        ),
        optimizer=cpu_state(optimizer.state_dict()) if optimizer is not None else None,
        scheduler=cpu_state(scheduler.state_dict()) if scheduler is not None else None,
        rng=cpu_state(capture_rng())
    ))


def load_checkpoint(path, sequence, device="cpu", expected_config=None):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "DualRep-skins" or payload.get("version") != 1:
        raise ValueError("Unsupported skins checkpoint schema")
    if payload["source_index_hash"] != sequence.index_hash:
        raise ValueError("Checkpoint belongs to a different joints archive")

    # Validate source identity and training settings before reconstructing parameters.
    config = load_config(overrides=payload["config"])
    if expected_config is not None and training_signature(expected_config) != payload["training_signature"]:
        raise ValueError("Resume configuration differs from the saved algorithm/data/schedule")

    # Rebuild the position strategy before strictly loading its learned state.
    position = payload["position"]
    spatial = create_position(
        position["strategy_id"], sequence, config.skins, config.memory,
        construction=position["construction"]
    )
    if spatial.schema_version != position["schema_version"]:
        raise ValueError("Position strategy schema is incompatible; use an explicit converter")
    spatial.load_state_dict(position["state"], strict=True)

    # Recover appearance shapes from tensors, then load the full SH and time state.
    state = payload["appearance"]
    appearance = TemporalAppearance(
        torch.cat((state["sh_dc"], state["sh_rest"]), dim=1),
        state["opacity"], state["times"], config.skins, sequence.max_time
    )
    appearance.load_state_dict(state, strict=True)
    return SkinSystem(spatial, appearance).to(device), config, payload
