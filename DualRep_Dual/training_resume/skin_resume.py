"""Skins model reconstruction and complete stage2 training recovery."""
from dataclasses import dataclass

import torch

from DualRep_Dual.training_resume.base import TrainingResume
from DualRep_Dual.training_resume.dispatch import SKIN_FORMAT, read_resume
from DualRep_Dual.training_resume.state_utils import capture_rng, cpu_state
from DualRep_Dual.utils.config import load_config
from DualRep_Dual.utils.io import object_hash


@dataclass
class SkinCaptureContext:
    model: object
    joint_trajectory: object
    config: object
    step: int = 0
    optimizer: object = None
    scheduler: object = None


@dataclass
class SkinLoadContext:
    joint_trajectory: object
    expected_config: object = None
    require_training: bool = False


@dataclass
class SkinRestoreContext:
    config: object
    optimizer: object
    scheduler: object


def training_signature(config):
    return signature_from_state(config.state())


def signature_from_state(raw):
    # Preserve foreign path text for evaluation of verified imported checkpoints.
    import copy
    state = copy.deepcopy(raw)
    training = {k: v for k, v in state["train"].items() if k not in ("device", "log_every", "checkpoint_every")}
    # Legacy signatures predate V3; preserve exact verification of historical data.
    if not training.get("v3_protocol") and state["skins"].get("active_sh_cap") is None:
        training.pop("v3_protocol", None)
        state["skins"].pop("active_sh_cap", None)
    return object_hash(dict(data=state["data"], skins=state["skins"], train=training))


class SkinTrainingResume(TrainingResume):
    stage = "stage2"
    checkpoint_format = SKIN_FORMAT

    def capture_state(self, context: SkinCaptureContext):
        model = context.model
        return dict(
            format=self.checkpoint_format,
            version=1,
            **(dict(v3_basis_digest=model.position.basis_digest, v3_warmup_sha256=getattr(model, 'v3_warmup_sha256', None)) if context.config.train.v3_protocol else {}),
            step=int(context.step),
            config=context.config.state(),
            training_signature=training_signature(context.config),
            source_index_hash=context.joint_trajectory.index_hash,
            appearance=cpu_state(model.appearance.state_dict()),
            position=dict(
                strategy_id=model.position.strategy_id,
                schema_version=model.position.schema_version,
                construction=cpu_state(model.position.construction_state()),
                state=cpu_state(model.position.state_dict())
            ),
            optimizer=cpu_state(context.optimizer.state_dict()) if context.optimizer is not None else None,
            scheduler=cpu_state(context.scheduler.state_dict()) if context.scheduler is not None else None,
            rng=cpu_state(capture_rng())
        )

    def validate_state(self, payload, context: SkinLoadContext):
        self.validate_header(payload)
        required = {"source_index_hash", "config", "training_signature", "position", "appearance", "step"}
        if not required <= payload.keys():
            raise ValueError("Incomplete skins model checkpoint")
        if payload["source_index_hash"] != context.joint_trajectory.index_hash:
            raise ValueError("Checkpoint belongs to a different joints archive")
        if context.expected_config is not None and training_signature(context.expected_config) != payload["training_signature"]:
            raise ValueError("Resume configuration differs from the saved algorithm/data/schedule")
        if payload['config']['train'].get('v3_protocol') and (payload['config']['skins'].get('active_sh_cap') is None or 'v3_basis_digest' not in payload):
            raise ValueError('Incomplete V3 SH/basis provenance')
        if signature_from_state(payload['config']) != payload['training_signature']:
            raise ValueError('Saved configuration signature mismatch')
        if context.require_training:
            if any(payload.get(name) is None for name in ("optimizer", "scheduler", "rng")):
                raise ValueError("Checkpoint does not contain resumable optimizer/scheduler/RNG state")
            config = context.expected_config or load_config(overrides=payload["config"])
            if type(payload["step"]) is not int or not 0 <= payload["step"] <= config.train.iterations:
                raise ValueError("Checkpoint iteration is outside the configured schedule")

    def load_model(self, path, joint_trajectory, device="cpu", expected_config=None):
        """Reconstruct a model for evaluation without restoring optimizer or RNG."""
        return self._load(path, joint_trajectory, device, expected_config, require_training=False)

    def load_training_model(self, path, joint_trajectory, device, expected_config):
        """Validate complete recovery state before constructing trainable parameters."""
        return self._load(path, joint_trajectory, device, expected_config, require_training=True)

    def _load(self, path, joint_trajectory, device, expected_config, require_training):
        _, payload = read_resume(path)
        self.validate_state(payload, SkinLoadContext(joint_trajectory, expected_config, require_training))
        config = load_config(overrides=payload["config"])

        # Import model dependencies only after a stage2 checkpoint has been selected.
        from DualRep_Dual.skins.positions.factory import create_position
        from DualRep_Dual.skins.temporal import SkinSystem, TemporalAppearance

        position = payload["position"]
        spatial = create_position(
            position["strategy_id"], joint_trajectory, config.skins, config.memory,
            construction=position["construction"]
        )
        if spatial.schema_version != position["schema_version"]:
            raise ValueError("Position strategy schema is incompatible; use an explicit converter")
        if config.train.v3_protocol and spatial.basis_digest != payload['v3_basis_digest']:
            raise ValueError('Temporal basis digest mismatch')
        spatial.load_state_dict(position["state"], strict=True)

        # Preserve the original tensor layout and model construction order.
        state = payload["appearance"]
        appearance = TemporalAppearance(
            torch.cat((state["sh_dc"], state["sh_rest"]), dim=1),
            state["opacity"], state["times"], config.skins, joint_trajectory.max_time
        )
        appearance.load_state_dict(state, strict=True)
        model = SkinSystem(spatial, appearance).to(device)
        model.v3_warmup_sha256 = payload.get('v3_warmup_sha256')
        return model, config, payload

    def restore_state(self, payload, context: SkinRestoreContext):
        self.validate_header(payload)
        if any(payload.get(name) is None for name in ("optimizer", "scheduler", "rng")):
            raise ValueError("Checkpoint does not contain resumable optimizer/scheduler/RNG state")
        if type(payload["step"]) is not int or not 0 <= payload["step"] <= context.config.train.iterations:
            raise ValueError("Checkpoint iteration is outside the configured schedule")
        context.optimizer.load_state_dict(payload["optimizer"])
        context.scheduler.load_state_dict(payload["scheduler"])
        # The trainer restores RNG after optional metric construction, not here.
        return payload["step"]
