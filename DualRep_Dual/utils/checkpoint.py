"""Compatibility adapters for the former skins checkpoint API; no eager model imports."""
from DualRep_Dual.training_resume.state_utils import capture_rng, cpu_state, restore_rng


def training_signature(config):
    from DualRep_Dual.training_resume.skin_resume import training_signature as signature
    return signature(config)


def save_checkpoint(path, model, sequence, config, step=0, optimizer=None, scheduler=None):
    from DualRep_Dual.training_resume.skin_resume import SkinCaptureContext, SkinTrainingResume
    return SkinTrainingResume().save(path, SkinCaptureContext(model, sequence, config, step, optimizer, scheduler))


def load_checkpoint(path, sequence, device="cpu", expected_config=None):
    from DualRep_Dual.training_resume.skin_resume import SkinTrainingResume
    return SkinTrainingResume().load_model(path, sequence, device, expected_config)
