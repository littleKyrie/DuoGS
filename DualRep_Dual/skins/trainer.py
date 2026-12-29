# Train skins from sampled frames and views, with full-state checkpoints.

import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from DualRep_Dual.skins.initialization import initialize_skins
from DualRep_Dual.skins.positions.factory import create_position
from DualRep_Dual.skins.temporal import SkinSystem, TemporalAppearance
from DualRep_Dual.skins.joint_input import validate_joint_input
from DualRep_Dual.training_resume.skin_resume import SkinCaptureContext, SkinRestoreContext, SkinTrainingResume
from DualRep_Dual.training_resume.state_utils import restore_rng
from DualRep_Dual.utils.data import StreamingDataset


def seed_rng(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_system(config, joint_trajectory):
    # Initialize the skins position parameters from the frozen joints based on the skin configuration.
    count = config.skins.position.get("background_slots", 0)
    if count:
        from dataclasses import replace
        from DualRep_Dual.v3.static_split import append_background
        dynamic = replace(config.skins, budget=config.skins.budget - count)
        seeds = initialize_skins(joint_trajectory, dynamic, config.train.seed)
        seeds = append_background(seeds, joint_trajectory, count, config.train.seed)
    else:
        seeds = initialize_skins(joint_trajectory, config.skins, config.train.seed)
    
    # Create the position strategy between skin and its owner joint.
    # Build the corresponding learnable spatial parameters of the strategy.
    position = create_position(
        config.skins.strategy, joint_trajectory, config.skins, config.memory,
        seeds=seeds
    )

    # Register the learnable temporal appearance parameters.
    appearance = TemporalAppearance(
        seeds.features, seeds.opacity_logits, seeds.times,
        config.skins, joint_trajectory.max_time
    )
    
    return SkinSystem(position, appearance)


def make_optimizers(model, config):
    groups = model.position.optimizer_groups()
    for name, parameter in model.appearance.named_parameters():
        if parameter.requires_grad and parameter.numel():
            groups.append(dict(params=[parameter], lr=config.train.lrs[name], name="appearance." + name))

    # Decay spatial group rates while keeping appearance and time rates fixed.
    optimizer = torch.optim.Adam(groups, eps=1e-15)
    schedules = [
        (lambda step: math.exp(
            math.log(config.train.final_lr_ratio) * min(step / config.train.iterations, 1)
        ))
        if g["name"].startswith("position.") else (lambda step: 1.0)
        for g in groups
    ]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedules)
    return optimizer, scheduler


def reconstruction_losses(prediction, target, config, perceptual=None):
    from utils.loss_utils import l1_loss, fast_ssim
    weights = config.train.losses
    zero = prediction.new_zeros(())
    terms = {
        "l1": l1_loss(prediction, target) if weights["l1"] else zero,
        "ssim": 1 - fast_ssim(prediction, target) if weights["ssim"] else zero
    }

    # Enable the optional perceptual term only when requested.
    if weights["perceptual"]:
        if perceptual is None:
            raise ValueError("Perceptual loss requested without a metric")
        terms["perceptual"] = perceptual(
            prediction.clamp(0, 1).unsqueeze(0) * 2 - 1,
            target.unsqueeze(0) * 2 - 1
        ).mean()
    return terms


def regularization_losses(model, state, time, neighbor_state=None):
    terms = model.position.regularizers(state.frame) if getattr(model.position, 'basis_digest', None) else model.position.regularizers()

    # Merge common and strategy losses; detach time weights in the opacity penalty.
    terms["opacity"] = (model.appearance.opacity.sigmoid() * model.appearance.temporal_opacity(time).detach()).mean()
    terms["scale"] = state.scales.mean()
    terms["gate"] = (1 - model.appearance.gate()).mean() if model.appearance.gates.requires_grad else state.xyz.new_zeros(())
    terms.update(model.position.temporal_regularizers(state, neighbor_state))
    return terms


def weighted_loss(terms, config):
    return sum(
        value if name.startswith("position/") else config.train.losses[name] * value
        for name, value in terms.items()
    )


def train_skins(config, joint_trajectory, run, resume_checkpoint=None, *, record_vram=False, stop_at=None, on_replay_restore=None, on_replay_pause=None):
    """Real training entry point. Logic checks never call this function."""
    if stop_at is not None and not 0 < stop_at <= config.train.iterations:
        raise ValueError('Invalid stop step for frozen training schedule')
    device = torch.device(config.train.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("DuoGS rasterization requires a CUDA training environment")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)

    # Load the CUDA renderer only after validating the device.
    from gaussian_renderer import render
    output = Path(run) / "stage2"
    if not resume_checkpoint and output.exists() and any(output.iterdir()):
        raise FileExistsError("Existing skins output: use --resume or a new run")

    # Verify frozen trajectories and images before creating or restoring the model.
    validate_joint_input(joint_trajectory, config.data)
    recovery = SkinTrainingResume()
    dataset = StreamingDataset(config.data, config.memory.image_cache_views)
    dataset.validate_images()
    
    # Seed RNG(Random Number Generator) for reproducibility and build the model, optimizer, and scheduler.
    seed_rng(config.train.seed)
    start = 0
    
    # Build the skin model(seeds).
    if resume_checkpoint:
        model, _, payload = recovery.load_training_model(resume_checkpoint, joint_trajectory, device, config)
    else:
        model = build_system(config, joint_trajectory).to(device)

    # Rebuild parameter groups before restoring optimizer and scheduler states.
    optimizer, scheduler = make_optimizers(model, config)
    if resume_checkpoint:
        start = recovery.restore_state(payload, SkinRestoreContext(config, optimizer, scheduler))
    output.mkdir(parents=True, exist_ok=True)
    if resume_checkpoint and config.train.v3_protocol:
        from DualRep_Dual.v3.recovery import recover_log,repair_endpoints
        repair_endpoints(output/'checkpoints',start)
        recover_log(output,start)
    perceptual = None
    if config.train.losses["perceptual"]:
        import lpips
        perceptual = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    if resume_checkpoint:
        # Optional metric construction can consume RNG; restore only after all setup.
        restore_rng(payload["rng"])
        if on_replay_restore is not None:
            on_replay_restore(payload, recovery.capture_state(SkinCaptureContext(
                model,joint_trajectory,config,start,optimizer,scheduler)))
        del payload
    if not resume_checkpoint:
        recovery.save(output / "init_skins.pt", SkinCaptureContext(
            model, joint_trajectory, config, optimizer=optimizer, scheduler=scheduler))

    background = torch.tensor([float(config.data.white_background)] * 3, dtype=torch.float32, device=device)
    # Config parameters for the rasterization pipeline.
    pipe = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False, separate_sh=True, debug=False)
    if record_vram:
        torch.cuda.reset_peak_memory_stats(device)
    
    # Training loop
    import time as wall_time
    last_clock = wall_time.perf_counter()
    with (output / "train_log.jsonl").open("a", encoding="utf-8") as log:
        for iteration in range(start + 1, (stop_at or config.train.iterations) + 1):
            frame = random.choice(joint_trajectory.frames)
            name = random.choice(dataset.train_names)
            camera, target = dataset.camera(frame, name, device)
            
            # Evaluate current skins state
            view, state = model.at(
                frame, joint_trajectory,
                sh_degree=min((iteration - 1) // 1000, config.skins.sh_degree)
            )
            rendered = render(camera, view, pipe, background)

            # Compute image supervision, then add adjacent-frame correction penalties.
            terms = reconstruction_losses(rendered["render"], target, config, perceptual)
            neighbor = None
            if model.position.needs_neighbor and len(joint_trajectory.frames) > 1:
                index = joint_trajectory.frames.index(frame)
                other = joint_trajectory.frames[index - 1 if index else 1]
                neighbor = model.position.evaluate(other)
            terms.update(regularization_losses(model, state, joint_trajectory.time(frame), neighbor))
            loss = weighted_loss(terms, config)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite skins loss at iteration " + str(iteration))

            # During warmup, skip spatial updates while optimizing appearance and time.
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if iteration <= config.train.warmup_steps:
                for parameter in model.position.parameters():
                    parameter.grad = None
            optimizer.step()
            scheduler.step()
            model.appearance.project_parameters()

            # Log progress
            if iteration % config.train.log_every == 0 or iteration == 1 or (
                record_vram and iteration == config.train.iterations
            ):
                record = dict(
                    step=iteration,
                    frame=frame,
                    camera=name,
                    loss=float(loss.detach()),
                    terms={k: float(v.detach()) for k, v in terms.items()}
                )
                if hasattr(model.position, "background_mask"):
                    record.update(background_slots=model.position.background_count, split_sha256=model.position.basis_digest)
                if config.train.v3_protocol and record_vram:
                    torch.cuda.synchronize(device)
                    clock = wall_time.perf_counter()
                    record["wall_seconds"] = clock - last_clock
                    last_clock = clock
                if record_vram:
                    record.update(
                        cuda_peak_allocated=torch.cuda.max_memory_allocated(device),
                        cuda_peak_reserved=torch.cuda.max_memory_reserved(device)
                    )
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                print(f"DualRep_Dual step={iteration} frame={frame} loss={record['loss']:.6f}", flush=True)
            del camera, target, rendered, view, state, neighbor, terms, loss

            # Verify trajectory provenance before saving the complete training state.
            if iteration % config.train.checkpoint_every == 0 or iteration in (stop_at, config.train.iterations):
                joint_trajectory.verify_integrity()
                capture = SkinCaptureContext(model, joint_trajectory, config, iteration, optimizer, scheduler)
                directory = output / "checkpoints"
                if config.train.v3_protocol:
                    from DualRep_Dual.v3.recovery import save_boundary
                    save_boundary(directory,recovery,capture,permanent=iteration in (500,15000,30000))
                    # Explicit diagnostic-only handshake at a committed boundary for forced process termination.
                    import os
                    if os.environ.get('DUALREP_V3_DIAGNOSTIC_PAUSE')==str(iteration):
                        import tempfile
                        if Path(tempfile.gettempdir()).resolve() not in Path(run).resolve().parents:
                            raise RuntimeError('Diagnostic pause requires a temporary run')
                        from DualRep_Dual.utils.io import atomic_json,file_hash
                        if on_replay_pause is not None:on_replay_pause(directory/'latest_resume.pt')
                        atomic_json(output/'diagnostic_paused.json',dict(step=iteration,sha256=file_hash(directory/'latest_resume.pt')))
                        while True:wall_time.sleep(.1)
                else:
                    recovery.save(directory / f"step_{iteration:06d}.pt", capture)
    joint_trajectory.verify_integrity()
    if config.train.v3_protocol:
        return output / 'checkpoints' / 'latest_resume.pt'
    return output / "checkpoints" / f"step_{config.train.iterations:06d}.pt"
