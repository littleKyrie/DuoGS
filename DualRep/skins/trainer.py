# Train skins from sampled frames and views, with full-state checkpoints.

import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from DualRep.skins.initialization import initialize_skins
from DualRep.skins.positions.factory import create_position
from DualRep.skins.temporal import SkinSystem, TemporalAppearance
from DualRep.utils.checkpoint import load_checkpoint, restore_rng, save_checkpoint
from DualRep.utils.data import StreamingDataset


def seed_rng(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_system(config, sequence):
    seeds = initialize_skins(sequence, config.skins, config.train.seed)
    position = create_position(
        config.skins.strategy, sequence, config.skins, config.memory,
        seeds=seeds
    )

    # Construct spatial and temporal components separately for joint evaluation.
    appearance = TemporalAppearance(
        seeds.features, seeds.opacity_logits, seeds.times,
        config.skins, sequence.max_time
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
    terms = model.position.regularizers()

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


def train_skins(config, sequence, run, resume=None):
    """Real training entry point. Logic checks never call this function."""
    device = torch.device(config.train.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("DuoGS rasterization requires a CUDA training environment")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)

    # Load the CUDA renderer only after validating the device.
    from gaussian_renderer import render
    output = Path(run) / "stage2"
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("Existing skins output: use --resume or a new run")
    if sequence.frames != config.data.frames or not math.isclose(sequence.fps, config.data.fps):
        raise ValueError("Configured frames/fps differ from the joints archive")

    # Verify frozen trajectories and images before creating or restoring the model.
    sequence.verify()
    dataset = StreamingDataset(config.data, config.memory.image_cache_views)
    dataset.validate_images()
    seed_rng(config.train.seed)
    start = 0
    if resume:
        model, _, payload = load_checkpoint(resume, sequence, device, expected_config=config)
        start = payload["step"]
        if payload["optimizer"] is None or payload["scheduler"] is None:
            raise ValueError("Checkpoint does not contain resumable optimizer/scheduler state")
    else:
        model = build_system(config, sequence).to(device)

    # Rebuild parameter groups before restoring Adam and scheduler states.
    optimizer, scheduler = make_optimizers(model, config)
    if resume:
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        if not 0 <= start <= config.train.iterations:
            raise ValueError("Checkpoint iteration is outside the configured schedule")
    output.mkdir(parents=True, exist_ok=True)
    perceptual = None
    if config.train.losses["perceptual"]:
        import lpips
        perceptual = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    if resume:
        # Optional metric construction can consume RNG; restore only after all setup.
        restore_rng(payload["rng"])
        del payload
    if not resume:
        save_checkpoint(
            output / "init_skins.pt", model, sequence, config,
            optimizer=optimizer,
            scheduler=scheduler
        )

    # Keep only the current frame/view data alongside the resident model.
    background = torch.tensor([float(config.data.white_background)] * 3, dtype=torch.float32, device=device)
    pipe = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False, separate_sh=True, debug=False)
    torch.cuda.reset_peak_memory_stats(device)
    with (output / "train_log.jsonl").open("a", encoding="utf-8") as log:
        for iteration in range(start + 1, config.train.iterations + 1):
            frame = random.choice(sequence.frames)
            name = random.choice(dataset.train_names)
            camera, target = dataset.camera(frame, name, device)
            view, state = model.at(
                frame, sequence,
                sh_degree=min((iteration - 1) // 1000, config.skins.sh_degree)
            )
            rendered = render(camera, view, pipe, background)

            # Compute image supervision, then add adjacent-frame correction penalties.
            terms = reconstruction_losses(rendered["render"], target, config, perceptual)
            neighbor = None
            if model.position.needs_neighbor and len(sequence.frames) > 1:
                index = sequence.frames.index(frame)
                other = sequence.frames[index - 1 if index else 1]
                neighbor = model.position.evaluate(other)
            terms.update(regularization_losses(model, state, sequence.time(frame), neighbor))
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
            if iteration % config.train.log_every == 0 or iteration == 1:
                record = dict(
                    step=iteration,
                    frame=frame,
                    camera=name,
                    loss=float(loss.detach()),
                    terms={k: float(v.detach()) for k, v in terms.items()},
                    cuda_peak_allocated=torch.cuda.max_memory_allocated(device),
                    cuda_peak_reserved=torch.cuda.max_memory_reserved(device)
                )
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                print(f"DualRep step={iteration} frame={frame} loss={record['loss']:.6f}", flush=True)
            del camera, target, rendered, view, state, neighbor, terms, loss

            # Verify trajectory provenance before saving the complete training state.
            if iteration % config.train.checkpoint_every == 0 or iteration == config.train.iterations:
                sequence.verify()
                save_checkpoint(
                    output / "checkpoints" / f"step_{iteration:06d}.pt",
                    model, sequence, config,
                    iteration, optimizer, scheduler
                )
    sequence.verify()
    return output / "checkpoints" / f"step_{config.train.iterations:06d}.pt"
