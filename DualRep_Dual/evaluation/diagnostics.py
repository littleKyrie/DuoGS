# Inspect temporal opacity, widths, and gates as internal model diagnostics.

import torch


@torch.no_grad()
def time_diagnostics(model, time, threshold=0.005):
    alpha = model.appearance.opacity_at(time)
    sigma = model.appearance.sigma()

    # These statistics do not measure visibility or accumulated rendering contribution.
    return dict(
        allocated_count=len(alpha),
        temporal_alpha_active_count=int((alpha > threshold).sum()),
        temporal_alpha_mean=float(alpha.mean()),
        temporal_alpha_threshold=threshold,
        sigma_min=float(sigma.min()),
        sigma_mean=float(sigma.mean()),
        sigma_max=float(sigma.max()),
        gate_mean=float(model.appearance.gate().mean()),
        note="Temporal alpha is not visibility or accumulated rendering contribution"
    )
