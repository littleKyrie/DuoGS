# Combine shared SH appearance, temporal opacity, and the position strategy.

import math

import torch
from torch import nn


class TemporalAppearance(nn.Module):
    """FTGS++ time opacity and SH, without owner or joint-specific state."""

    def __init__(self, features, opacity_logits, times, config, max_time):
        super().__init__()
        n = len(features)
        if features.ndim != 3 or features.shape[2] != 3 or times.shape != (n, 1) or opacity_logits.shape != (n, 1):
            raise ValueError("Invalid appearance initialization")

        # Share appearance and time parameters across frames; seed the time centers.
        self.sh_degree = math.isqrt(features.shape[1])-1
        if (self.sh_degree + 1) ** 2 != features.shape[1]:
            raise ValueError("Invalid SH coefficient count")
        self.active_sh_cap = self.sh_degree if config.active_sh_cap is None else config.active_sh_cap
        self.sh_dc = nn.Parameter(features[:, :1].clone())
        self.sh_rest = nn.Parameter(features[:, 1:].clone())
        self.opacity = nn.Parameter(opacity_logits.clone())
        self.times = nn.Parameter(times.clone())
        self.max_time = float(max_time)
        self.max_duration, self.min_sigma = config.max_duration, config.min_sigma
        if self.max_time < 0 or (times < 0).any() or (times > self.max_time+1e-5).any():
            raise ValueError("Seed times must lie in the observed sequence")

        # Convert the initial temporal width to its trainable parameterization.
        if config.max_duration is None:
            eta = math.log(config.sigma_init)
        else:
            ratio = 6 * config.sigma_init / config.max_duration
            eta = math.log(ratio/(1 - ratio))
        self.durations = nn.Parameter(torch.full((n, 1), eta))
        self.gates = nn.Parameter(torch.full((n, 1), -1.0 if config.marginal_gating else -100.0),
                                  requires_grad=config.marginal_gating)

    def gate(self):
        return torch.sigmoid(20 * self.gates)

    def sigma(self):
        value = self.durations.exp() if self.max_duration is None else self.max_duration / 6 * self.durations.sigmoid()
        return value.clamp_min(self.min_sigma)

    def temporal_opacity(self, time):
        t = torch.as_tensor(time, dtype=self.times.dtype, device=self.times.device)

        # Blend persistent visibility with local Gaussian time support.
        g = self.gate()
        return g + (1 - g) * torch.exp(-0.5*((t - self.times) / self.sigma()).square())

    def opacity_at(self, time):
        return self.opacity.sigmoid() * self.temporal_opacity(time)

    def features(self):
        return torch.cat((self.sh_dc, self.sh_rest), dim=1)

    @torch.no_grad()
    def project_parameters(self):
        self.times.clamp_(0, self.max_time)

        # Project temporal width parameters to a numerically safe range.
        if self.max_duration is None:
            self.durations.clamp_(min=math.log(self.min_sigma), max=30)
        else:
            ratio = self.min_sigma * 6 / self.max_duration
            self.durations.clamp_(min=math.log(ratio/(1 - ratio)), max=20)


class SkinSystem(nn.Module):
    """Composition only: the trainer does not know position strategy metadata."""

    def __init__(self, position, appearance):
        super().__init__()
        self.position, self.appearance = position, appearance

    def at(self, frame, sequence, sh_degree=None):
        from .render_adapter import GaussianView

        # Combine spatial and temporal states without breaking parameter gradients.
        state = self.position.evaluate(frame)
        if hasattr(self.position, "bg_velocity"):
            # FreeTimeGS++ explicit linear trace in seconds, no joint transport.
            velocity = self.position.bg_velocity
            b = len(velocity)
            dt = sequence.time(frame) - self.appearance.times[-b:]
            state.xyz = torch.cat((state.xyz[:-b], self.position.bg_means + dt * velocity))
        return GaussianView(
            state,
            self.appearance.opacity_at(sequence.time(frame)),
            self.appearance.features(),
            self.appearance.active_sh_cap if sh_degree is None else min(sh_degree, self.appearance.active_sh_cap)
        ), state
