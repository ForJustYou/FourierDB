"""Weekly Fourier templates modulated by known annual calendar phase.

The calendar head already receives annual sine/cosine. This residual adds an
explicit weekly-by-annual interaction basis, with zero initial output.
"""
import math
import torch
from torch import nn
from src.utils.timefeatures import time_features_from_frequency_str


class SeasonalPhaseResidual(nn.Module):
    def __init__(self, period, horizon, channels, cutoff, freq, gain):
        super().__init__()
        self.period, self.horizon, self.channels = int(period), int(horizon), int(channels)
        self.gain = float(gain)
        if self.period <= 2 or not math.isfinite(self.gain) or self.gain <= 0:
            raise ValueError('Valid period and finite positive seasonal gain required')
        features = time_features_from_frequency_str(freq)
        names = [type(feature).__name__ for feature in features]
        if 'DayOfYear' not in names:
            raise ValueError('Annual phase residual requires timeF DayOfYear markers')
        self.year_index, self.marker_dim = names.index('DayOfYear'), len(names)
        self.annual_scale = 365. / 366.  # Match the existing calendar head exactly.
        real_indices = (torch.fft.rfftfreq(self.period) <= 1 / cutoff).nonzero().flatten()
        imaginary_indices = real_indices[(real_indices > 0) & (real_indices < self.period / 2)]
        real_scale = torch.full((len(real_indices), 1), math.sqrt(2.))
        real_scale[real_indices == 0] = 1.
        if self.period % 2 == 0:real_scale[real_indices == self.period // 2] = 1.
        self.register_buffer('real_indices', real_indices, persistent=False)
        self.register_buffer('imaginary_indices', imaginary_indices, persistent=False)
        self.register_buffer('real_scale', real_scale, persistent=False)
        self.rank = len(real_indices) + len(imaginary_indices)
        self.memory = nn.Parameter(torch.zeros(2, self.rank, self.channels))

    def templates(self, target_only=False):
        values = self.memory.float()[..., -1:] if target_only else self.memory.float()
        values = values * self.gain
        count = len(self.real_indices)
        shape = (2, self.period // 2 + 1, values.shape[-1])
        real = values.new_zeros(shape).index_copy(1, self.real_indices, values[:, :count] / self.real_scale[None])
        imaginary = values.new_zeros(shape).index_copy(1, self.imaginary_indices, -values[:, count:] / math.sqrt(2.))
        return torch.fft.irfft(torch.complex(real, imaginary), n=self.period, dim=1, norm='ortho')

    def forward(self, cycle_index, future_markers, target_only=False):
        if cycle_index is None or future_markers is None or future_markers.ndim != 3:
            raise ValueError('Annual phase residual requires cycle indices and known future timestamps')
        markers = future_markers[:, -self.horizon:].float()
        if markers.shape[1:] != (self.horizon, self.marker_dim):
            raise ValueError('Future marker dimensions do not match the annual phase residual')
        phase = cycle_index.to(device=markers.device, dtype=torch.long).reshape(-1)
        if len(phase) != len(markers):raise ValueError('Expected one cycle phase per sample')
        indices = (phase[:, None] + torch.arange(self.horizon, device=phase.device)[None]) % self.period
        angle = 2 * math.pi * (markers[..., self.year_index] + .5) * self.annual_scale
        tables = self.templates(target_only)
        return tables[0][indices] * angle.sin()[..., None] + tables[1][indices] * angle.cos()[..., None]
