"""Compact real Fourier coordinates for the existing low-band periodic prior.

The template has the same function space as the masked time table. Coordinate
gain changes Adam's effective template step, so training equivalence is not
claimed. Conversion of fixed weights preserves the masked template.
"""
import math
import torch
from torch import nn
from src.models.PhaseFreqNet import PhaseLowForecast


class FourierPhaseForecast(PhaseLowForecast):
    def __init__(self, source, coordinate_gain=1.0):
        nn.Module.__init__(self)
        gain = float(coordinate_gain)
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError('Finite positive phase coordinate gain required')
        if source.memory.ndim != 2 or source.memory.shape[0] != source.period:
            raise ValueError('Expected a full-period time-coordinate template')
        self.coordinate_gain = gain
        self.predictor = source.predictor
        self.amplitude = source.amplitude
        self.length, self.horizon = source.length, source.horizon
        self.period, self.mode = source.period, source.mode
        selected = source.mask[:, 0].bool()
        real_indices = selected.nonzero().flatten()
        imaginary_indices = real_indices[(real_indices > 0) & (real_indices < self.period / 2)]
        real_scale = torch.full((len(real_indices), 1), math.sqrt(2.), device=source.memory.device)
        real_scale[real_indices == 0] = 1.
        if self.period % 2 == 0:
            real_scale[real_indices == self.period // 2] = 1.
        self.register_buffer('mask', source.mask.detach().clone(), persistent=False)
        self.register_buffer('real_indices', real_indices, persistent=False)
        self.register_buffer('imaginary_indices', imaginary_indices, persistent=False)
        self.register_buffer('real_scale', real_scale, persistent=False)
        self.rank = len(real_indices) + len(imaginary_indices)
        with torch.no_grad():
            spectrum = torch.fft.rfft(source.memory.float(), dim=0, norm='ortho')
            coordinates = torch.cat([spectrum.real.index_select(0, real_indices) * real_scale,
                                     -math.sqrt(2.) * spectrum.imag.index_select(0, imaginary_indices)], 0)
        self.memory = nn.Parameter(coordinates / gain)

    def template(self):
        coordinates = self.memory.float() * self.coordinate_gain
        count = len(self.real_indices)
        shape = (self.period // 2 + 1, coordinates.shape[1])
        real = coordinates.new_zeros(shape).index_copy(0, self.real_indices, coordinates[:count] / self.real_scale)
        imaginary = coordinates.new_zeros(shape).index_copy(0, self.imaginary_indices, -coordinates[count:] / math.sqrt(2.))
        return torch.fft.irfft(torch.complex(real, imaginary), n=self.period, dim=0, norm='ortho')
