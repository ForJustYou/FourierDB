"""Frequency-specific cross-day correction, retaining the original FFT core.

Adapts FITS' complex frequency mapping idea to historical daily harmonic
coefficients. This is not FITS' original whole-window interpolation model.
"""
from copy import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from src.models.OvernightFreqNet import Model as Backbone


class DailyHarmonicMap(nn.Module):
    def __init__(self, past_days, future_days, cutoff_period, complex_weights):
        super().__init__()
        self.count = int(24 / cutoff_period) + 1
        if not 1 <= self.count <= 13:
            raise ValueError('Invalid fixed daily harmonic support')
        self.real_weight = nn.Parameter(torch.zeros(self.count, future_days, past_days))
        self.imag_weight = nn.Parameter(torch.zeros(self.count-1, future_days, past_days)) if complex_weights else None
        self.dc_bias = nn.Parameter(torch.zeros(future_days))

    def forward(self, by_hour):
        # B,C,24,past_days. Transform the intraday TIME axis, never variables.
        spectrum = torch.fft.rfft(by_hour.float(), dim=2, norm='ortho')[:, :, :self.count]
        imaginary = torch.zeros_like(self.real_weight)
        if self.imag_weight is not None:
            imaginary = torch.cat([imaginary[:1], self.imag_weight], dim=0)
        # FITS author Real_FITS uses the same real/imag algebra; avoid requiring
        # a complex GEMM kernel while retaining full learnable complex mapping.
        real = torch.einsum('bcfd,fhd->bcfh', spectrum.real, self.real_weight)-torch.einsum('bcfd,fhd->bcfh', spectrum.imag, imaginary)
        imag = torch.einsum('bcfd,fhd->bcfh', spectrum.imag, self.real_weight)+torch.einsum('bcfd,fhd->bcfh', spectrum.real, imaginary)
        future = torch.complex(real, imag)
        # Bias only DC: preserve equivariance to rotating the daily time origin.
        bias = torch.cat([self.dc_bias[None]*math.sqrt(24), self.dc_bias.new_zeros(self.count-1, len(self.dc_bias))], dim=0)
        future = future+bias[None, None]
        future = F.pad(future, (0, 0, 0, 13-self.count))
        return torch.fft.irfft(future, n=24, dim=2, norm='ortho')


class Model(Backbone):
    def __init__(self, configs):
        core = copy(configs)
        core.ov_head = 'linear'
        super().__init__(core)
        if self.context_mode != 'crossday':
            raise ValueError('Harmonic cross-day experiment requires the correction path')
        self.harmonic_complex = bool(int(getattr(configs, 'harmonic_complex', 0)))
        with torch.random.fork_rng(devices=[]):
            self.crossday_head = DailyHarmonicMap(self.context_length//24, self.pred_len//24,
                self.cutoff_period, self.harmonic_complex)
