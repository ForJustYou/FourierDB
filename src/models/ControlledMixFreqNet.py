"""Matched variable-interaction ablations and context-only FFT boundary tests."""
from copy import copy
import torch
from torch import nn
from src.models.OvernightFreqNet import Model as Backbone


class SelfVariableMixer(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.identity = original.identity
        self.value = original.value
        self.norm = original.norm

    def forward(self, tokens):
        identity = self.identity if tokens.shape[1] == self.identity.shape[1] else self.identity[:, -1:]
        return self.norm(tokens+self.value(tokens+identity))


class Model(Backbone):
    def __init__(self, configs):
        self.mixing_control = getattr(configs, 'cb_mixing', 'legacy')
        self.boundary = getattr(configs, 'cb_boundary', 'periodic')
        if self.mixing_control not in ('legacy','none','self'):
            raise ValueError('Invalid controlled interaction')
        if self.boundary not in ('periodic','mirror','detrend','raw'):
            raise ValueError('Invalid context boundary')
        # Always build canonical legacy initialization before pruning; direct
        # construction with disabled mixers would shift retained weights/RNG.
        core = copy(configs); core.rf_interaction = 'legacy'
        super().__init__(core)
        if self.mixing_control != 'legacy':
            for branch in (self.low_predictor, self.high_predictor):
                predictor = getattr(branch, 'predictor', branch)
                original = predictor.mixer
                predictor.mixer = nn.Identity() if self.mixing_control == 'none' else SelfVariableMixer(original)
            self.ablation = 'no_variable_mixing'
            self.rf_interaction = 'none'
        if self.boundary == 'mirror':
            self.register_buffer('mirror_low_mask',
                (torch.fft.rfftfreq(2*self.context_length)<=1/self.cutoff_period)[None,:,None], persistent=False)
        if self.boundary == 'detrend':
            self.register_buffer('trend_coordinate', torch.linspace(-1,1,self.context_length)[None,:,None], persistent=False)

    def context_low_series(self, values):
        if self.boundary == 'periodic': return super().context_low_series(values)
        if self.boundary == 'raw': return values  # Backbone FFT remains active.
        if self.boundary == 'mirror':
            extension = torch.cat([values, values.flip(1)], dim=1)
            return torch.fft.irfft(torch.fft.rfft(extension,dim=1)*self.mirror_low_mask,
                                   n=2*self.context_length,dim=1)[:, :self.context_length]
        time = self.trend_coordinate
        level = values.mean(1,keepdim=True)
        slope = (values*time).sum(1,keepdim=True)/time.square().sum(1,keepdim=True)
        trend = level+slope*time
        filtered = super().context_low_series(values-trend)
        return filtered+trend
