"""Composable controlled mixer/context heads with identical backbone init."""
from copy import copy
import torch
from torch import nn
from src.models.ControlledMixFreqNet import Model as Backbone
from src.models.HarmonicCrossDayNet import DailyHarmonicMap


class DenseContextMap(nn.Module):
    def __init__(self, length, horizon, width):
        super().__init__()
        self.horizon=horizon
        self.mapping=(nn.Linear(length,horizon) if width==0 else
            nn.Sequential(nn.Linear(length,width),nn.GELU(),nn.Linear(width,horizon)))
        final=self.mapping if width==0 else self.mapping[-1]
        nn.init.zeros_(final.weight);nn.init.zeros_(final.bias)

    def forward(self, by_hour):
        batch,channels,_,_=by_hour.shape
        history=by_hour.permute(0,1,3,2).reshape(batch,channels,-1)
        return self.mapping(history).reshape(batch,channels,self.horizon//24,24).permute(0,1,3,2)


class Model(Backbone):
    def __init__(self, configs):
        self.combined_head=getattr(configs,'cx_head','keep')
        if self.combined_head not in ('keep','dense16','dense_linear','harmreal','harmcomplex'):
            raise ValueError('Invalid combined head')
        core=copy(configs)
        if self.combined_head!='keep':core.ov_head='linear'
        super().__init__(core)
        if self.context_mode=='crossday' and self.combined_head!='keep':
            with torch.random.fork_rng(devices=[]):
                if self.combined_head.startswith('dense'):
                    width=16 if self.combined_head=='dense16' else 0
                    self.crossday_head=DenseContextMap(self.context_length,self.pred_len,width)
                else:
                    self.crossday_head=DailyHarmonicMap(self.context_length//24,self.pred_len//24,
                        self.cutoff_period,self.combined_head=='harmcomplex')


"""Appended to the isolated CombinedFreqNet snapshot by the runner."""

from src.models.FFTBandLinear import FFTBandLinear


class ZeroForecast(nn.Module):
    def __init__(self, horizon):
        super().__init__()
        self.horizon = horizon

    def forward(self, sequence, cycle_index=None):
        return sequence.new_zeros((sequence.shape[0], self.horizon, sequence.shape[2]))


class Model(Model):
    def __init__(self, configs):
        super().__init__(configs)
        self.paper_core = configs.paper_core
        if self.paper_core == "full_spectrum":
            predictor = self.low_predictor.predictor
            # Cutoff 2 selects every one-sided FFT bin, including Nyquist.
            with torch.random.fork_rng(devices=[]):
                predictor.encode[0] = FFTBandLinear(
                    predictor.encode[0], self.seq_len, 2, "low")
                if predictor.linear_skip is not None:
                    predictor.linear_skip = FFTBandLinear(
                        predictor.linear_skip, self.seq_len, 2, "low")
            self.high_predictor = None
        elif self.paper_core == "high_only":
            self.low_predictor.predictor = ZeroForecast(self.pred_len)
        elif self.paper_core == "low_only":
            self.high_predictor = None

        if configs.paper_aux_cutoff is not None:
            cutoff = configs.paper_aux_cutoff
            self.low_predictor.mask = (
                torch.fft.rfftfreq(self.low_predictor.period) <= 1 / cutoff
            )[:, None]
            self.context_low_mask = (
                torch.fft.rfftfreq(self.context_length) <= 1 / cutoff
            )[None, :, None]
            self.future_low_mask = (
                torch.fft.rfftfreq(self.pred_len) <= 1 / cutoff
            )[None, :, None]

    def decompose(self, values):
        if self.paper_core == "full_spectrum":
            return values.float(), values.float()
        return super().decompose(values)


from src.models.time_mlp_ablation import TimeMLPAblation

class Model(TimeMLPAblation, Model):
    pass


from src.models.fourierdb_dropout_sites import DropoutPanelBackbone

class Model(DropoutPanelBackbone, Model):
    pass
