"""Sparse cross-day low-frequency residual context on a frozen baseline design.

Inspired by SparseTSF's shared cross-period mapping (ICML 2024), not a
reproduction. Only historical observations and known calendar phase enter.
"""
from copy import copy
import torch
from torch import nn
from src.models.ResearchFreqNet import Model as Backbone


class Model(Backbone):
    def __init__(self, configs):
        self.context_length = int(configs.seq_len)
        self.core_length = int(getattr(configs, 'cd_core_length', 96))
        self.context_mode = getattr(configs, 'cd_mode', 'crossday')
        if self.context_mode not in ('control', 'crossday'):
            raise ValueError('Expected control or crossday')
        if configs.freq != 'h' or self.context_length % 24 or configs.pred_len % 24:
            raise ValueError('Cross-day mapping requires hourly full-day lengths')
        if self.context_length < self.core_length or self.context_length < 24:
            raise ValueError('Context must cover the backbone input')
        core = copy(configs)
        core.seq_len = self.core_length
        super().__init__(core)
        if self.normalize or self.phase_mode not in ('direct','none'):
            raise ValueError('Experiment requires no window normalization and either direct or disabled phase prior')
        self.crossday_head = None
        if self.context_mode == 'crossday':
            # Preserve the RNG state used by the paired training data shuffle.
            with torch.random.fork_rng(devices=[]):
                self.crossday_head = nn.Linear(self.context_length // 24, self.pred_len // 24)
                nn.init.zeros_(self.crossday_head.weight)
                nn.init.zeros_(self.crossday_head.bias)
        self.register_buffer('context_low_mask',
            (torch.fft.rfftfreq(self.context_length) <= 1 / self.cutoff_period)[None, :, None],
            persistent=False)

    def crossday_correction(self, history, cycle_index):
        values = history.float()[..., -1:] if self.features == 'MS' else history.float()
        low = torch.fft.irfft(torch.fft.rfft(values, dim=1) * self.context_low_mask,
                              n=self.context_length, dim=1)
        # Remove the existing shared weekly prior; avoid a second gradient path
        # into its parameters. Preserve level deviations from that prior.
        phase = cycle_index.to(device=history.device, dtype=torch.long).reshape(-1)
        index = (phase[:, None] - self.context_length +
                 torch.arange(self.context_length, device=history.device)[None, :]) % self.low_predictor.period
        template = self.low_predictor.template().detach()[index]
        if self.features == 'MS':
            template = template[..., -1:]
        residual = low - template
        batch, _, channels = residual.shape
        # Each hour relative to the forecast origin shares the days->days head.
        by_hour = residual.reshape(batch, self.context_length // 24, 24, channels).permute(0, 3, 2, 1)
        correction = self.crossday_head(by_hour).permute(0, 3, 2, 1).reshape(batch, self.pred_len, channels)
        correction = torch.fft.irfft(torch.fft.rfft(correction, dim=1) * self.future_low_mask,
                                     n=self.pred_len, dim=1)
        if self.features == 'MS':
            correction = torch.nn.functional.pad(correction, (self.channels - 1, 0))
        return correction.to(history.dtype)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None,
                cycle_index=None, entity_id=None, return_auxiliary=False):
        if x_enc.shape[1:] != (self.context_length, self.channels):
            raise ValueError('Invalid long-history input shape')
        prediction = super().forward(x_enc[:, -self.core_length:],
            x_mark_enc[:, -self.core_length:] if x_mark_enc is not None else None,
            x_dec, x_mark_dec, cycle_index, entity_id)
        if self.output_attention:
            prediction = prediction[0]
        if self.crossday_head is not None:
            prediction = prediction + self.crossday_correction(x_enc, cycle_index)
        if return_auxiliary:
            return prediction, {'prediction': prediction}
        return (prediction, None) if self.output_attention else prediction
