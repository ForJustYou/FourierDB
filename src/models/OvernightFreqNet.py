"""Controlled lightweight FFT experiments, never consuming future observations.

Cross-day shared maps adapt SparseTSF's cross-period principle. Weather tokens
adapt TimeXer's target/exogenous separation, not the full author architecture.
Frequency auxiliary loss, weekday maps and level/shape maps are project
hypotheses; they are not claimed as original losses from those papers.
"""
from copy import copy
import torch
from torch import nn
from torch.nn import functional as F
from src.models.CrossDayFreqNet import Model as CrossDayBackbone


class Model(CrossDayBackbone):
    def __init__(self, configs):
        self.input_length = int(configs.seq_len)
        span = int(getattr(configs, 'ov_context_length', self.input_length))
        if span > self.input_length or span % 24:
            raise ValueError('Context span must be full days within the dataset history')
        core = copy(configs); core.seq_len = span
        super().__init__(core)
        self.head_kind = getattr(configs, 'ov_head', 'linear')
        self.residual_reference = getattr(configs, 'ov_reference', 'phase')
        if self.residual_reference not in ('phase', 'lastday', 'none'):
            raise ValueError('Invalid residual reference')
        days, future_days = self.context_length // 24, self.pred_len // 24
        with torch.random.fork_rng(devices=[]):
            if self.context_mode == 'crossday':
                if self.head_kind == 'mlp':
                    width = int(getattr(configs, 'ov_width', 16))
                    self.crossday_head = nn.Sequential(nn.Linear(days, width), nn.GELU(), nn.Linear(width, future_days))
                    nn.init.zeros_(self.crossday_head[-1].weight); nn.init.zeros_(self.crossday_head[-1].bias)
                elif self.head_kind == 'level_shape':
                    self.level_head = nn.Linear(days, future_days)
                    nn.init.zeros_(self.level_head.weight); nn.init.zeros_(self.level_head.bias)
                    self.crossday_head = nn.Linear(days, future_days, bias=False)
                    nn.init.zeros_(self.crossday_head.weight)
                    # The shape has zero hourly mean; DC belongs to level_head.
                elif self.head_kind == 'weekday':
                    self.crossday_head = None
                    self.weekday_weight = nn.Parameter(torch.zeros(7, days))
                    self.weekday_bias = nn.Parameter(torch.zeros(7))
                elif self.head_kind != 'linear':
                    raise ValueError('Invalid cross-day head')
        self.band_weight = float(getattr(configs, 'ov_band_weight', 0.))
        self.auxiliary_weight = self.band_weight
        self.supports_auxiliary_forecast = self.band_weight > 0
        self.auxiliary_task_name = 'band'; self.auxiliary_loss_name = 'band_mse'
        self.weather_mode = getattr(configs, 'ov_weather', 'none')
        self.weather_head = None
        if self.weather_mode != 'none':
            if self.features != 'MS' or self.channels < 2:
                raise ValueError('Weather correction is an optional MS exogenous module')
            requested = getattr(configs, 'ov_weather_indices', '')
            indices = list(range(self.channels-1)) if self.weather_mode == 'all' else [int(v) for v in requested.split(',') if v]
            if not indices or any(index < 0 or index >= self.channels-1 for index in indices):
                raise ValueError('Invalid historical weather feature indices')
            self.register_buffer('weather_indices', torch.tensor(indices), persistent=False)
            width = int(getattr(configs, 'ov_weather_width', 16))
            marker_width = 4
            with torch.random.fork_rng(devices=[]):
                self.weather_encode = nn.Sequential(nn.Linear(self.core_length//24, width), nn.GELU())
                self.target_query = nn.Linear(self.core_length//24, width)
                self.weather_identity = nn.Parameter(torch.randn(1, len(indices), width)*.02)
                self.lead_query = nn.Parameter(torch.randn(1, future_days, width)*.02)
                self.weather_head = nn.Sequential(nn.Linear(width+marker_width, width), nn.GELU(), nn.Linear(width, 1))
                nn.init.zeros_(self.weather_head[-1].weight); nn.init.zeros_(self.weather_head[-1].bias)
            self.weather_scale = width ** -.5
        self._band_parts = {}; self._context_correction = None

    def _project_branch_forecast(self, forecast, band):
        output = super()._project_branch_forecast(forecast, band)
        if self.band_weight > 0:
            self._band_parts[band] = output
        return output

    def context_low_series(self, values):
        return torch.fft.irfft(torch.fft.rfft(values, dim=1)*self.context_low_mask,
                              n=self.context_length, dim=1)

    def crossday_correction(self, history, cycle_index):
        values = history.float()[..., -1:] if self.features == 'MS' else history.float()
        low = self.context_low_series(values)
        if self.residual_reference == 'phase':
            phase = cycle_index.to(device=history.device, dtype=torch.long).reshape(-1)
            indices = (phase[:, None]-self.context_length+torch.arange(self.context_length, device=history.device)[None, :]) % self.low_predictor.period
            reference = self.low_predictor.template().detach()[indices]
            if self.features == 'MS': reference = reference[..., -1:]
        elif self.residual_reference == 'lastday':
            reference = low[:, -24:].repeat(1, self.context_length//24, 1)
        else:
            reference = 0.
        residual = low-reference
        batch, _, channels = residual.shape
        by_hour = residual.reshape(batch, self.context_length//24, 24, channels).permute(0, 3, 2, 1)
        if self.head_kind == 'level_shape':
            daily_level = by_hour.mean(dim=2, keepdim=True)
            correction = self.level_head(daily_level)+self.crossday_head(by_hour-daily_level)
            correction = correction.permute(0, 3, 2, 1).reshape(batch, self.pred_len, channels)
        elif self.head_kind == 'weekday':
            # Known future weekly phase chooses the shared days->one scalar bank.
            phase = cycle_index.to(device=history.device, dtype=torch.long).reshape(-1)
            weekday = ((phase[:, None]+torch.arange(self.pred_len, device=history.device)[None, :]) % 168)//24
            weight = self.weekday_weight[weekday].reshape(batch, self.pred_len//24, 24, -1)
            correction = torch.einsum('bctd,bhtd->bhtc', by_hour, weight).reshape(batch, self.pred_len, channels)
            correction = correction+self.weekday_bias[weekday][..., None]
        else:
            correction = self.crossday_head(by_hour).permute(0, 3, 2, 1).reshape(batch, self.pred_len, channels)
        correction = F.dropout(correction, getattr(self, 'context_output_dropout', 0.), self.training)
        correction = torch.fft.irfft(torch.fft.rfft(correction, dim=1)*self.future_low_mask,
                                     n=self.pred_len, dim=1)
        if self.features == 'MS': correction = F.pad(correction, (self.channels-1, 0))
        self._context_correction = correction.to(history.dtype)
        return self._context_correction

    def weather_correction(self, history, future_markers):
        if future_markers is None or future_markers.shape[-1] != 4:
            raise ValueError('Historical weather module requires known hourly timeF markers')
        recent = history[:, -self.core_length:].float()
        daily = recent.reshape(len(recent), self.core_length//24, 24, self.channels).mean(2)
        weather = daily.index_select(-1, self.weather_indices).transpose(1, 2)
        tokens = self.weather_encode(weather)+self.weather_identity
        query = self.target_query(daily[..., -1])[:, None, :]+self.lead_query
        scores = (query@tokens.transpose(-1, -2))*self.weather_scale
        context = (scores.softmax(-1)@tokens).repeat_interleave(24, dim=1)
        correction = self.weather_head(torch.cat([context, future_markers[:, -self.pred_len:].float()], -1))
        return F.pad(correction, (self.channels-1, 0)).to(history.dtype)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None,
                cycle_index=None, entity_id=None, return_auxiliary=False):
        if x_enc.shape[1] != self.input_length:
            raise ValueError('Invalid shared dataset history')
        self._band_parts = {}; self._context_correction = None
        history = x_enc[:, -self.context_length:]
        markers = x_mark_enc[:, -self.context_length:] if x_mark_enc is not None else None
        # Weekday heads have no crossday_head sentinel: call the backbone as a
        # control and add the weekday correction explicitly.
        output = super().forward(history, markers, x_dec, x_mark_dec, cycle_index, entity_id)
        prediction = output[0] if self.output_attention else output
        if self.context_mode == 'crossday' and self.head_kind == 'weekday':
            prediction = prediction+self.crossday_correction(history, cycle_index)
        if self.weather_head is not None:
            prediction = prediction+self.weather_correction(history, x_mark_dec)
        if return_auxiliary:
            low = self._band_parts.get('low')
            high = self._band_parts.get('high')
            if self._context_correction is not None and low is not None:
                low = low+self._context_correction
            return prediction, dict(prediction=prediction, low=low, high=high)
        return (prediction, None) if self.output_attention else prediction

    def auxiliary_loss(self, auxiliary, future_truth):
        channels = slice(-1, None) if self.features == 'MS' else slice(None)
        truth = future_truth[:, -self.pred_len:, channels].float()
        low = torch.fft.irfft(torch.fft.rfft(truth, dim=1)*self.future_low_mask, n=self.pred_len, dim=1)
        high = truth-low
        return F.mse_loss(auxiliary['low'][..., channels], low)+F.mse_loss(auxiliary['high'][..., channels], high)
