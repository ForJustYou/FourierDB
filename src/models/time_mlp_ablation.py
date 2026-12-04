"""Shallow time-domain replacement for the paper's two-band prediction backbone."""

import torch
from torch import nn
from torch.nn import functional as F


class ShallowTimeForecast(nn.Module):
    """All observed variables feed one hidden layer and the target forecast head."""

    def __init__(self, length, channels, horizon, hidden, target_only):
        super().__init__()
        self.channels = channels
        self.horizon = horizon
        self.output_channels = 1 if target_only else channels
        self.encode = nn.Linear(length * channels, hidden)
        self.head = nn.Linear(hidden, horizon * self.output_channels)

    def forward(self, sequence, cycle_index=None):
        hidden = F.gelu(self.encode(sequence.flatten(start_dim=1)))
        prediction = self.head(hidden).reshape(len(sequence), self.horizon, self.output_channels)
        return F.pad(prediction, (self.channels - self.output_channels, 0))


class TimeMLPAblation:
    def __init__(self, configs):
        super().__init__(configs)
        if configs.paper_remove == "calendar":
            self.calendar_head = None
        elif configs.paper_remove == "low_skip":
            self.low_predictor.predictor.linear_skip = None
        self.ablate_to_time_mlp = configs.paper_time_mlp
        if self.ablate_to_time_mlp:
            if self.phase_mode != "direct" or self.fft_execution != "time":
                raise ValueError("The time MLP comparison requires the unchanged auxiliary forecast path")
            with torch.random.fork_rng(devices=[]):
                self.low_predictor.predictor = ShallowTimeForecast(
                    self.seq_len, self.channels, self.pred_len,
                    configs.fg_mlp_hidden, configs.features == "MS",
                )
            self.high_predictor = None

    def decompose(self, values):
        if self.ablate_to_time_mlp:
            return values, values
        return super().decompose(values)
