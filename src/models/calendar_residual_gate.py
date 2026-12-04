"""Complementary gate between a base forecast and its calendar transform."""

import torch
from torch import nn


class CalendarResidualGate(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode == "learned":
            self.logit = nn.Parameter(torch.zeros(()))
        elif mode == "adaptive":
            with torch.random.fork_rng(devices=[]):
                self.project = nn.Linear(3, 1)
            nn.init.zeros_(self.project.weight)
            nn.init.zeros_(self.project.bias)
        else:
            raise ValueError(f"Unknown calendar gate: {mode}")

    def forward(self, forecast):
        if self.mode == "learned":
            return self.logit.sigmoid().expand(forecast.shape[0], 1, forecast.shape[-1])
        mean = forecast.mean(dim=1)
        spread = forecast.std(dim=1, unbiased=False)
        movement = forecast.diff(dim=1).abs().mean(dim=1)
        summary = torch.stack((mean, spread, movement), dim=-1)
        return self.project(summary).sigmoid().transpose(1, 2)
