"""Configure independent training-only dropout sites in the existing model."""

import torch
from torch import nn
from torch.nn import functional as F


SITES = ("none", "message", "attention", "encoder", "mlp", "refine", "forecast",
         "linear_skip", "context", "calendar_hidden", "calendar_bias", "calendar_gain",
         "frequency", "weather", "phase")


def drop_frequency_pairs(spectrum, rate, training):
    """Use one mask for each complex coefficient and preserve the DC term."""
    if rate == 0.0 or not training:
        return spectrum
    mask = F.dropout(torch.ones_like(spectrum.real[..., 1:]), rate, training=True)
    return torch.cat((spectrum[..., :1], spectrum[..., 1:] * mask), dim=-1)


class DropoutPanelBackbone:
    def __init__(self, args):
        super().__init__(args)
        site, rate, scope = args.panel_site, args.panel_rate, args.panel_scope
        if not 0.0 <= rate < 1.0:
            raise ValueError("The dropout rate must be in [0,1)")
        if rate and self.fft_execution != "time":
            raise ValueError("The panel uses the original reconstructed FourierDB path")
        self.weather_column_dropout = rate if site == "weather" else 0.0
        if site == "context":
            self.context_output_dropout = rate
        if site in ("calendar_hidden", "calendar_bias", "calendar_gain"):
            setattr(self.calendar_head, site + "_dropout", rate)
        if site == "phase":
            self.low_predictor.phase_output_dropout = rate
        if site not in ("message", "attention", "encoder", "mlp", "refine", "forecast", "linear_skip", "frequency"):
            return
        for name, branch in (("low", self.low_predictor), ("high", self.high_predictor)):
            if branch is None or scope not in ("both", name):
                continue
            predictor = getattr(branch, "predictor", branch)
            if site == "linear_skip" and getattr(predictor, "linear_skip", None) is None:
                continue
            if site in ("message", "attention"):
                setattr(predictor.mixer, site + "_dropout", rate)
            elif site == "encoder":
                predictor.encode[-1].p = rate
            elif site in ("mlp", "refine"):
                for block in predictor.refine:
                    if site == "refine":
                        block.refine_output_dropout = rate
                    else:
                        for layer in block.block:
                            if isinstance(layer, nn.Dropout):
                                layer.p = rate
            elif site == "frequency":
                predictor.encode[0].frequency_pair_dropout = rate
            else:
                setattr(predictor, site + "_dropout", rate)

    def forward(self, x_enc, *args, **kwargs):
        if self.training and self.weather_column_dropout:
            weights = F.dropout(torch.ones_like(x_enc[:, :1, :-1]), self.weather_column_dropout, training=True)
            x_enc = torch.cat((x_enc[..., :-1] * weights, x_enc[..., -1:]), dim=-1)
        return super().forward(x_enc, *args, **kwargs)
