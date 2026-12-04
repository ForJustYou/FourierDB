"""FFT decomposition with lightweight forecasts and unconditional Transformer correction.

Framework contract: input [B,L,C], output [B,H,C]; S/MS/M selection belongs
in the experiment runner. In MS, loaders must put the target in the last column.
No future observations are consumed. Optional calendar head uses known future time markers.
Optional independent MS eval selection returns placeholders in unused output columns;
M always forecasts every column and training always retains the full paths.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from src.models.calendar_residual_gate import CalendarResidualGate


class VariableMixer(nn.Module):
    """Small learned channel interaction; weights are associations, not causality."""
    def __init__(self, channels, width, enabled=True):
        super().__init__()
        self.enabled = enabled
        if enabled:
            self.identity = nn.Parameter(torch.randn(1, channels, width) * .02)
            self.query = nn.Linear(width, width, bias=False)
            self.key = nn.Linear(width, width, bias=False)
            self.value = nn.Linear(width, width, bias=False)
            self.norm = nn.LayerNorm(width)
            self.scale = width ** -.5

    def forward(self, tokens):
        if not self.enabled:
            return tokens
        context = tokens + self.identity
        weights = (self.query(context) @ self.key(context).transpose(-1, -2)) * self.scale
        coefficients = F.dropout(weights.softmax(dim=-1), getattr(self, 'attention_dropout', 0.), self.training)
        message = coefficients @ self.value(context)
        return self.norm(tokens + F.dropout(message, getattr(self, 'message_dropout', 0.), self.training))


class TemporalQueryAggregation(nn.Module):
    """TQNet core: phase-indexed learned Q, observed-history K/V.

    Channel tokens keep the entire historical window as attention features.
    The framework supplies the FIRST FORECAST step's phase, so subtract the
    history length to align Q with K/V. Only known phase and history are used.
    Source idea: src/models/TQNet.py / ACAT-SCUT/TQNet (ICML 2025).
    """
    def __init__(self, length, channels, cycle, heads=4, dropout=0.5):
        super().__init__()
        if min(length, channels, cycle, heads) <= 0 or not 0 <= dropout < 1:
            raise ValueError('Positive TQ dimensions and 0 <= fg_tq_dropout <1 required')
        self.length, self.channels, self.cycle = length, channels, cycle
        # Original TQNet requires length divisible by heads. Zero-padding the
        # feature dimension keeps this framework's odd-length inputs valid.
        self.attention_width = math.ceil(length / heads) * heads
        self.query_memory = nn.Parameter(torch.zeros(cycle, channels))
        self.channel_attention = nn.MultiheadAttention(self.attention_width, heads,
                                      batch_first=True, dropout=dropout)

    def forward(self, values, forecast_phase):
        if values.ndim != 3 or values.shape[1:] != (self.channels, self.length):
            raise ValueError('TQ core expects [batch, channels, history_length]')
        if forecast_phase is None:
            raise ValueError('TQ core requires the framework cycle_index (first forecast step)')
        phase = forecast_phase.to(device=values.device, dtype=torch.long).reshape(-1)
        if phase.shape[0] != values.shape[0]:
            raise ValueError('One cycle_index per sample is required')
        offsets = torch.arange(self.length, device=values.device)
        indices = (phase[:, None] - self.length + offsets[None, :]) % self.cycle
        query = self.query_memory[indices].transpose(1, 2).to(dtype=values.dtype)
        padding = self.attention_width - self.length
        keys = F.pad(values, (0, padding)) if padding else values
        query = F.pad(query, (0, padding)) if padding else query
        # Attention tokens are variables, not timestamps; this is NOT a cache
        # of previous samples and does not append future load/weather values.
        context = self.channel_attention(query, keys, keys, need_weights=False)[0]
        return values + context[..., :self.length]


class ResidualMLPBlock(nn.Module):
    """Pre-normalized nonlinear refinement with an identity gradient path."""
    def __init__(self, width, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(2 * width, width), nn.Dropout(dropout),
        )

    def forward(self, tokens):
        residual = self.block(tokens)
        return tokens + F.dropout(residual, getattr(self, 'refine_output_dropout', 0.), self.training)


class LightForecast(nn.Module):
    def __init__(self, length, horizon, channels, width, dropout, mixing, depth=0, linear_skip=False):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(length, width), nn.GELU(), nn.Dropout(dropout))
        self.refine = nn.Sequential(*[ResidualMLPBlock(width, dropout) for _ in range(depth)])
        self.mixer = VariableMixer(channels, width, mixing)
        self.temporal_query = None
        self.head = nn.Linear(width, horizon)
        # Shared across variables: this inexpensive path bypasses the bottleneck.
        self.linear_skip = nn.Linear(length, horizon) if linear_skip else None

    def forward(self, sequence, cycle_index=None):
        values = sequence.transpose(1, 2)
        encoded_values = values if self.temporal_query is None else self.temporal_query(values, cycle_index)
        tokens = self.refine(self.encode(encoded_values))  # B,C,width
        forecast = self.head(self.mixer(tokens))
        if self.linear_skip is not None:
            bypass = F.dropout(self.linear_skip(values), getattr(self, 'linear_skip_dropout', 0.), self.training)
            forecast = forecast + bypass
        return F.dropout(forecast, getattr(self, 'forecast_dropout', 0.), self.training).transpose(1, 2)


class RotaryEncoderLayer(nn.TransformerEncoderLayer):
    """Explicit SDPA control/RoPE with the standard layer's parameter layout.

    Override forward as well as attention: PyTorch's eval fast path otherwise
    bypasses a custom attention method. Positions count patches, not hours.
    """
    def __init__(self, *args, rotary=False, rope_base=10000.0, max_positions=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.rotary = rotary
        head_dim = self.self_attn.head_dim
        if rotary and head_dim % 2:
            raise ValueError('RoPE requires an even d_model/n_heads')
        if not math.isfinite(rope_base) or rope_base <= 1:
            raise ValueError('fg_rope_base must be finite and >1')
        if rotary:
            inv_freq = rope_base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
            angles = torch.arange(max_positions, dtype=torch.float32)[:, None] * inv_freq[None, :]
            self.register_buffer('rope_cos', angles.cos()[None, None], persistent=False)
            self.register_buffer('rope_sin', angles.sin()[None, None], persistent=False)

    def _rotate(self, values):
        count = values.shape[-2]
        if count > self.rope_cos.shape[-2]:
            raise ValueError('Patch count exceeds configured RoPE length')
        cos = self.rope_cos[:, :, :count].to(dtype=values.dtype)
        sin = self.rope_sin[:, :, :count].to(dtype=values.dtype)
        even, odd = values[..., 0::2], values[..., 1::2]
        return torch.stack((even*cos-odd*sin, even*sin+odd*cos), dim=-1).flatten(-2)

    def _explicit_attention(self, x):
        batch, count, width = x.shape
        attn = self.self_attn
        qkv = F.linear(x, attn.in_proj_weight, attn.in_proj_bias)
        q, k, v = [t.reshape(batch, count, attn.num_heads, attn.head_dim).transpose(1, 2)
                   for t in qkv.chunk(3, dim=-1)]
        if self.rotary:
            q, k = self._rotate(q), self._rotate(k)
        output = F.scaled_dot_product_attention(q, k, v,
                    dropout_p=attn.dropout if self.training else 0.0, is_causal=False)
        output = output.transpose(1, 2).contiguous().reshape(batch, count, width)
        return self.dropout1(F.linear(output, attn.out_proj.weight, attn.out_proj.bias))

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        # This forecaster uses observed patches with bidirectional attention;
        # replicate-padding occurs before patching, with no attention masks.
        if src_mask is not None or src_key_padding_mask is not None or is_causal:
            raise ValueError('FreqGateNet explicit attention expects unmasked historical patches')
        x = src
        if self.norm_first:
            x = x + self._explicit_attention(self.norm1(x))
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(x + self._explicit_attention(x))
            x = self.norm2(x + self._ff_block(x))
        return x


class HighFrequencyCorrection(nn.Module):
    def __init__(self, length, horizon, channels, patch, width, heads, layers, ff,
                 dropout, activation, mixing, pooling='mean', position_encoding='learned',
                 rope_base=10000.0, attention_impl='auto'):
        super().__init__()
        self.patch = patch
        self.patch_count = math.ceil(length / patch)
        self.padding = self.patch_count * patch - length
        self.embed = nn.Linear(patch, width)
        if position_encoding not in ('learned', 'rope') or attention_impl not in ('auto', 'explicit'):
            raise ValueError('Invalid position encoding or attention implementation')
        self.position_encoding = position_encoding
        # Consume the canonical position initialization even for RoPE, so all
        # retained parameters and the post-construction RNG remain identical.
        position = torch.randn(1, self.patch_count, width) * .02
        self.position = nn.Parameter(position) if position_encoding == 'learned' else None
        if position_encoding == 'rope' or attention_impl == 'explicit':
            layer = RotaryEncoderLayer(width, heads, ff, dropout,
                    activation=activation, batch_first=True, rotary=position_encoding == 'rope',
                    rope_base=rope_base, max_positions=self.patch_count)
            self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        else:
            layer = nn.TransformerEncoderLayer(width, heads, ff, dropout,
                    activation=activation, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.mixer = VariableMixer(channels, width, mixing)
        self.pooling = pooling
        head_width = width * self.patch_count if pooling == 'flatten' else width
        self.head = nn.Linear(head_width, horizon)

    def forward(self, high):
        batch, _, channels = high.shape
        values = high.transpose(1, 2)
        if self.padding:
            values = F.pad(values, (0, self.padding), mode='replicate')
        patches = values.unfold(-1, self.patch, self.patch)
        tokens = self.embed(patches).reshape(batch * channels, self.patch_count, -1)
        tokens = self.encoder(tokens if self.position is None else tokens + self.position)
        if self.pooling == 'mean':
            # Original head retained for old checkpoints and controlled ablation.
            summary = tokens.mean(dim=1).reshape(batch, channels, -1)
            return self.head(self.mixer(summary)).transpose(1, 2)
        # Keep ordered patches; compute channel attention only once per window.
        tokens = tokens.reshape(batch, channels, self.patch_count, -1)
        context = tokens.mean(dim=2)
        channel_update = self.mixer(context) - context
        tokens = tokens + channel_update.unsqueeze(2)
        return self.head(tokens.flatten(start_dim=2)).transpose(1, 2)


class SpectralVariableMixer(nn.Module):
    """Window-dependent channel relations from one band's real/imaginary spectrum.

    A learned residual exchanges observed sequences between variables. These
    weights are predictive associations, not statistical coherence or causality.
    """
    def __init__(self, length, channels, width, cutoff, low_band):
        super().__init__()
        frequencies = torch.fft.rfftfreq(length)
        selected = (frequencies <= 1 / cutoff) if low_band else (frequencies > 1 / cutoff)
        selected[0] = False  # Remove DC from the relation descriptor.
        indices = selected.nonzero(as_tuple=False).flatten()
        self.register_buffer('frequency_indices', indices, persistent=False)
        self.register_buffer('self_mask', torch.eye(channels, dtype=torch.bool)[None], persistent=False)
        self.encode = nn.Sequential(nn.Linear(2 * len(indices), width), nn.GELU(), nn.LayerNorm(width))
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.residual_scale = nn.Parameter(torch.full((1, channels, 1), 0.1))
        self.scale = width ** -0.5

    def forward(self, sequence):
        values = sequence.transpose(1, 2).float()  # B,C,L
        spectrum = torch.fft.rfft(values, dim=-1).index_select(-1, self.frequency_indices)
        descriptor = torch.cat([spectrum.real, spectrum.imag], dim=-1)
        descriptor = F.normalize(descriptor, dim=-1, eps=1e-6)
        tokens = self.encode(descriptor)
        logits = (self.query(tokens) @ self.key(tokens).transpose(-1, -2)) * self.scale
        weights = logits.masked_fill(self.self_mask, float('-inf')).softmax(dim=-1)
        message = weights @ values
        output = values + self.residual_scale.tanh() * message
        return output.transpose(1, 2).to(sequence.dtype)


class CalendarConditionedHead(nn.Module):
    """Known future calendar adjusts each normalized prediction, without routing.

    timeF markers contain only timestamps. The last projection starts at zero,
    so initialization exactly preserves the original backbone output.
    """
    def __init__(self, channels, width, freq):
        super().__init__()
        from src.utils.timefeatures import time_features_from_frequency_str
        features = time_features_from_frequency_str(freq)
        ranges = {'SecondOfMinute': 59., 'MinuteOfHour': 59., 'HourOfDay': 23.,
                  'DayOfWeek': 6., 'DayOfMonth': 30., 'DayOfYear': 365.,
                  'MonthOfYear': 11., 'WeekOfYear': 52.}
        if not features or any(type(f).__name__ not in ranges for f in features):
            raise ValueError('Calendar head requires supported timeF timestamp features')
        self.residual_ratio = 1.0
        self.residual_gate = None
        self.residual_dropout = nn.Dropout(0.0)
        self.marker_dim = len(features)
        numerators = torch.tensor([ranges[type(f).__name__] for f in features])
        self.register_buffer('phase_scale', numerators / (numerators + 1), persistent=False)
        self.encode = nn.Sequential(nn.Linear(3 * self.marker_dim, width), nn.GELU())
        self.project = nn.Linear(width, 2 * channels)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, forecast, future_markers, output_channels=None):
        if self.residual_gate is None and self.residual_ratio == 0.0:
            return forecast
        if future_markers is None or future_markers.ndim != 3:
            raise ValueError('Calendar head requires [B,label_len+pred_len,timeF_dim] future timestamps')
        markers = future_markers[:, -forecast.shape[1]:].float()
        if markers.shape[:2] != forecast.shape[:2] or markers.shape[-1] != self.marker_dim:
            raise ValueError('Future timeF marker shape does not match calendar head')
        angles = 2 * math.pi * (markers + .5) * self.phase_scale
        encoded = self.encode(torch.cat([markers, angles.sin(), angles.cos()], dim=-1))
        encoded = F.dropout(encoded, getattr(self, 'calendar_hidden_dropout', 0.), self.training)
        gamma, beta = self.project(encoded).chunk(2, dim=-1)
        if output_channels is not None:
            gamma, beta = gamma[..., output_channels], beta[..., output_channels]
        gain = .1 * gamma.tanh()
        if self.residual_gate is None and self.residual_ratio == 1.0 and self.residual_dropout.p == 0.0:
            return forecast * (1 + gain) + beta
        alpha = self.residual_ratio if self.residual_gate is None else self.residual_gate(forecast)
        multiply = F.dropout(forecast * gain, getattr(self, 'calendar_gain_dropout', 0.), self.training)
        offset = F.dropout(beta, getattr(self, 'calendar_bias_dropout', 0.), self.training)
        correction = alpha * (multiply + offset)
        return forecast + self.residual_dropout(correction)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)
        self.channels = int(configs.enc_in)
        self.features = getattr(configs, 'features', 'M')
        self.ms_target_inference = bool(int(getattr(configs, 'fg_ms_target_inference', 0)))
        self.output_attention = bool(getattr(configs, 'output_attention', False))
        # The shared framework infers c_out=enc_in and inverse-scales all columns.
        if int(configs.c_out) != self.channels:
            raise ValueError('FreqGateNet requires c_out=enc_in; the runner selects S/MS targets')
        if self.features not in ('S', 'MS', 'M'):
            raise ValueError('features must be S, MS or M')
        self.cutoff_period = float(getattr(configs, 'fg_cutoff_period', 8.0))
        self.normalize = bool(int(getattr(configs, 'fg_normalize', 0)))
        self.norm_position = getattr(configs, 'fg_norm_position', 'before_fft')
        self.norm_method = getattr(configs, 'fg_norm_method', 'zscore')
        if self.norm_method not in ('zscore', 'center', 'rms', 'robust', 'minmax'):
            raise ValueError('Unknown fg_norm_method: ' + self.norm_method)
        if self.norm_position not in ('before_fft', 'after_fft_shared', 'after_fft_band'):
            raise ValueError('Unknown fg_norm_position: ' + self.norm_position)
        width = int(getattr(configs, 'fg_mlp_hidden', 64))
        mixing = bool(int(getattr(configs, 'fg_variable_mixing', 1)))
        # Legacy defaults preserve the original architecture/checkpoint layout.
        depth = int(getattr(configs, 'fg_mlp_depth', 0))
        linear_skip = bool(int(getattr(configs, 'fg_low_linear_skip', 0)))
        pooling = getattr(configs, 'fg_patch_pool', 'mean')
        if depth < 0 or pooling not in ('mean', 'flatten'):
            raise ValueError('fg_mlp_depth must be >=0; fg_patch_pool must be mean or flatten')
        d_model, heads = int(configs.d_model), int(configs.n_heads)
        patch = int(configs.patch_len)
        if self.seq_len < 3 or self.pred_len <= 0 or self.channels <= 0:
            raise ValueError('Invalid sequence, prediction length or channel count')
        if not 2 < self.cutoff_period <= self.seq_len:
            raise ValueError('fg_cutoff_period must be >2 and <=seq_len (units: samples)')
        if min(width, patch, d_model, heads, int(configs.e_layers), int(configs.d_ff)) <= 0 or d_model % heads:
            raise ValueError('Positive model dimensions required; d_model must be divisible by n_heads')
        frequencies = torch.fft.rfftfreq(self.seq_len)
        self.register_buffer('low_mask', (frequencies <= 1 / self.cutoff_period)[None, :, None])
        self.low_predictor = LightForecast(self.seq_len, self.pred_len, self.channels,
                                          width, configs.dropout, mixing, depth, linear_skip)
        self.high_predictor = LightForecast(self.seq_len, self.pred_len, self.channels,
                                           width, configs.dropout, mixing, depth)
        self.correction = HighFrequencyCorrection(self.seq_len, self.pred_len, self.channels,
                    patch, d_model, heads, int(configs.e_layers), int(configs.d_ff),
                    configs.dropout, configs.activation, mixing, pooling,
                    getattr(configs, 'fg_position_encoding', 'learned'),
                    float(getattr(configs, 'fg_rope_base', 10000.0)),
                    getattr(configs, 'fg_attention_impl', 'auto'))
        self.spectral_low = self.spectral_high = None
        if bool(int(getattr(configs, 'fg_spectral_mixing', 0))) and self.channels > 1:
            spectral_width = int(getattr(configs, 'fg_spectral_width', 32))
            if spectral_width <= 0:
                raise ValueError('fg_spectral_width must be positive')
            # Instantiate after the original backbone to preserve its initialization.
            self.spectral_low = SpectralVariableMixer(self.seq_len, self.channels, spectral_width, self.cutoff_period, True)
            self.spectral_high = SpectralVariableMixer(self.seq_len, self.channels, spectral_width, self.cutoff_period, False)
        self.calendar_head = None
        if bool(int(getattr(configs, 'fg_calendar', 0))):
            if getattr(configs, 'embed', 'timeF') != 'timeF':
                raise ValueError('fg_calendar=1 requires --embed timeF timestamp encoding')
            calendar_width = int(getattr(configs, 'fg_calendar_width', 32))
            if calendar_width <= 0:
                raise ValueError('fg_calendar_width must be positive')
            with torch.random.fork_rng(devices=[]):
                self.calendar_head = CalendarConditionedHead(self.channels, calendar_width, getattr(configs, 'freq', 'h'))
                self.calendar_head.residual_ratio = getattr(configs, 'calendar_ratio', 1.0)
                self.calendar_head.residual_dropout.p = getattr(configs, 'calendar_residual_dropout', 0.0)
                mode = getattr(configs, 'calendar_gate_mode', 'fixed')
                if mode != 'fixed':
                    self.calendar_head.residual_gate = CalendarResidualGate(mode)
        # Prune after canonical initialization so retained weights and RNG state
        # are identical for paired single-seed architecture comparisons.
        self.ablation = getattr(configs, 'fg_ablation', 'no_variable_mixing')
        self._apply_ablation()
        self.tq_branch = getattr(configs, 'fg_tq_branch', 'none')
        if self.tq_branch not in ('none', 'low', 'high'):
            raise ValueError('fg_tq_branch must be none, low or high')
        self.effective_tq_branch = 'none'
        if self.tq_branch != 'none' and self.channels > 1:
            if self.ablation in ('no_variable_mixing', 'no_variable_attention'):
                raise ValueError('TQ itself mixes variables; set fg_ablation=none before enabling TQ')
            branch = self.low_predictor if self.tq_branch == 'low' else self.high_predictor
            if branch is None:
                raise ValueError('Selected TQ MLP branch has been removed by ablation')
            # Replace only this branch's legacy VariableMixer. Other branches
            # retain their configured mixing; do not add a second mixer here.
            branch.mixer = nn.Identity()
            with torch.random.fork_rng(devices=[]):
                branch.temporal_query = TemporalQueryAggregation(self.seq_len, self.channels,
                    int(getattr(configs, 'cycle', 168)), int(getattr(configs, 'fg_tq_heads', 4)),
                    float(getattr(configs, 'fg_tq_dropout', 0.5)))
            self.effective_tq_branch = self.tq_branch
        # Single-variable forecasting has no inter-variable relation to learn;
        # keep its canonical branch unchanged when TQ is requested.

    def _apply_ablation(self):
        allowed = {'none', 'no_norm', 'no_fft', 'no_low', 'no_high_mlp',
                   'no_transformer', 'no_variable_mixing', 'no_variable_attention', 'no_refine',
                   'no_low_linear', 'mean_pool', 'no_calendar'}
        if self.ablation not in allowed:
            raise ValueError(f'Unknown FreqGateNet ablation: {self.ablation}')
        if self.normalize and self.norm_position != 'before_fft' and self.ablation == 'no_fft':
            raise ValueError('Post-FFT normalization requires frequency decomposition; no_fft cannot be combined')
        if self.ablation == 'no_norm':
            self.normalize = False
        elif self.ablation == 'no_low':
            self.low_predictor = None
        elif self.ablation == 'no_high_mlp':
            self.high_predictor = None
        elif self.ablation == 'no_transformer':
            self.correction = None
        elif self.ablation == 'no_variable_mixing':
            for branch in [self.low_predictor, self.high_predictor, self.correction]:
                branch.mixer = nn.Identity()
        elif self.ablation == 'no_variable_attention':
            # Retain the original LayerNorm at the same location; remove only
            # channel identity/QKV attention to isolate cross-variable mixing.
            for branch in [self.low_predictor, self.high_predictor, self.correction]:
                mixer = branch.mixer
                branch.mixer = mixer.norm if mixer.enabled else nn.Identity()
        elif self.ablation == 'no_refine':
            self.low_predictor.refine = nn.Identity()
            self.high_predictor.refine = nn.Identity()
        elif self.ablation == 'no_low_linear':
            self.low_predictor.linear_skip = None
        elif self.ablation == 'mean_pool':
            old = self.correction.head
            width = self.correction.embed.out_features
            with torch.random.fork_rng(devices=[]):
                head = nn.Linear(width, self.pred_len)
            # Sum patch weights: equal patch tokens produce the same initial
            # result, with a head of the appropriate mean-pooling dimensions.
            with torch.no_grad():
                if old.in_features == width:
                    head.weight.copy_(old.weight)
                else:
                    head.weight.copy_(old.weight.reshape(self.pred_len, self.correction.patch_count, width).sum(dim=1))
                head.bias.copy_(old.bias)
            self.correction.head = head
            self.correction.pooling = 'mean'
        elif self.ablation == 'no_calendar':
            self.calendar_head = None

    def _can_select_ms_target(self):
        # In MS only the last output is evaluated. Independent paths can skip
        # unused variable forecasts at inference. Training and M stay unchanged.
        if self.training or not self.ms_target_inference or self.features != 'MS':
            return False
        if self.spectral_low is not None or self.spectral_high is not None:
            return False
        for branch in (self.low_predictor, self.high_predictor, self.correction):
            if branch is None:
                continue
            predictor = getattr(branch, 'predictor', branch)
            mixer = predictor.mixer
            independent = isinstance(mixer, nn.Identity) or (
                isinstance(mixer, VariableMixer) and not mixer.enabled)
            if not independent or getattr(predictor, 'temporal_query', None) is not None:
                return False
        return True

    def _window_stats(self, values):
        # All offsets/scales depend only on observed input and carry no gradient.
        v = values.detach()
        eps = 1e-5
        if self.norm_method == 'zscore':
            return v.mean(dim=1, keepdim=True), (v.var(dim=1, keepdim=True, unbiased=False) + eps).sqrt()
        if self.norm_method == 'center':
            offset = v.mean(dim=1, keepdim=True)
            return offset, torch.ones_like(offset)
        if self.norm_method == 'rms':
            scale = (v.square().mean(dim=1, keepdim=True) + eps).sqrt()
            return torch.zeros_like(scale), scale
        if self.norm_method == 'robust':
            q = torch.tensor([.25, .5, .75], device=v.device, dtype=v.dtype)
            quartiles = torch.quantile(v, q, dim=1, keepdim=True)
            offset, iqr = quartiles[1], quartiles[2] - quartiles[0]
            fallback = (v.var(dim=1, keepdim=True, unbiased=False) + eps).sqrt()
            # Sparse/constant windows may have zero IQR; fall back to std.
            return offset, torch.where(iqr > math.sqrt(eps), iqr, fallback)
        minimum, maximum = v.amin(dim=1, keepdim=True), v.amax(dim=1, keepdim=True)
        return (minimum + maximum) * .5, ((maximum - minimum) * .5).clamp_min(math.sqrt(eps))

    def _project_branch_forecast(self, forecast, band):
        # Research subclasses may constrain forecast bands; legacy is identity.
        return forecast

    def decompose(self, values):
        if self.ablation == 'no_fft':
            # Capacity-preserving raw-input control: all retained paths receive
            # the same observed sequence, without frequency decomposition.
            return values.float(), values.float()
        # Always run FFT in float32, including under AMP; explicit n handles odd L.
        spectrum = torch.fft.rfft(values.float(), dim=1)
        low = torch.fft.irfft(spectrum * self.low_mask, n=self.seq_len, dim=1)
        high = values.float() - low
        return low, high

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None,
                cycle_index=None, entity_id=None):
        if x_enc.ndim != 3 or x_enc.shape[1:] != (self.seq_len, self.channels):
            raise ValueError(f'Expected [B,{self.seq_len},{self.channels}], got {tuple(x_enc.shape)}')
        original_dtype = x_enc.dtype
        values = x_enc.float()
        select_target = self._can_select_ms_target()
        if select_target:
            values = values[..., -1:]
        if self.normalize:
            mean, std = self._window_stats(values)
            if self.norm_position == 'before_fft':
                values = (values - mean) / std
        low, high = self.decompose(values)
        low_scale = high_scale = reconstruction_shift = None
        if self.normalize and self.norm_position == 'after_fft_shared':
            # DC belongs to the low band: subtract the original offset once.
            low, high = (low - mean) / std, high / std
        elif self.normalize and self.norm_position == 'after_fft_band':
            low_mean, low_std = self._window_stats(low)
            high_mean, high_std = self._window_stats(high)
            low, high = (low - low_mean) / low_std, (high - high_mean) / high_std
            # Express each band's predicted residual in original-window units.
            # The original offset is added once at final reconstruction. Calendar
            # gamma/beta keep their original normalized-window interpretation.
            low_scale, high_scale = low_std / std, high_std / std
            if self.norm_method != 'zscore':
                # Median/midrange offsets are not additive across FFT bands.
                # Add both band offsets once, preserving the calendar's input
                # coordinate system based on the original-window stats.
                reconstruction_shift = (low_mean + high_mean - mean) / std
        if self.spectral_low is not None:
            low = self.spectral_low(low)
            high = self.spectral_high(high)
        # Retained paths execute for every sample; the architecture choice is static.
        forecasts = []
        if self.low_predictor is not None:
            forecast = self._project_branch_forecast(self.low_predictor(low, cycle_index), 'low')
            forecasts.append(forecast if low_scale is None else forecast * low_scale)
        if self.high_predictor is not None:
            forecast = self._project_branch_forecast(self.high_predictor(high, cycle_index), 'high')
            forecasts.append(forecast if high_scale is None else forecast * high_scale)
        if self.correction is not None:
            forecast = self._project_branch_forecast(self.correction(high), 'high')
            forecasts.append(forecast if high_scale is None else forecast * high_scale)
        output = forecasts[0]
        for forecast in forecasts[1:]:
            output = output + forecast
        if reconstruction_shift is not None:
            output = output + reconstruction_shift
        if self.calendar_head is not None:
            output = self.calendar_head(output, x_mark_dec, slice(-1, None) if select_target else None)
        if self.normalize:
            output = output * std + mean
        prediction = output.to(original_dtype)
        if select_target:
            # Keep the runner contract [B,H,C]. Other MS outputs are placeholders.
            prediction = F.pad(prediction, (self.channels - 1, 0))
        return (prediction, None) if self.output_attention else prediction
