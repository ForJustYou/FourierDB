"""Low-band phase memory with no channel attention or future observations.

Phase lookup borrows from the repository TQNet; subtract/forecast/add uses
the repository CycleNet residual-cycle idea. This module restricts the memory
to the existing FFT low band and optionally adjusts amplitude from history.
"""
import torch
from torch import nn
from src.models.FreqGateNet import Model as Backbone


class PhaseLowForecast(nn.Module):
    def __init__(self, predictor, length, horizon, channels, period, cutoff, mode):
        super().__init__()
        self.predictor=predictor
        self.length,self.horizon,self.period,self.mode=length,horizon,period,mode
        self.memory=nn.Parameter(torch.zeros(period,channels))
        mask=torch.fft.rfftfreq(period)<=1/cutoff
        self.register_buffer('mask',mask[:,None],persistent=False)
        self.amplitude=nn.Linear(4,1) if mode=='adaptive' else None
        if self.amplitude is not None:
            nn.init.zeros_(self.amplitude.weight);nn.init.zeros_(self.amplitude.bias)

    def template(self):
        return torch.fft.irfft(torch.fft.rfft(self.memory.float(),dim=0)*self.mask,n=self.period,dim=0)

    def aligned(self,phase,batch,device):
        if phase is None:raise ValueError('Phase memory requires first forecast step cycle_index')
        phase=phase.to(device=device,dtype=torch.long).reshape(-1)
        if len(phase)!=batch:raise ValueError('Expected one phase per sample')
        table=self.template()
        past=(phase[:,None]-self.length+torch.arange(self.length,device=device)[None,:])%self.period
        future=(phase[:,None]+torch.arange(self.horizon,device=device)[None,:])%self.period
        return table[past],table[future]

    def forward(self,sequence,cycle_index=None):
        past,future=self.aligned(cycle_index,sequence.shape[0],sequence.device)
        # Select the target template for independent MS inference.
        if sequence.shape[-1]==1 and past.shape[-1]>1:
            past,future=past[...,-1:],future[...,-1:]
        gain=1.
        if self.amplitude is not None:
            # Per-variable history statistics; five shared trainable parameters.
            features=torch.stack([sequence.mean(1),sequence.std(1,unbiased=False),sequence[:,-1],sequence[:,-1]-sequence[:,0]],dim=-1)
            gain=1+.5*self.amplitude(features).tanh().transpose(1,2)
        residual=sequence if self.mode=='direct' else sequence-gain*past
        if self.training and getattr(self, 'phase_output_dropout', 0.):
            mask = torch.nn.functional.dropout(torch.ones_like(future[:, :1]), self.phase_output_dropout, True)
            future = future * mask
        return self.predictor(residual,cycle_index)+gain*future


class Model(Backbone):
    def __init__(self,configs):
        if getattr(configs,'fg_ablation','none')=='no_fft':
            raise ValueError('PhaseFreqNet/ResearchFreqNet require FFT; use FreqGateNet only for a no-FFT ablation control')
        super().__init__(configs)
        self.phase_mode=getattr(configs,'phase_mode','baseline')
        if self.phase_mode not in ('baseline','residual','direct','adaptive','none'):raise ValueError('Invalid phase_mode')
        if self.phase_mode not in ('baseline','none'):
            if self.normalize or self.ablation=='no_fft' or self.low_predictor is None:raise ValueError('Phase experiment requires low branch, FFT and no window normalization')
            period=int(configs.cycle)
            if period<=2:raise ValueError('Invalid phase period')
            # Preserve backbone initialization and RNG for paired experiments.
            with torch.random.fork_rng(devices=[]):
                self.low_predictor=PhaseLowForecast(self.low_predictor,self.seq_len,self.pred_len,self.channels,period,self.cutoff_period,self.phase_mode)
