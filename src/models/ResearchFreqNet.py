"""Controlled combinations of periodic priors, variable context and spectral filters.

Ideas adapted from CycleNet/TQNet phase memory, inverted variable attention
and frequency filters. These are experimental adaptations, not reproductions
of the complete cited architectures. No future observations enter forward.
"""
from copy import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from src.models.PhaseFreqNet import Model as PhaseBackbone, PhaseLowForecast
from src.models.FFTBandLinear import FFTBandLinear
from src.models.FourierPhaseForecast import FourierPhaseForecast
from src.models.SeasonalPhaseResidual import SeasonalPhaseResidual


class ResidualChannelAttention(nn.Module):
    def __init__(self,channels,width):
        super().__init__()
        self.identity=nn.Parameter(torch.randn(1,channels,width)*.02)
        self.query=nn.Linear(width,width,bias=False)
        self.key=nn.Linear(width,width,bias=False)
        self.value=nn.Linear(width,width,bias=False)
        nn.init.zeros_(self.value.weight)
        self.scale=nn.Parameter(torch.full((1,channels,1),.1))
        self.attention_scale=width**-.5

    def forward(self,tokens):
        context=tokens+self.identity
        weights=(self.query(context)@self.key(context).transpose(-1,-2))*self.attention_scale
        return tokens+self.scale.tanh()*(weights.softmax(-1)@self.value(context))


class VariableContext(nn.Module):
    def __init__(self,length,horizon,channels,width,mode):
        super().__init__()
        self.mode=mode;self.horizon=horizon
        self.value_encode=nn.Sequential(nn.Linear(length,width),nn.GELU())
        self.spectral_encode=nn.Sequential(nn.Linear(2*(length//2+1),width),nn.GELU()) if mode=='spectral' else None
        self.identity=nn.Parameter(torch.randn(1,channels,width)*.02)
        self.query=nn.Linear(width,width,bias=False);self.key=nn.Linear(width,width,bias=False)
        self.head=nn.Linear(width,horizon)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        self.register_buffer('self_mask',torch.eye(channels,dtype=torch.bool)[None],persistent=False)
        self.attention_scale=width**-.5

    def forward(self,history):
        values=history.float().transpose(1,2)
        tokens=self.value_encode(values)
        if self.spectral_encode is None:descriptor=tokens
        else:
            spectrum=torch.fft.rfft(values,dim=-1,norm='ortho')
            features=F.normalize(torch.cat([spectrum.real,spectrum.imag],dim=-1),dim=-1,eps=1e-6)
            descriptor=self.spectral_encode(features)
        descriptor=descriptor+self.identity
        logits=(self.query(descriptor)@self.key(descriptor).transpose(-1,-2))*self.attention_scale
        weights=logits.masked_fill(self.self_mask,float('-inf')).softmax(-1)
        return self.head(weights@tokens).transpose(1,2)


class FactorizedPhaseForecast(PhaseLowForecast):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.period!=168:raise ValueError('Factorized daily/weekday phase currently requires cycle168 hourly data')
        channels=self.memory.shape[-1]
        self.memory=nn.Parameter(torch.zeros(24,channels))
        self.week_amplitude=nn.Parameter(torch.zeros(7,channels))
        self.week_offset=nn.Parameter(torch.zeros(7,channels))

    def template(self):
        table=self.memory[None,:,:]*(1+.5*self.week_amplitude[:,None,:].tanh())+self.week_offset[:,None,:]
        table=table.reshape(168,-1)
        return torch.fft.irfft(torch.fft.rfft(table.float(),dim=0)*self.mask,n=168,dim=0)


class Model(PhaseBackbone):
    def __init__(self,configs):
        if getattr(configs,'fg_ablation','none')=='no_fft':
            raise ValueError('ResearchFreqNet requires active FFT decomposition')
        configs=copy(configs)
        interaction=getattr(configs,'rf_interaction','none')
        if interaction not in ('none','legacy','residual'):raise ValueError('Invalid rf_interaction')
        if interaction=='legacy':configs.fg_ablation='none';configs.fg_variable_mixing=1
        super().__init__(configs)
        self.output_band=getattr(configs,'rf_output_band','none')
        if self.output_band not in ('none','low','high','both'):raise ValueError('Invalid rf_output_band')
        if self.output_band!='none' and self.normalize:raise ValueError('Output-band controls require no window normalization')
        future_mask=(torch.fft.rfftfreq(self.pred_len)<=1/self.cutoff_period)[None,:,None]
        self.register_buffer('future_low_mask',future_mask,persistent=False)
        self.rf_ablation=getattr(configs,'rf_ablation','full')
        if self.rf_ablation not in ('full','no_transformer','low_only','time_domain_mlp'):raise ValueError('Invalid rf_ablation')
        if self.rf_ablation in ('no_transformer','low_only','time_domain_mlp'):self.correction=None
        if self.rf_ablation=='low_only':self.high_predictor=None
        self.rf_interaction=interaction
        context=getattr(configs,'rf_context','none')
        if context not in ('none','time','spectral'):raise ValueError('Invalid rf_context')
        self.context=None
        if interaction=='residual':
            if self.ablation!='no_variable_mixing':raise ValueError('Residual mixer requires pruned legacy interaction')
            branches=[getattr(self.low_predictor,'predictor',self.low_predictor),self.high_predictor,self.correction]
            with torch.random.fork_rng(devices=[]):
                for branch in branches:
                    if branch is None:continue
                    width=branch.embed.out_features if hasattr(branch,'embed') else branch.head.in_features
                    branch.mixer=ResidualChannelAttention(self.channels,width)
        if context!='none':
            if self.channels<2 or self.normalize:raise ValueError('Context experiments require multiple variables and no window normalization')
            width=int(getattr(configs,'rf_context_width',32))
            if width<=0:raise ValueError('Positive rf_context_width required')
            with torch.random.fork_rng(devices=[]):self.context=VariableContext(self.seq_len,self.pred_len,self.channels,width,context)
        self.phase_shape=getattr(configs,'rf_phase_shape','weekly')
        if self.phase_shape not in ('weekly','factorized'):raise ValueError('Invalid rf_phase_shape')
        if self.phase_shape=='factorized':
            if self.phase_mode=='baseline':raise ValueError('Factorized shape requires phase prior')
            old=self.low_predictor
            with torch.random.fork_rng(devices=[]):self.low_predictor=FactorizedPhaseForecast(old.predictor,self.seq_len,self.pred_len,self.channels,168,self.cutoff_period,self.phase_mode)
        self.phase_basis=getattr(configs,'rf_phase_basis','time')
        self.phase_coordinate_gain=float(getattr(configs,'rf_phase_scale',1.))
        if self.phase_basis not in ('time','fourier'):raise ValueError('Invalid rf_phase_basis')
        if not math.isfinite(self.phase_coordinate_gain) or self.phase_coordinate_gain<=0:raise ValueError('Finite positive rf_phase_scale required')
        if self.phase_basis=='fourier':
            if self.phase_shape!='weekly' or self.phase_mode=='baseline':raise ValueError('Fourier phase coordinates require an active weekly prior')
            self.low_predictor=FourierPhaseForecast(self.low_predictor,self.phase_coordinate_gain)
        elif self.phase_coordinate_gain!=1.:raise ValueError('rf_phase_scale applies only to the Fourier phase basis')
        self.filter_mode=getattr(configs,'rf_filter','none')
        if self.filter_mode not in ('none','high'):raise ValueError('Invalid rf_filter')
        if self.filter_mode=='high':
            if self.high_predictor is None and self.correction is None:raise ValueError('High filter requires a high-input forecasting path')
            if self.normalize or self.ablation=='no_fft':raise ValueError('High filter requires unnormalized FFT decomposition')
            indices=(torch.fft.rfftfreq(self.seq_len)>1/self.cutoff_period).nonzero().flatten()
            self.register_buffer('filter_indices',indices,persistent=False)
            self.filter_weights=nn.Parameter(torch.zeros(len(indices),self.channels))
        self.compression_mode=getattr(configs,'rf_compression','none')
        if self.compression_mode not in ('none','low','high','both'):raise ValueError('Invalid rf_compression')
        if self.compression_mode!='none':self.enable_fft_compression(self.compression_mode)
        self.fft_execution=getattr(configs,'rf_fft_execution','time')
        if self.fft_execution not in ('time','direct'):raise ValueError('Invalid rf_fft_execution')
        if self.fft_execution=='direct':
            if self.compression_mode!='both' or self.correction is not None or self.low_predictor is None or self.high_predictor is None or self.phase_mode not in ('baseline','direct') or self.spectral_low is not None or self.spectral_high is not None:
                raise ValueError('Direct FFT execution requires both-band compression, two MLP branches, no Transformer/spectral mixer, and baseline/direct phase mode')
        self.constant_aux_inference=bool(int(getattr(configs,'rf_constant_aux_inference',0)))
        self.auxiliary_history=getattr(configs,'rf_aux_history','observed')
        if self.auxiliary_history not in ('observed','mean'):raise ValueError('Invalid rf_aux_history')
        if self.auxiliary_history=='mean' and self.features!='MS':raise ValueError('Mean auxiliary-history ablation is defined for MS target prediction')
        self.seasonality=getattr(configs,'rf_seasonal_phase','none')
        if self.seasonality not in ('none','annual'):raise ValueError('Invalid rf_seasonal_phase')
        self.seasonal_gain=float(getattr(configs,'rf_seasonal_gain',1.))
        if not math.isfinite(self.seasonal_gain) or self.seasonal_gain<=0:raise ValueError('Finite positive rf_seasonal_gain required')
        self.seasonal_phase_residual=None
        if self.seasonality=='annual':
            if self.normalize or getattr(configs,'embed','timeF')!='timeF':raise ValueError('Annual prior requires train-standardized units and timeF timestamps')
            self.seasonal_phase_residual=SeasonalPhaseResidual(configs.cycle,self.pred_len,self.channels,self.cutoff_period,configs.freq,self.seasonal_gain)
        self.auxiliary_weight=float(getattr(configs,'rf_spectral_loss',0.))
        if not math.isfinite(self.auxiliary_weight) or self.auxiliary_weight<0:raise ValueError('Finite nonnegative spectral loss weight required')
        self.supports_auxiliary_forecast=self.auxiliary_weight>0
        self.auxiliary_loss_name='frequency_error_l1';self.auxiliary_task_name='frequency'

    def enable_fft_compression(self,mode):
        if mode not in ('low','high','both'):raise ValueError('Expected low/high/both compression')
        if self.normalize:raise ValueError('Band-coordinate compression requires no window normalization')
        with torch.random.fork_rng(devices=[]):
            for band,branch in [('low',self.low_predictor),('high',self.high_predictor)]:
                if mode not in (band,'both') or branch is None:continue
                predictor=getattr(branch,'predictor',branch)
                if predictor.temporal_query is not None:raise ValueError('Compression excludes temporal query paths')
                if isinstance(predictor.encode[0],FFTBandLinear):continue
                predictor.encode[0]=FFTBandLinear(predictor.encode[0],self.seq_len,self.cutoff_period,band)
                if predictor.linear_skip is not None:
                    predictor.linear_skip=FFTBandLinear(predictor.linear_skip,self.seq_len,self.cutoff_period,band)
        self.compression_mode=mode

    def _can_constant_aux_ms(self):
        return (getattr(self,'constant_aux_inference',False) and not self.training and self.features=='MS'
                and self.auxiliary_history=='mean' and self.rf_interaction=='legacy' and self.channels>1
                and self.compression_mode=='both' and self.correction is None and not self.normalize
                and self.phase_mode in ('baseline','direct') and self.context is None
                and self.filter_mode=='none' and self.output_band=='none'
                and self.seasonal_phase_residual is None and self.spectral_low is None and self.spectral_high is None
                and getattr(self.low_predictor,'predictor',self.low_predictor).temporal_query is None
                and self.high_predictor.temporal_query is None)

    def _can_select_ms_target(self):
        return self._can_constant_aux_ms() or super()._can_select_ms_target()

    @staticmethod
    def _forecast_constant_aux(predictor,spectrum):
        first=predictor.encode[0]
        features=first.features_from_spectrum(spectrum.transpose(1,2))
        target=first.linear(features)
        constant=first.linear(features.new_zeros(1,1,first.rank))
        for layer in list(predictor.encode.children())[1:]:
            target=layer(target);constant=layer(constant)
        target=predictor.refine(target);constant=predictor.refine(constant)
        mixer=predictor.mixer
        target_context=target+mixer.identity[:,-1:]
        auxiliary_context=constant+mixer.identity[:,:-1]
        query=mixer.query(target_context)
        key=torch.cat([mixer.key(auxiliary_context).expand(len(target),-1,-1),mixer.key(target_context)],1)
        value=torch.cat([mixer.value(auxiliary_context).expand(len(target),-1,-1),mixer.value(target_context)],1)
        attention=((query@key.transpose(-1,-2))*mixer.scale).softmax(-1)
        token=mixer.norm(target+attention@value)
        forecast=predictor.head(token)
        if predictor.linear_skip is not None:forecast=forecast+predictor.linear_skip.linear(features)
        return forecast.transpose(1,2)

    def _forward_constant_aux_ms(self,history,future_markers,cycle_index):
        if history.ndim!=3 or history.shape[1:]!=(self.seq_len,self.channels):raise ValueError('Invalid constant-auxiliary input shape')
        spectrum=torch.fft.rfft(history.float()[...,-1:],dim=1,norm='ortho')
        branch=getattr(self.low_predictor,'predictor',self.low_predictor)
        low=self._forecast_constant_aux(branch,spectrum)
        if self.phase_mode=='direct':
            if cycle_index is None:raise ValueError('Weekly prior requires cycle_index')
            phase=cycle_index.to(device=history.device,dtype=torch.long).reshape(-1)
            if len(phase)!=len(history):raise ValueError('Expected one phase per sample')
            indices=(phase[:,None]+torch.arange(self.pred_len,device=history.device)[None,:])%self.low_predictor.period
            low=low+self.low_predictor.template()[indices][...,-1:]
        output=low+self._forecast_constant_aux(self.high_predictor,spectrum)
        if self.calendar_head is not None:output=self.calendar_head(output,future_markers,slice(-1,None))
        return F.pad(output,(self.channels-1,0)).to(history.dtype)

    @staticmethod
    def _forecast_fft_coordinates(predictor,spectrum):
        first=predictor.encode[0]
        features=first.features_from_spectrum(spectrum.transpose(1,2))
        tokens=first.linear(features)
        for layer in list(predictor.encode.children())[1:]:tokens=layer(tokens)
        forecast=predictor.head(predictor.mixer(predictor.refine(tokens)))
        if predictor.linear_skip is not None:forecast=forecast+predictor.linear_skip.linear(features)
        return forecast.transpose(1,2)

    def _forward_from_fft(self,history,future_markers,cycle_index):
        if history.ndim!=3 or history.shape[1:]!=(self.seq_len,self.channels):raise ValueError('Invalid direct-FFT input shape')
        selected=self._can_select_ms_target()
        values=history.float()[...,-1:] if selected else history.float()
        spectrum=torch.fft.rfft(values,dim=1,norm='ortho')
        low_branch=getattr(self.low_predictor,'predictor',self.low_predictor)
        low=self._forecast_fft_coordinates(low_branch,spectrum)
        if self.phase_mode=='direct':
            if cycle_index is None:raise ValueError('Phase template requires cycle_index')
            phase=cycle_index.to(device=history.device,dtype=torch.long).reshape(-1)
            if len(phase)!=len(history):raise ValueError('One phase per sample is required')
            branch=self.low_predictor
            indices=(phase[:,None]+torch.arange(self.pred_len,device=history.device)[None,:])%branch.period
            future=branch.template()[indices]
            if selected:future=future[...,-1:]
            low=low+future
        if self.filter_mode=='high':
            weights=self.filter_weights[...,-1:] if selected else self.filter_weights
            gains=torch.ones(spectrum.shape[1:],device=history.device)
            gains=gains.index_copy(0,self.filter_indices,1+.5*weights.tanh())
            spectrum=spectrum*gains[None,:,:]
        high=self._forecast_fft_coordinates(self.high_predictor,spectrum)
        output=self._project_branch_forecast(low,'low')+self._project_branch_forecast(high,'high')
        if self.calendar_head is not None:output=self.calendar_head(output,future_markers,slice(-1,None) if selected else None)
        if selected:output=F.pad(output,(self.channels-1,0))
        return output.to(history.dtype)

    def _project_branch_forecast(self,forecast,band):
        if self.output_band not in (band,'both'):return forecast
        mask=self.future_low_mask if band=='low' else ~self.future_low_mask
        spectrum=torch.fft.rfft(forecast.float(),dim=1)
        return torch.fft.irfft(spectrum*mask,n=self.pred_len,dim=1).to(forecast.dtype)

    def decompose(self,values):
        # Whole-backbone ablation: keep the two MLP forecast paths and their
        # variable mixers, but feed both the original time-domain history.
        # Phase-template and long-context low-pass operations remain separate.
        if getattr(self,'rf_ablation','full')=='time_domain_mlp':
            raw=values.float()
            return raw,raw
        low,high=super().decompose(values)
        if getattr(self,'filter_mode','none')=='high':
            spectrum=torch.fft.rfft(high.float(),dim=1)
            gains=torch.ones(spectrum.shape[1:],device=values.device,dtype=torch.float32)
            selected_weights=self.filter_weights[...,-1:] if high.shape[-1]==1 and self.filter_weights.shape[-1]>1 else self.filter_weights
            gains=gains.index_copy(0,self.filter_indices,1+.5*selected_weights.tanh())
            high=torch.fft.irfft(spectrum*gains[None,:,:],n=self.seq_len,dim=1)
        return low,high

    def forward(self,x_enc,x_mark_enc=None,x_dec=None,x_mark_dec=None,cycle_index=None,entity_id=None,return_auxiliary=False):
        if self._can_constant_aux_ms():prediction=self._forward_constant_aux_ms(x_enc,x_mark_dec,cycle_index)
        else:
            if self.auxiliary_history=='mean':
                # Standardized training means are zero, with unchanged channel count.
                x_enc=torch.cat([torch.zeros_like(x_enc[...,:-1]),x_enc[...,-1:]],dim=-1)
            if self.fft_execution=='direct':prediction=self._forward_from_fft(x_enc,x_mark_dec,cycle_index)
            else:
                output=super().forward(x_enc,x_mark_enc,x_dec,x_mark_dec,cycle_index,entity_id)
                prediction=output[0] if self.output_attention else output
        if self.seasonal_phase_residual is not None:
            selected=self._can_select_ms_target()
            seasonal=self.seasonal_phase_residual(cycle_index,x_mark_dec,selected).to(prediction.dtype)
            if selected:seasonal=F.pad(seasonal,(self.channels-1,0))
            prediction=prediction+seasonal
        if self.context is not None:prediction=prediction+self.context(x_enc).to(prediction.dtype)
        if return_auxiliary:return prediction,{'prediction':prediction}
        return (prediction,None) if self.output_attention else prediction

    def auxiliary_loss(self,auxiliary,future_truth):
        channels=slice(-1,None) if self.features=='MS' else slice(None)
        error=auxiliary['prediction'][:,:,channels]-future_truth[:,-self.pred_len:,channels]
        spectrum=torch.fft.rfft(error.float(),dim=1,norm='ortho')[:,1:,:]
        if spectrum.shape[1]==0:return error.sum()*0
        weights=torch.linspace(1.,2.,spectrum.shape[1],device=error.device)[None,:,None]
        # L1 complex error with nonuniform weights; not Parseval-equivalent MSE.
        return (spectrum.abs()*weights).mean()
