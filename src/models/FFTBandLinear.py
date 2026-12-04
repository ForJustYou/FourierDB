"""Exact band-coordinate reparameterization of a time-domain linear map.

For x=Bz in the active orthonormal real Fourier subspace, Wx+b=(WB)z+b.
No window normalization, frequency removal or future data is introduced.
Reparameterized Adam training need not match the original Adam trajectory.
"""
import math
import torch
from torch import nn
from src.models.fourierdb_dropout_sites import drop_frequency_pairs

class FFTBandLinear(nn.Module):
    def __init__(self,source,length,cutoff,band):
        super().__init__()
        if source.in_features!=length or band not in ('low','high'):raise ValueError('Invalid source or FFT band')
        self.length=length;self.in_features=length;self.out_features=source.out_features
        frequency=torch.fft.rfftfreq(length)
        selected=frequency<=1/cutoff if band=='low' else frequency>1/cutoff
        real_indices=selected.nonzero().flatten()
        imaginary_indices=real_indices[(real_indices>0)&(real_indices<float(length)/2)]
        if not len(real_indices):raise ValueError('Cannot compress an empty band')
        scale=torch.full((len(real_indices),),math.sqrt(2.),dtype=torch.float64)
        scale[real_indices==0]=1.
        if length%2==0:scale[real_indices==length//2]=1.
        rank=len(real_indices)+len(imaginary_indices);self.rank=rank
        self.register_buffer('real_indices',real_indices,persistent=False)
        self.register_buffer('imaginary_indices',imaginary_indices,persistent=False)
        self.register_buffer('real_scale',scale.float(),persistent=False)
        self.linear=nn.Linear(rank,source.out_features,bias=source.bias is not None,device=source.weight.device,dtype=source.weight.dtype)
        time=torch.arange(length,dtype=torch.float64)[:,None]
        real_basis=(2*math.pi*time*real_indices[None,:]/length).cos()*scale[None,:]/math.sqrt(length)
        imaginary_basis=(2*math.pi*time*imaginary_indices[None,:]/length).sin()*math.sqrt(2./length)
        basis=torch.cat([real_basis,imaginary_basis],dim=1).to(source.weight.device)
        with torch.no_grad():
            self.linear.weight.copy_((source.weight.double()@basis).to(source.weight.dtype))
            if source.bias is not None:self.linear.bias.copy_(source.bias)

    def features_from_spectrum(self,spectrum):
        return torch.cat([spectrum.real.index_select(-1,self.real_indices)*self.real_scale,
                            -math.sqrt(2.)*spectrum.imag.index_select(-1,self.imaginary_indices)],dim=-1)

    def forward(self,values):
        if values.shape[-1]!=self.length:raise ValueError('Band-linear input length mismatch')
        spectrum=torch.fft.rfft(values.float(),dim=-1,norm='ortho')
        spectrum = drop_frequency_pairs(spectrum, getattr(self, 'frequency_pair_dropout', 0.), self.training)
        return self.linear(self.features_from_spectrum(spectrum))
