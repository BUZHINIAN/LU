"""LU-SWDNet: thickness residual from spectral shape and envelope autocorrelation.
State-dict names are compatible with the previous SAWPRNet.
"""
import torch
from torch import nn

class LUSWDNet(nn.Module):
    def __init__(self, mode='both'):
        super().__init__()
        if mode not in ('both','spectrum','envelope','global'):
            raise ValueError(mode)
        self.mode=mode
        self.shape=nn.Linear(81,12,bias=False)
        self.envelope=nn.Linear(64,12,bias=False)
        self.fusion=nn.Sequential(nn.Linear(24,8,bias=False),nn.Tanh(),nn.Linear(8,1,bias=False))

    def forward_features(self,d):
        a=torch.tanh(self.shape(d[:,:81]))
        b=torch.tanh(self.envelope(d[:,81:]))
        if self.mode=='spectrum': b=b*0
        if self.mode=='envelope': a=a*0
        return self.fusion[:2](torch.cat((a,b),dim=1))

    def forward(self,d):
        return self.fusion[2](self.forward_features(d)).squeeze(-1)

