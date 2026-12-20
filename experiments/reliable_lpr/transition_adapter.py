"""Candidate dynamics: frozen qDKT with bounded low-rank LSTM recurrent delta.
Each candidate owns a model copy. No mutation of the nominal model.
"""
import copy
import torch
from torch import nn

class TransitionAdapter:
    def __init__(self, model, rank=4, radius=.05):
        if not isinstance(model.lstm,nn.LSTM) or model.lstm.num_layers!=1 or model.lstm.bidirectional:
            raise ValueError("expected single-layer unidirectional qDKT LSTM")
        self.base=model.eval().requires_grad_(False)
        self.weight=self.base.lstm.weight_hh_l0.detach()
        self.rank=int(rank)
        self.radius=float(radius)
        if not 1<=self.rank<=min(self.weight.shape) or not 0<=self.radius<1:
            raise ValueError("invalid perturbation configuration")
        self.bound=self.radius*float(self.weight.norm())
    def sample(self,generator,scale=1.):
        if not 0<=scale<=1:raise ValueError("invalid scale")
        m,n=self.weight.shape
        opts={"device":self.weight.device,"dtype":self.weight.dtype,"generator":generator}
        u=torch.randn(m,self.rank,**opts)
        v=torch.randn(n,self.rank,**opts)
        delta=u@v.T
        return delta*(self.bound*scale/delta.norm().clamp_min(1e-12))
    @torch.no_grad()
    def project(self,delta):
        if delta.shape!=self.weight.shape or not torch.isfinite(delta).all():
            raise ValueError("invalid delta")
        u,s,vh=torch.linalg.svd(delta,full_matrices=False)
        d=(u[:,:self.rank]*s[:self.rank])@vh[:self.rank]
        return d*min(1.,self.bound/max(float(d.norm()),1e-12))
    @torch.no_grad()
    def build(self,delta):
        if delta.shape!=self.weight.shape or not torch.isfinite(delta).all():
            raise ValueError("invalid delta")
        if delta.device!=self.weight.device or delta.dtype!=self.weight.dtype:
            raise ValueError("delta device/dtype mismatch")
        if float(delta.norm())>self.bound+1e-6*max(1.,self.bound):
            raise ValueError("radius exceeded")
        s=torch.linalg.svdvals(delta)
        if self.rank<len(s) and float(s[self.rank])>1e-5*max(float(s[0]),1e-12):
            raise ValueError("rank exceeded")
        model=copy.deepcopy(self.base)
        model.lstm.weight_hh_l0.copy_(self.weight+delta)
        model.lstm.flatten_parameters()
        return model.eval().requires_grad_(False)
