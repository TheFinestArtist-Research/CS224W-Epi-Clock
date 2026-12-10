"""Compact signed relation means and factorized readout; independent of legacy models."""
import math
import torch
from torch import nn

def relation_mean(h,edge):
    """Mean incoming neighbors per relation; no implicit self loops or isolated bias."""
    out=torch.zeros_like(h)
    if edge.shape[1]:
        src,dst=edge
        out.index_add_(1,dst,h.index_select(1,src))
        degree=torch.bincount(dst,minlength=h.shape[1]).clamp_min(1)
        out=out/degree[None,:,None]
    return out

class SignedFactorClock(nn.Module):
    """Separate positive/negative normalized transforms, one self term, rank-four readout."""
    def __init__(self,n,positive,negative,hidden=16,rank=4,identity=4,dropout=.2):
        super().__init__();self.n=n
        self.value=nn.Parameter(torch.randn(hidden)*.1)
        self.node_identity=nn.Parameter(torch.randn(n,identity)*.1)
        self.identity_projection=nn.Parameter(torch.randn(identity,hidden)*.1)
        self.self_update=nn.Linear(hidden,hidden)
        self.positive_update=nn.Linear(hidden,hidden,bias=False)
        self.negative_update=nn.Linear(hidden,hidden,bias=False)
        self.norm=nn.LayerNorm(hidden);self.dropout=nn.Dropout(dropout)
        self.readout_nodes=nn.Parameter(torch.randn(n,rank)*.1)
        # Only one readout factor is zero: the other receives gradients after it moves.
        self.readout_channels=nn.Parameter(torch.zeros(rank,hidden))
        self.skip=nn.Linear(n,1)
        self.register_buffer('positive',positive.clone());self.register_buffer('negative',negative.clone())
        for edge in [positive,negative]:
            assert edge.dtype==torch.long and edge.shape[0]==2
            if edge.numel():assert int(edge.min())>=0 and int(edge.max())<n and not bool(torch.any(edge[0]==edge[1]))

    def forward(self,x):
        assert x.shape[1]==self.n
        h=x.unsqueeze(-1)*self.value+self.node_identity@self.identity_projection
        update=self.self_update(h)+self.positive_update(relation_mean(h,self.positive))+self.negative_update(relation_mean(h,self.negative))
        h=h+self.dropout(torch.relu(self.norm(update)))
        readout=self.readout_nodes@self.readout_channels
        return (h*readout).sum((1,2))/math.sqrt(self.n)+self.skip(x).squeeze(-1)

class CompactMLPClock(nn.Module):
    """One hidden layer matched to planned width64, with an identical raw-input skip."""
    def __init__(self,n,hidden=64,dropout=.2):
        super().__init__();self.net=nn.Sequential(nn.Linear(n,hidden),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden,1));self.skip=nn.Linear(n,1)
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):return self.net(x).squeeze(-1)+self.skip(x).squeeze(-1)
