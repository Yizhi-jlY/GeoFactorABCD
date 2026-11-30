"""Optional geometry head for frozen Qwen hidden features (GPU path not run here).
Inputs z[B,V,O,D], xy[B,V,O,8,2] normalized [0,1], vis[B,V,O,8].
Known identity & canonical axis track. No GT poses at inference.
"""
import torch
from torch import nn
import torch.nn.functional as F
class SketchHead(nn.Module):
    def __init__(self,dim,hidden=256):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,hidden),nn.GELU(),nn.Linear(hidden,8*4))
    def forward(self,z):
        y=self.net(z).reshape(*z.shape[:-1],8,4)
        return {"xy":y[...,:2].sigmoid(),"visible_logit":y[...,2],"log_sigma":y[...,3].clamp(-6.,2.)}
def multiview_loss(xy,visible,P):
    """Two-view or more: supervised visibility, known normalized projection matrices.
    Inhomogeneous linear least squares, detach conditioning gate only; gradients through solve.
    P[B,V,3,4], xy[B,V,O,8,2]. The training mask never predicted confidence.
    """
    terms=[]
    B,V,O,K,_=xy.shape
    for b in range(B):
        for o in range(O):
            for k in range(K):
                mask=visible[b,:,o,k].bool()
                if mask.sum()<2:continue
                p=P[b,mask];u=xy[b,mask,o,k];a=u[:,:,None]*p[:,2:3,:]-p[:,:2,:]
                A=a[...,:3].reshape(-1,3);rhs=-a[...,3].reshape(-1,1)
                s=torch.linalg.svdvals(A.detach())
                if s[-1]<1e-5*s[0]:continue
                # Full column rank branch: solve via differentiable normal equations.
                X=torch.linalg.solve(A.T@A, A.T@rhs).squeeze(-1)
                q=p@torch.cat([X,X.new_ones(1)])
                if (q[:,2].detach()<=1e-4).any():continue
                terms.append(F.smooth_l1_loss(q[:,:2]/q[:,2:3],u,beta=.01))
    return torch.stack(terms).mean() if terms else xy.sum()*0
def loss(pred,xy,visible,P=None,geo_weight=1.):
    """Supervised visibility + coordinate NLL; mask missing positions before reduction."""
    mask=visible.bool(); delta=F.smooth_l1_loss(pred["xy"],xy,reduction="none",beta=.01).sum(-1)
    log_s=pred["log_sigma"]; nll=(delta*torch.exp(-log_s)+log_s)[mask]
    reg=nll.mean() if nll.numel() else delta.sum()*0
    vis=F.binary_cross_entropy_with_logits(pred["visible_logit"],visible.float())
    geo=multiview_loss(pred["xy"],mask,P) if P is not None else reg*0
    return reg+vis+geo_weight*geo,{"nll":reg.detach(),"visibility":vis.detach(),"geo":geo.detach()}
