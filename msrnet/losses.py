"""Five-output BCE and signed-distance boundary supervision."""
import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from torch import nn
from torch.nn import functional as F


def signed_distance(target,valid=None):
    target=np.asarray(target,dtype=bool)
    if target.ndim!=2:raise ValueError("Distance transform expects a 2-D target")
    valid=np.ones_like(target) if valid is None else np.asarray(valid,dtype=bool)
    if valid.shape!=target.shape:raise ValueError("FOV shape differs from target")
    foreground=target&valid
    if not foreground.any() or foreground[valid].all():return np.zeros(target.shape,np.float32)
    outside=distance_transform_edt(~foreground)
    inside=distance_transform_edt(foreground)
    return ((outside*(~foreground)-(inside-1)*foreground)*valid).astype(np.float32)


class VesselLoss(nn.Module):
    def __init__(self,alpha=.01):
        super().__init__()
        if not 0<=alpha<=1:raise ValueError("Boundary weight must be in [0,1]")
        self.alpha=alpha

    def forward(self,output,target,valid,distance):
        if target.shape!=valid.shape or target.shape!=distance.shape:raise ValueError("Loss map shapes differ")
        count=valid.sum().clamp_min(1)
        values=[];bce_values=[];boundary_values=[]
        for logits in output["stages"]:
            bce=(F.binary_cross_entropy_with_logits(logits,target,reduction="none")*valid).sum()/count
            boundary=(logits.sigmoid()*distance*valid).sum()/count
            values.append((1-self.alpha)*bce+self.alpha*boundary)
            bce_values.append(bce);boundary_values.append(boundary)
        return {"total":torch.stack(values).sum(),"stages":values,
                "bce":torch.stack(bce_values).sum(),"boundary":torch.stack(boundary_values).sum()}
