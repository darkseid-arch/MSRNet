"""Multiscale attention, coordinate encoding, asymmetric enhancement and flow recurrence."""
import torch
from torch import nn
from torch.nn import functional as F


class SafeBN(nn.BatchNorm2d):
    def forward(self, x):
        if self.training and x.numel()//x.shape[1] == 1:
            return F.batch_norm(x,self.running_mean,self.running_var,self.weight,self.bias,False,self.momentum,self.eps)
        return super().forward(x)


class Conv(nn.Sequential):
    def __init__(self, cin, cout, kernel=3):
        padding = kernel//2 if isinstance(kernel,int) else tuple(k//2 for k in kernel)
        super().__init__(nn.Conv2d(cin,cout,kernel,padding=padding,bias=False),SafeBN(cout),nn.ReLU())


class ChannelGate(nn.Module):
    def __init__(self, channels, reduction=16, use_max=True):
        super().__init__(); self.use_max=use_max
        hidden=max(4,channels//reduction)
        self.mlp=nn.Sequential(nn.Conv2d(channels,hidden,1),nn.ReLU(),nn.Conv2d(hidden,channels,1))

    def forward(self,x):
        weight=self.mlp(x.mean((2,3),keepdim=True))
        if self.use_max: weight=weight+self.mlp(x.amax((2,3),keepdim=True))
        return weight.sigmoid()


class SpatialGate(nn.Module):
    def __init__(self):
        super().__init__();self.conv=nn.Conv2d(2,1,7,padding=3)

    def forward(self,x):
        return self.conv(torch.cat((x.mean(1,keepdim=True),x.amax(1,keepdim=True)),1)).sigmoid()


class MSRE(nn.Module):
    def __init__(self,channels,reduction=16):
        super().__init__()
        self.stem=Conv(channels,channels,1)
        self.left,self.right=Conv(channels,channels),Conv(channels,channels)
        self.middle=Conv(3*channels,channels,1);self.deep=Conv(channels,channels)
        self.spatial=SpatialGate();self.channel=ChannelGate(3*channels,reduction,use_max=False)
        self.output=nn.Conv2d(3*channels,channels,1)

    def forward(self,x):
        stem=self.stem(x);left,right=self.left(stem),self.right(stem)
        joined=torch.cat((stem,left,right),1)
        multiscale=torch.cat((left,self.middle(joined),self.deep(right)),1)
        return x+self.output(multiscale*self.spatial(multiscale)+multiscale*self.channel(multiscale))


class ResidualSE(nn.Module):
    def __init__(self,channels,reduction=16):
        super().__init__();self.gate=ChannelGate(channels,reduction,use_max=False)

    def forward(self,x): return x+x*self.gate(x)


class CAAM(nn.Module):
    def __init__(self,channels,reduction=16,activation="hardswish"):
        super().__init__();hidden=max(4,channels//reduction)
        self.reduce=nn.Conv2d(channels,hidden,1,bias=False);self.norm=SafeBN(hidden)
        self.activation=nn.Hardswish() if activation=="hardswish" else nn.ReLU()
        self.height,self.width=nn.Conv2d(hidden,channels,1),nn.Conv2d(hidden,channels,1)
        self.se_h,self.se_w=ResidualSE(channels,reduction),ResidualSE(channels,reduction)

    def gates(self,x):
        h,w=x.shape[-2:]
        pooled=torch.cat((x.mean(3,keepdim=True),x.mean(2,keepdim=True).transpose(2,3)),2)
        pooled=self.activation(self.norm(self.reduce(pooled)))
        horizontal,vertical=torch.split(pooled,[h,w],2)
        gh=self.se_h(self.height(horizontal)).sigmoid()
        gw=self.se_w(self.width(vertical.transpose(2,3))).sigmoid()
        return gh,gw

    def forward(self,x):
        gh,gw=self.gates(x);return x*gh*gw


class NAM(nn.Module):
    def __init__(self,channels):
        super().__init__();self.norm=SafeBN(channels)

    def forward(self,x):
        scale=self.norm.weight.abs()
        weight=scale/scale.sum().clamp_min(1e-6)
        return x*(self.norm(x)*weight[None,:,None,None]).sigmoid()


class IFEM(nn.Module):
    def __init__(self,channels):
        super().__init__();self.project=Conv(channels,channels,1)
        self.branches=nn.ModuleList([nn.Sequential(nn.Conv2d(channels,channels,k,padding=p,bias=False),SafeBN(channels))
                                    for k,p in [(3,1),((1,3),(0,1)),((3,1),(1,0))]])
        self.attention=NAM(channels)

    def forward(self,x):
        x=self.project(x);return self.attention(sum(branch(x) for branch in self.branches))


def warp_pixels(feature,flow):
    """Backward bilinear sampling; flow[:,0/1] are x/y displacements in target pixels."""
    b,_,h,w=feature.shape
    if flow.shape!=(b,2,h,w):raise ValueError("Flow must be Bx2xHxW at feature resolution")
    coordinate_dtype=torch.float64 if feature.dtype==torch.float64 else torch.float32
    yy,xx=torch.meshgrid(torch.arange(h,device=feature.device,dtype=coordinate_dtype),torch.arange(w,device=feature.device,dtype=coordinate_dtype),indexing="ij")
    base=torch.stack((2*(xx+.5)/w-1,2*(yy+.5)/h-1),-1).to(feature.dtype)
    delta=flow.permute(0,2,3,1)*feature.new_tensor([2/w,2/h])
    return F.grid_sample(feature,base[None]+delta,mode="bilinear",padding_mode="border",align_corners=False)


class RCAD(nn.Module):
    def __init__(self,channels,reduction=16):
        super().__init__()
        self.flow=nn.Sequential(nn.Conv2d(2*channels,channels,3,padding=1),nn.ReLU(),nn.Conv2d(channels,2,3,padding=1))
        nn.init.zeros_(self.flow[-1].weight);nn.init.zeros_(self.flow[-1].bias)
        self.state=nn.Conv2d(channels,channels,3,padding=1,bias=False)
        self.skip=nn.Conv2d(channels,channels,3,padding=1)
        self.channel,self.spatial=ChannelGate(channels,reduction),SpatialGate()

    def forward(self,hidden,skip):
        if hidden is None:hidden=torch.zeros_like(skip)
        hidden=F.interpolate(hidden,size=skip.shape[-2:],mode="bilinear",align_corners=False)
        flow=self.flow(torch.cat((hidden,skip),1))
        value=F.relu(self.state(warp_pixels(hidden,flow))+self.skip(skip))
        value=value*self.channel(value)
        return value*self.spatial(value),flow
