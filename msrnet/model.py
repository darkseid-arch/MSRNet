"""Four-scale VGG16/MSRE/CAAM/IFEM model with a shared recurrent attention decoder."""
from dataclasses import asdict,dataclass
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.vgg import make_layers

from .modules import MSRE,CAAM,IFEM,RCAD,NAM


@dataclass
class ModelConfig:
    backbone: str="vgg16"
    channels: int=32
    reduction: int=16
    coordinate_activation: str="hardswish"
    shared_decoder: bool=True
    cross_scale: bool=True
    normalize: bool=True

    def __post_init__(self):
        if self.backbone not in {"vgg16","demo"} or self.channels<4 or self.reduction<1:
            raise ValueError("Invalid backbone, feature width or reduction ratio")
        if self.coordinate_activation not in {"hardswish","relu"}:raise ValueError("Invalid coordinate activation")

    def to_dict(self):return asdict(self)


class VGGEncoder(nn.Module):
    def __init__(self,variant):
        super().__init__()
        widths=[64,128,256,512,512] if variant=="vgg16" else [8,16,24,32,32]
        specification=[]
        for width,depth in zip(widths,[2,2,3,3,3]):specification.extend([width]*depth+["M"])
        self.features=make_layers(specification,batch_norm=False)
        self.channels=widths[1:]

    def forward(self,x):
        results=[];stage=0
        for layer in self.features:
            x=layer(x)
            if isinstance(layer,nn.MaxPool2d):
                stage+=1
                if stage>=2:results.append(x)
        return results

    def load_pretrained(self,path):
        state=torch.load(path,map_location="cpu",weights_only=True)
        state=state.get("state_dict",state.get("model",state))
        mapped={}
        for key,value in state.items():
            key=key.removeprefix("module.").removeprefix("backbone.")
            if key.startswith("features."):mapped[key.removeprefix("features.")]=value
            elif key.split(".")[0].isdigit():mapped[key]=value
        self.features.load_state_dict(mapped,strict=True)


class MSRNet(nn.Module):
    def __init__(self,config=None):
        super().__init__();self.config=cfg=config or ModelConfig();c=cfg.channels
        self.backbone=VGGEncoder(cfg.backbone)
        self.project=nn.ModuleList([nn.Conv2d(width,c,1) for width in self.backbone.channels])
        self.encoder=nn.ModuleList([MSRE(c,cfg.reduction) for _ in range(4)])
        self.coordinate=nn.ModuleList([CAAM(c,cfg.reduction,cfg.coordinate_activation) for _ in range(4)])
        self.interaction=nn.ModuleList([IFEM(c) for _ in range(4)])
        if cfg.cross_scale:self.scale_logits=nn.Parameter(torch.zeros(4,4))
        self.decoder=nn.ModuleList([RCAD(c,cfg.reduction) for _ in range(1 if cfg.shared_decoder else 4)])
        self.heads=nn.ModuleList([nn.Conv2d(c,1,1) for _ in range(4)])
        self.fusion=nn.Conv2d(4,1,1)
        nn.init.constant_(self.fusion.weight,.25);nn.init.zeros_(self.fusion.bias)
        self.register_buffer("mean",torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer("std",torch.tensor([.229,.224,.225])[None,:,None,None])

    def forward(self,image):
        if image.ndim!=4 or image.shape[1]!=3 or min(image.shape[-2:])<32:
            raise ValueError("Expected Bx3xHxW with H,W >= 32")
        h,w=image.shape[-2:]
        image=F.pad(image,(0,(-w)%32,0,(-h)%32),mode="replicate")
        features=[project(x) for project,x in zip(self.project,self.backbone((image-self.mean)/self.std if self.config.normalize else image))]
        recurrent=[]
        for block,x in zip(self.encoder,features):
            if recurrent:x=x+F.interpolate(recurrent[-1],size=x.shape[-2:],mode="bilinear",align_corners=False)
            recurrent.append(block(x))
        coordinate=[block(x) for block,x in zip(self.coordinate,recurrent)]
        enhanced=[]
        for i,(block,x) in enumerate(zip(self.interaction,coordinate)):
            if self.config.cross_scale:
                x=sum(weight*F.interpolate(other,size=x.shape[-2:],mode="bilinear",align_corners=False)
                      for weight,other in zip(self.scale_logits[i].softmax(0),coordinate))
            enhanced.append(block(x))
        hidden=None;logits=[];flows=[]
        for i,(skip,head) in enumerate(zip(reversed(enhanced),self.heads)):
            hidden,flow=self.decoder[0 if self.config.shared_decoder else i](hidden,skip)
            value=F.interpolate(head(hidden),size=image.shape[-2:],mode="bilinear",align_corners=False)[...,:h,:w]
            logits.append(value);flows.append(flow)
        fused=self.fusion(torch.cat(logits,1))
        return {"logits":fused,"stages":[*logits,fused],"flows":flows}

    def nam_penalty(self):
        return torch.stack([module.norm.weight.abs().mean() for module in self.modules() if isinstance(module,NAM)]).mean()
