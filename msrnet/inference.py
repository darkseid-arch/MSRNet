"""Restore original-size logits and optionally average overlapping tile logits."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


@torch.no_grad()
def predict_image(model,image,size=512,device="cpu",tile=None,overlap=64):
    if size<32:raise ValueError("Input size must be >= 32")
    image=image.convert("RGB");array=np.array(image);height,width=array.shape[:2]
    def single(crop):
        x=torch.from_numpy(crop.copy()).permute(2,0,1).float()[None]/255
        x=F.interpolate(x,size=(size,size),mode="bilinear",align_corners=False)
        logits=model(x.to(device))["logits"].float()
        return F.interpolate(logits,size=crop.shape[:2],mode="bilinear",align_corners=False)[0,0].cpu()
    if tile is None:logits=single(array)
    else:
        if tile<32 or not 0<=overlap<tile:raise ValueError("Need tile >= 32 and 0 <= overlap < tile")
        positions=lambda length:sorted(set([*range(0,max(length-tile,0)+1,tile-overlap),max(length-tile,0)]))
        logits=torch.zeros(height,width);count=torch.zeros(height,width)
        for top in positions(height):
            for left in positions(width):
                crop=array[top:top+tile,left:left+tile];h,w=crop.shape[:2]
                logits[top:top+h,left:left+w]+=single(crop);count[top:top+h,left:left+w]+=1
        if not (count>0).all():raise RuntimeError("Incomplete tile coverage")
        logits/=count
    return logits.sigmoid().numpy()


def overlay(image,probability,threshold=.5,opacity=.6):
    pixels=np.asarray(image.convert("RGB"),np.float32)
    mask=np.asarray(probability)>=threshold
    pixels[mask]=pixels[mask]*(1-opacity)+np.array([50,225,171])*opacity
    return Image.fromarray(np.rint(pixels).clip(0,255).astype(np.uint8))


def save_prediction(image,probability,output,threshold=.5,fov=None):
    if not 0<=threshold<=1:raise ValueError("Threshold must be in [0,1]")
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    valid=np.ones(probability.shape,bool) if fov is None else np.asarray(fov,dtype=bool)
    if valid.shape!=probability.shape:raise ValueError("FOV dimensions differ from image")
    probability=probability.copy();probability[~valid]=0
    image.convert("RGB").save(output/"input.png")
    Image.fromarray(np.rint(probability*255).astype(np.uint8)).save(output/"probability.png")
    Image.fromarray(((probability>=threshold)&valid).astype(np.uint8)*255).save(output/"vessels.png")
    shown=probability.copy();shown[~valid]=-1
    overlay(image,shown,threshold).save(output/"overlay.png")
    np.save(output/"probability.npy",probability.astype(np.float32))
