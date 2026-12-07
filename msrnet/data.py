"""Paired fundus images, vessel labels, FOVs and subject-group isolation."""
import json
from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF,InterpolationMode

from .losses import signed_distance


def read_json(path):return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_mask(path):
    with Image.open(path) as handle:array=np.array(handle)
    if array.ndim==3:
        if not np.array_equal(array[:,:,0],array[:,:,1]) or not np.array_equal(array[:,:,0],array[:,:,2]):
            raise ValueError("Masks must be binary grayscale images")
        array=array[:,:,0]
    if array.ndim!=2 or not np.isin(array,[0,1,255]).all():raise ValueError("Mask values must be 0/1 or 0/255")
    return (array>0).astype(np.uint8)


class VesselDataset(Dataset):
    def __init__(self,manifest,size=512,augment=False):
        self.manifest=Path(manifest).resolve();self.rows=read_json(manifest)
        if not isinstance(self.rows,list) or not self.rows or size<32:raise ValueError("Need nonempty pairs and size >= 32")
        self.size,self.augment=size,augment
        self.images=[(self.manifest.parent/row["image"]).resolve() for row in self.rows]
        self.masks=[(self.manifest.parent/row["mask"]).resolve() for row in self.rows]
        self.fovs=[(self.manifest.parent/row["fov"]).resolve() if row.get("fov") else None for row in self.rows]
        self.groups={str(row["group"]) for row in self.rows if "group" in row}
        for paths in (self.images,self.masks):
            if len(set(paths))!=len(paths):raise ValueError("Duplicate image/mask paths within a split")
        if not all(path.is_file() for path in [*self.images,*self.masks,*[p for p in self.fovs if p is not None]]):
            raise ValueError("A manifest image, label or FOV file is missing")

    def __len__(self):return len(self.rows)

    def raw(self,index):
        with Image.open(self.images[index]) as handle:image=handle.convert("RGB")
        mask=read_mask(self.masks[index])
        fov=read_mask(self.fovs[index]) if self.fovs[index] is not None else np.ones_like(mask)
        if mask.shape!=(image.height,image.width) or fov.shape!=mask.shape:raise ValueError("Image, target and FOV dimensions differ")
        return image,mask,fov

    def __getitem__(self,index):
        if not -len(self)<=index<len(self):raise IndexError(index)
        image,mask,fov=self.raw(index);original=mask.shape
        x=torch.from_numpy(np.array(image)).permute(2,0,1).float()/255
        y=torch.from_numpy(np.stack((mask,fov))).float()
        if self.augment and min(mask.shape)>=self.size:
            top=random.randint(0,mask.shape[0]-self.size);left=random.randint(0,mask.shape[1]-self.size)
            x=x[:,top:top+self.size,left:left+self.size];y=y[:,top:top+self.size,left:left+self.size]
        else:
            x=TF.resize(x,[self.size,self.size],InterpolationMode.BILINEAR,antialias=True)
            y=TF.resize(y,[self.size,self.size],InterpolationMode.NEAREST)
        if self.augment:
            angle=random.uniform(-20,20);translation=[round(random.uniform(-.05,.05)*self.size) for _ in range(2)]
            scale=random.uniform(.9,1.1);shear=[random.uniform(-10,10),0.]
            x=TF.affine(x,angle,translation,scale,shear,InterpolationMode.BILINEAR,fill=0)
            y=TF.affine(y,angle,translation,scale,shear,InterpolationMode.NEAREST,fill=0)
            for axis in (-1,-2):
                if random.random()<.5:x,y=x.flip(axis),y.flip(axis)
        target,valid=y[:1],y[1:2]
        distance=torch.from_numpy(signed_distance(target[0].numpy(),valid[0].numpy()))[None]
        return x,target,valid,distance,{"image":str(self.images[index]),"original_size":original}


def collate(batch):
    image,target,valid,distance,metadata=zip(*batch)
    return torch.stack(image),torch.stack(target),torch.stack(valid),torch.stack(distance),list(metadata)


def validate_disjoint(left,right):
    if set(left.images)&set(right.images) or set(left.masks)&set(right.masks) or left.groups&right.groups:
        raise ValueError("Splits share source images, annotations or subject groups")
