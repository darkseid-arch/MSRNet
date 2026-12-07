"""Procedural fundus-like fields and branching labels for software demonstrations."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw


def make_scene(seed,size=96):
    if size<32:raise ValueError("Synthetic size must be >= 32")
    rng=np.random.default_rng(seed);yy,xx=np.mgrid[:size,:size]
    radius=np.sqrt(((xx-size*.5)/(size*.47))**2+((yy-size*.5)/(size*.47))**2)
    fov=radius<=1
    origin=np.array([size*rng.uniform(.57,.68),size*rng.uniform(.44,.56)])
    canvas=Image.new("L",(size,size));draw=ImageDraw.Draw(canvas)
    for angle in np.linspace(.2,2*np.pi-.2,8)+rng.normal(0,.12,8):
        length=size*rng.uniform(.32,.53)
        direction=np.array([np.cos(angle),np.sin(angle)])
        normal=np.array([-direction[1],direction[0]])
        end=origin+length*direction
        control=origin+.45*length*direction+normal*rng.uniform(-.14,.14)*size
        t=np.linspace(0,1,50)[:,None]
        curve=(1-t)**2*origin+2*t*(1-t)*control+t*t*end
        draw.line([tuple(p) for p in curve],fill=255,width=max(2,round(size*.028)))
        for index in (21,33):
            start=curve[index];branch_angle=angle+rng.choice([-1,1])*rng.uniform(.5,1.)
            branch_end=start+size*rng.uniform(.12,.24)*np.array([np.cos(branch_angle),np.sin(branch_angle)])
            bend=(start+branch_end)/2+normal*size*.025
            branch=(1-t)**2*start+2*t*(1-t)*bend+t*t*branch_end
            draw.line([tuple(p) for p in branch],fill=255,width=max(1,round(size*.016)))
    target=(np.array(canvas)>0)&fov
    light=.70+.18*(1-radius.clip(0,1))+.04*np.sin(xx/size*8)
    disc=np.exp(-(((xx-origin[0])/(size*.055))**2+((yy-origin[1])/(size*.07))**2))
    base=np.stack((.82*light+.12*disc,.35*light+.17*disc,.17*light+.08*disc),-1)
    base-=target[:,:,None]*np.array([.34,.24,.10])
    base+=rng.normal(0,.012,base.shape);base[~fov]=0
    image=Image.fromarray(np.rint(base.clip(0,1)*255).astype(np.uint8))
    return image,target.astype(np.uint8),fov.astype(np.uint8)


def write_demo_data(output,count=10,size=96):
    if count<6:raise ValueError("Need at least six examples")
    root=Path(output)
    for name in ("images","masks","fovs"):(root/name).mkdir(parents=True,exist_ok=True)
    rows=[]
    for i in range(count):
        image,mask,fov=make_scene(100+i,size);name=f"scene_{i:03d}.png"
        image.save(root/"images"/name);Image.fromarray(mask*255).save(root/"masks"/name);Image.fromarray(fov*255).save(root/"fovs"/name)
        rows.append({"image":"images/"+name,"mask":"masks/"+name,"fov":"fovs/"+name,"group":f"synthetic_{i:03d}"})
    n=max(2,int(count*.6));v=max(1,(count-n)//2)
    for key,selected in {"train":rows[:n],"val":rows[n:n+v],"test":rows[n+v:]}.items():
        (root/f"{key}.json").write_text(json.dumps(selected,indent=2),encoding="utf-8")
    return root
