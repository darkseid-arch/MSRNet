"""Train a compact MSRNet on procedural fundus-like examples and export an offline viewer."""
import argparse
import base64
import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image,ImageDraw
import torch

from msrnet import MSRNet,ModelConfig
from msrnet.checkpoint import seed_everything,atomic_save
from msrnet.inference import save_prediction
from msrnet.losses import VesselLoss,signed_distance
from msrnet.metrics import VesselMetrics
from msrnet.synthetic import make_scene


def encoded_png(array):
    buffer=io.BytesIO();Image.fromarray(array).save(buffer,format="PNG")
    return 'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode('ascii')


def encoded_bytes(array):return base64.b64encode(np.asarray(array).tobytes()).decode('ascii')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',default='artifacts/demo')
    parser.add_argument('--steps',type=int,default=120);parser.add_argument('--size',type=int,default=96);parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    if args.steps<1 or args.size<32 or args.threads<1:parser.error('Need positive steps/threads and size >= 32')
    torch.set_num_threads(args.threads);seed_everything(24);started=time.perf_counter()
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    cfg=ModelConfig(backbone='demo',channels=16,reduction=4)
    model=MSRNet(cfg);optimizer=torch.optim.Adam(model.parameters(),lr=.002)
    criterion=VesselLoss()
    samples=[make_scene(seed,args.size) for seed in (21,22,23,24,25,26)]
    images=torch.stack([torch.from_numpy(np.array(image)).permute(2,0,1).float()/255 for image,y,v in samples])
    targets=torch.stack([torch.from_numpy(y)[None].float() for image,y,v in samples])
    valids=torch.stack([torch.from_numpy(v)[None].float() for image,y,v in samples])
    distances=torch.stack([torch.from_numpy(signed_distance(y,v))[None] for image,y,v in samples])
    losses=[]
    for step in range(args.steps):
        model.train();index=torch.tensor([step%6,(step+3)%6]);optimizer.zero_grad(set_to_none=True)
        loss=criterion(model(images[index]),targets[index],valids[index],distances[index])['total']
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite demo loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step()
        losses.append(float(loss.detach()))
        if (step+1)%20==0:print(f'Demo iteration {step+1}/{args.steps}: loss={losses[-1]:.4f}',flush=True)
    image,target,fov=make_scene(901,args.size);model.eval()
    with torch.no_grad():result=model(torch.from_numpy(np.array(image)).permute(2,0,1).float()[None]/255)
    maps=[stage[0,0].sigmoid().numpy() for stage in result['stages']]
    probability=maps[-1];save_prediction(image,probability,output,.5,fov)
    Image.fromarray(target*255).save(output/'ground_truth.png');Image.fromarray(fov*255).save(output/'fov.png')
    for i,value in enumerate(maps):
        np.save(output/f'stage_{i+1}.npy',value.astype(np.float32))
    metric=VesselMetrics();metric.update(probability,target,fov)
    summary={'scope':'Synthetic software demonstration, not clinical or real-dataset validation.',
             'steps':args.steps,'size':args.size,'seed':24,'held_out_seed':901,'training_examples':6,
             'optimizer':'Adam, lr=0.002 (demo setting)','parameters':sum(p.numel() for p in model.parameters()),
             'loss_first':losses[0],'loss_last':losses[-1],'seconds':time.perf_counter()-started,
             'predicted_vessel_pixels':int(((probability>=.5)&(fov>0)).sum()),'metrics':metric.results()}
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    atomic_save({'model':model.state_dict(),'model_config':cfg.to_dict(),'demo_settings':summary},output/'demo.pt')
    payload={'size':args.size,'rgb':encoded_bytes(np.array(image)),'valid':encoded_bytes(fov),
             'stages':[encoded_bytes(value.astype('<f4')) for value in maps]}
    document='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MSRNet | Retinal vessel demo</title><style>
body{margin:0;background:#101b28;color:#eef5fc;font:16px/1.6 system-ui,sans-serif}main{max-width:1100px;margin:auto;padding:36px 24px}
h1{font-size:38px;margin:5px 0}p,small{color:#adbed0}.controls{display:flex;flex-wrap:wrap;gap:18px;align-items:center;margin:24px 0}
select,button{border:1px solid #547089;background:#21364c;color:white;padding:8px;border-radius:6px}label{white-space:nowrap}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.panel{background:#1c2c3f;border-radius:12px;padding:16px}img,canvas{width:100%;aspect-ratio:1;border-radius:8px;image-rendering:pixelated}
@media(max-width:740px){.grid{grid-template-columns:1fr}.controls{display:block}label,button{display:block;margin:12px 0}}
</style><main><small>RETINAL VESSEL SEGMENTATION / OFFLINE EXPLORER</small><h1>MSRNet</h1>
<p>Inspect actual predictions from a compact MSRNet trained on six procedural fundus-like examples.</p>
<div class="controls"><label>Output <select id="stage"><option value="4">Fusion</option><option value="0">Stage 1 (coarse)</option><option value="1">Stage 2</option><option value="2">Stage 3</option><option value="3">Stage 4 (fine)</option></select></label>
<label>Threshold <input id="threshold" type="range" min="0" max="100" value="50"></label>
<label>Opacity <input id="opacity" type="range" min="0" max="100" value="65"></label>
<button id="prediction">Hide prediction</button><button id="truthToggle">Hide reference</button></div>
<div class="grid"><section class="panel"><h3>Fundus-like input</h3><img src="INPUT" alt="Procedural fundus-like image"></section>
<section class="panel"><h3>Vessel prediction</h3><canvas id="overlay" aria-label="Vessel prediction overlay"></canvas></section>
<section class="panel" id="truthPanel"><h3>Synthetic reference</h3><img src="TRUTH" alt="Procedural reference vessels"></section></div>
<p id="status"></p><small>Float32 model probabilities are embedded. Controls update the selected map locally. Inference runs in Python, not in this browser. This procedural example is for software demonstration and does not support clinical decisions or establish DRIVE/STARE/CHASE_DB1/HRF accuracy.</small>
<script>const data=PAYLOAD;const get=id=>document.getElementById(id);
function bytes(s){return Uint8Array.from(atob(s),c=>c.charCodeAt(0));}
const rgb=bytes(data.rgb),valid=bytes(data.valid),maps=data.stages.map(s=>{const a=bytes(s),v=new DataView(a.buffer);return Array.from({length:data.size*data.size},(_,i)=>v.getFloat32(i*4,true));});
const canvas=get('overlay');canvas.width=data.size;canvas.height=data.size;const context=canvas.getContext('2d');let showPrediction=true;
function paint(){const index=Number(get('stage').value),threshold=Number(get('threshold').value)/100,opacity=Number(get('opacity').value)/100;
const frame=context.createImageData(data.size,data.size);let count=0;
for(let i=0;i<valid.length;i++){const vessel=Boolean(valid[i])&&maps[index][i]>=threshold;if(vessel)count++;const blend=showPrediction&&vessel?opacity:0;for(let c=0;c<3;c++)frame.data[i*4+c]=Math.round(rgb[i*3+c]*(1-blend)+[50,225,171][c]*blend);frame.data[i*4+3]=255;}context.putImageData(frame,0,0);
get('status').textContent='Threshold: '+threshold.toFixed(2)+' | Predicted vessel pixels within FOV: '+count+' | '+(index===4?'Fusion':'Stage '+(index+1));}
get('stage').addEventListener('change',paint);get('threshold').addEventListener('input',paint);get('opacity').addEventListener('input',paint);
get('prediction').addEventListener('click',()=>{showPrediction=!showPrediction;get('prediction').textContent=showPrediction?'Hide prediction':'Show prediction';paint();});
get('truthToggle').addEventListener('click',()=>{const p=get('truthPanel');p.hidden=!p.hidden;get('truthToggle').textContent=p.hidden?'Show reference':'Hide reference';});paint();</script></main></html>'''
    document=document.replace('INPUT',encoded_png(np.array(image))).replace('TRUTH',encoded_png(target*255)).replace('PAYLOAD',json.dumps(payload))
    (output/'MSRNet_Demo.html').write_text(document,encoding='utf-8')
    preview=Image.new('RGB',(960,420),'#101b28');draw=ImageDraw.Draw(preview)
    draw.text((25,18),'MSRNet | synthetic retinal vessel demo',fill='white')
    pred=((probability>=.5)&(fov>0)).astype(np.uint8)*255
    for i,(title,array) in enumerate([('Fundus-like input',np.array(image)),('Model prediction',pred),('Synthetic reference',target*255)]):
        x=25+310*i;draw.text((x,57),title,fill='white');preview.paste(Image.fromarray(array).convert('RGB').resize((290,290),Image.Resampling.NEAREST),(x,90))
    draw.text((25,394),'Procedural example only. Held-out scene geometry; not clinical validation.',fill='#adbed0')
    preview.save(output/'demo_preview.png');print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
