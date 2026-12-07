"""Train, evaluate and predict retinal vessel segmentation with MSRNet."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
from gpu_runtime import Precision, floats, require_device
from torch.utils.data import DataLoader

from msrnet import MSRNet,ModelConfig
from msrnet.checkpoint import seed_everything,capture_rng,restore_rng,atomic_save,load_model
from msrnet.data import VesselDataset,collate,read_json,read_mask,validate_disjoint
from msrnet.inference import predict_image,save_prediction
from msrnet.losses import VesselLoss
from msrnet.metrics import VesselMetrics


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")


def worker_seed(index):
    seed=torch.initial_seed()%2**32;random.seed(seed);np.random.seed(seed)


def cosine_rate(step,total,base,minimum=0.):
    return minimum+(base-minimum)*.5*(1+math.cos(math.pi*step/max(1,total-1)))


def train(args):
    config=read_json(args.config);cfg=ModelConfig(**config.get("model",{}));options=config["training"]
    epochs=options.get("epochs",1000) if args.epochs is None else args.epochs
    batch_size=options.get("batch_size",8) if args.batch_size is None else args.batch_size
    if min(epochs,batch_size)<1 or args.workers<0:raise ValueError("Invalid epoch, batch or worker count")
    if options.get("lr",.001)<=0 or options.get("min_lr",0)<0:raise ValueError("Invalid learning rate")
    seed_everything(options.get("seed",42));device=require_device(args.device)
    precision=Precision(device,getattr(args,"precision","fp32"))
    training=VesselDataset(args.train,options.get("size",512),options.get("augment",True))
    validation=VesselDataset(args.val,options.get("size",512),False);validate_disjoint(training,validation)
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    if (output/"last.pt").exists() and not args.resume:raise FileExistsError("Run exists; resume last.pt or select another output")
    generator=torch.Generator().manual_seed(options.get("seed",42))
    loaders=[DataLoader(dataset,batch_size=batch_size,shuffle=i==0,num_workers=args.workers,
                        generator=generator,collate_fn=collate,worker_init_fn=worker_seed,pin_memory=device.type=="cuda")
             for i,dataset in enumerate((training,validation))]
    signature={"config":config,"epochs":epochs,"batch_size":batch_size,"workers":args.workers,
               "manifests":[{"path":str(Path(p).resolve()),"sha256":hashlib.sha256(Path(p).read_bytes()).hexdigest()} for p in (args.train,args.val)]}
    model=MSRNet(cfg).to(device)
    if args.encoder_weights and not args.resume:model.backbone.load_pretrained(args.encoder_weights)
    optimizer=torch.optim.SGD(model.parameters(),lr=options.get("lr",.001),momentum=options.get("momentum",.9),weight_decay=options.get("weight_decay",.001))
    start,best=0,float("inf")
    if args.resume:
        state=torch.load(args.resume,map_location="cpu",weights_only=True)
        if signature!=state["training_signature"]:raise ValueError("Resume requires matching config, manifests, epoch limit and workers")
        model.load_state_dict(state["model"]);optimizer.load_state_dict(state["optimizer"])
        start,best=state["epoch"]+1,state["best_validation_loss"];restore_rng(state["rng"],generator)
        precision.restore(state)
    criterion=VesselLoss(options.get("boundary_alpha",.01));write_json(output/"config.json",signature)
    for epoch in range(start,epochs):
        record={"epoch":epoch+1}
        for phase,loader in zip(("train","val"),loaders):
            model.train(phase=="train");total,count=0.,0
            for step,(images,target,valid,distance,metadata) in enumerate(loader):
                images,target,valid,distance=[value.to(device) for value in (images,target,valid,distance)]
                if phase=="train":
                    rate=cosine_rate(epoch*len(loader)+step,epochs*len(loader),options.get("lr",.001),options.get("min_lr",0.))
                    for group in optimizer.param_groups:group["lr"]=rate
                    optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(phase=="train"):
                    with precision.autocast():
                        prediction=model(images)
                    loss=criterion(floats(prediction),target,valid,distance)["total"]
                    if options.get("nam_l1",0):loss=loss+options["nam_l1"]*model.nam_penalty()
                    if not torch.isfinite(loss):raise FloatingPointError("Nonfinite loss")
                    if phase=="train":
                        precision.backward_step(loss,optimizer,model.parameters(),options.get("grad_clip"))
                total+=float(loss.detach())*len(images);count+=len(images)
            record[phase+"_loss"]=total/count
        improved=record["val_loss"]<best;best=min(best,record["val_loss"])
        state={"model":model.state_dict(),"model_config":cfg.to_dict(),"optimizer":optimizer.state_dict(),"epoch":epoch,
               "best_validation_loss":best,"training_signature":signature,"rng":capture_rng(generator),**precision.state()}
        if improved:atomic_save(state,output/"best.pt")
        atomic_save(state,output/"last.pt")
        record["lr"]=optimizer.param_groups[0]["lr"]
        with (output/"history.jsonl").open("a",encoding="utf-8") as handle:handle.write(json.dumps(record)+"\n")
        print(json.dumps(record),flush=True)


def predict(args):
    model,state=load_model(args.checkpoint,args.device)
    with Image.open(args.image) as handle:image=handle.convert("RGB")
    fov=read_mask(args.fov) if args.fov else None
    probability=predict_image(model,image,args.size,args.device,args.tile,args.overlap)
    save_prediction(image,probability,args.output,args.threshold,fov)
    write_json(Path(args.output)/"summary.json",{"original_size":[image.height,image.width],"threshold":args.threshold,"size":args.size,"tile":args.tile,"fov_applied":fov is not None})


def evaluate(args):
    model,state=load_model(args.checkpoint,args.device);dataset=VesselDataset(args.manifest,args.size)
    if args.scope=="fov" and any(path is None for path in dataset.fovs):raise ValueError("FOV evaluation requires every record to provide fov; use --scope all explicitly for whole-image evaluation")
    metric=VesselMetrics(args.threshold,args.auc_bins)
    for i in range(len(dataset)):
        image,target,fov=dataset.raw(i);p=predict_image(model,image,args.size,args.device,args.tile,args.overlap)
        metric.update(p,target,fov if args.scope=="fov" else None)
    result={"metrics":metric.results(),"scope":args.scope,"images":len(dataset),"size":args.size,"tile":args.tile,"overlap":args.overlap}
    write_json(Path(args.output)/"metrics.json",result);print(json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("train");p.add_argument("--config",default=str(Path(__file__).parent/"configs/paper.json"))
    for name in ("train","val"):p.add_argument("--"+name,required=True)
    p.add_argument("--output",default="runs/msrnet");p.add_argument("--resume");p.add_argument("--encoder-weights")
    p.add_argument("--precision",choices=["fp32","fp16","bf16"],default="fp32");p.add_argument("--epochs",type=int);p.add_argument("--batch-size",type=int);p.add_argument("--workers",type=int,default=0)
    for name in ("predict","evaluate"):
        q=sub.add_parser(name);q.add_argument("--checkpoint",required=True);q.add_argument("--image" if name=="predict" else "--manifest",required=True)
        q.add_argument("--output",default="outputs/"+name);q.add_argument("--size",type=int,default=512)
        q.add_argument("--threshold",type=float,default=.5);q.add_argument("--tile",type=int);q.add_argument("--overlap",type=int,default=64)
        if name=="predict":q.add_argument("--fov")
        else:q.add_argument("--scope",choices=["fov","all"],default="fov");q.add_argument("--auc-bins",type=int)
    for q in sub.choices.values():q.add_argument("--device",default="cpu");q.add_argument("--threads",type=int,default=2)
    args=parser.parse_args()
    if args.threads<1:parser.error("threads must be positive")
    torch.set_num_threads(args.threads);{"train":train,"predict":predict,"evaluate":evaluate}[args.command](args)


if __name__=="__main__":main()
