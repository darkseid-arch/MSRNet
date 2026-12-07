"""Prepare binary vessel/FOV manifests and split source groups before augmentation."""
import argparse
import json
import os
from pathlib import Path
import random
import re

from msrnet.data import read_json


def write(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(rows,indent=2),encoding="utf-8")


def relative(path,output):return Path(os.path.relpath(Path(path).resolve(),Path(output).resolve().parent)).as_posix()


def manifest(args):
    images,masks,output=Path(args.images),Path(args.masks),Path(args.output)
    groups=read_json(args.groups) if args.groups else {};rows=[]
    for image in sorted(images.rglob("*")):
        if not image.is_file() or image.suffix.lower() not in {".png",".jpg",".jpeg",".tif",".tiff",".bmp",".ppm"}:continue
        key=image.relative_to(images);mask=masks/key.parent/(key.stem+args.mask_suffix+args.mask_extension)
        if not mask.is_file():raise ValueError(f"Missing vessel label: {mask}")
        group=groups.get(key.as_posix(),key.stem)
        if args.group_pattern:
            matched=re.search(args.group_pattern,key.stem)
            if matched is None:raise ValueError(f"Subject group expression did not match {key}")
            group=matched.group(1)
        row={"image":relative(image,output),"mask":relative(mask,output),"group":str(group)}
        if args.fovs:
            fov=Path(args.fovs)/key.parent/(key.stem+args.fov_suffix+args.fov_extension)
            if not fov.is_file():raise ValueError(f"Missing FOV: {fov}")
            row["fov"]=relative(fov,output)
        rows.append(row)
    if not rows:raise ValueError("No matching fundus images")
    write(output,rows);print(f"Saved {len(rows)} pairs")


def drive(args):
    for split_name,output_name in (("training","train_all"),("test","test")):
        folder=Path(args.root)/split_name;output=Path(args.output)/(output_name+".json");rows=[]
        for image in sorted((folder/"images").glob("*.tif")):
            key=image.stem.split("_")[0];mask=folder/"1st_manual"/(key+"_manual1.gif")
            fov=folder/"mask"/(key+"_"+split_name+"_mask.gif")
            if not mask.is_file() or not fov.is_file():raise ValueError(f"Missing DRIVE annotation or FOV for {image.name}")
            rows.append({"image":relative(image,output),"mask":relative(mask,output),"fov":relative(fov,output),"group":"drive_"+key})
        if not rows:raise ValueError(f"No DRIVE images under {folder}")
        write(output,rows);print(f"{output_name}: {len(rows)} images")


def rebased(rows,source,output):
    result=[]
    for row in rows:
        item=dict(row)
        for key in ("image","mask","fov"):
            if row.get(key):item[key]=relative(Path(source).resolve().parent/row[key],output)
        result.append(item)
    return result


def split(args):
    source=Path(args.manifest);rows=read_json(source);groups={}
    for row in rows:groups.setdefault(str(row.get("group",row["image"])),[]).append(row)
    if len(groups)<2 or not 0<args.val_fraction<1:raise ValueError("Need >=2 source groups and a fraction in (0,1)")
    keys=sorted(groups);random.Random(args.seed).shuffle(keys)
    n=min(len(keys)-1,max(1,round(len(keys)*args.val_fraction)))
    for name,selected in (("val",keys[:n]),("train",keys[n:])):
        output=Path(args.output)/(name+".json")
        selected_rows=[{**row,"group":key} for key in selected for row in groups[key]]
        write(output,rebased(selected_rows,source,output))


def folds(args):
    source=Path(args.manifest);rows=read_json(source);groups={}
    for row in rows:groups.setdefault(str(row.get("group",row["image"])),[]).append(row)
    if not 2<=args.folds<=len(groups):raise ValueError("Need 2 <= folds <= number of source groups")
    keys=sorted(groups);random.Random(args.seed).shuffle(keys)
    for index in range(args.folds):
        held=set(keys[index::args.folds])
        for name,chosen in (("test",held),("trainval_all",set(keys)-held)):
            output=Path(args.output)/f"fold_{index}"/(name+".json")
            selected=[{**row,"group":key} for key in keys if key in chosen for row in groups[key]]
            write(output,rebased(selected,source,output))


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    m=sub.add_parser("manifest")
    for name in ("images","masks","output"):m.add_argument("--"+name,required=True)
    m.add_argument("--mask-suffix",default="");m.add_argument("--mask-extension",default=".png")
    m.add_argument("--fovs");m.add_argument("--fov-suffix",default="");m.add_argument("--fov-extension",default=".png")
    m.add_argument("--groups");m.add_argument("--group-pattern")
    d=sub.add_parser("drive");d.add_argument("--root",required=True);d.add_argument("--output",required=True)
    for name in ("split","folds"):
        p=sub.add_parser(name);p.add_argument("--manifest",required=True);p.add_argument("--output",required=True);p.add_argument("--seed",type=int,default=42)
        if name=="split":p.add_argument("--val-fraction",type=float,default=.2)
        else:p.add_argument("--folds",type=int,default=4)
    p=sub.add_parser("demo");p.add_argument("--output",default="data/demo");p.add_argument("--count",type=int,default=10);p.add_argument("--size",type=int,default=96)
    args=parser.parse_args()
    if args.command=="demo":
        from msrnet.synthetic import write_demo_data
        print(write_demo_data(args.output,args.count,args.size))
    else:{"manifest":manifest,"drive":drive,"split":split,"folds":folds}[args.command](args)


if __name__=="__main__":main()
