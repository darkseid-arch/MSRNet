import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image
import pytest
import torch

import run
from msrnet.synthetic import write_demo_data
from msrnet.checkpoint import load_model

ROOT=Path(__file__).resolve().parents[1]


def test_training_exact_resume_original_size_and_evaluation(tmp_path,monkeypatch):
    data=write_demo_data(tmp_path/"data",count=6,size=32)
    config=json.loads((ROOT/"configs/cpu.json").read_text());config['training'].update(epochs=2,size=32)
    cfg=tmp_path/"config.json";cfg.write_text(json.dumps(config))
    args=argparse.Namespace(config=cfg,train=data/"train.json",val=data/"val.json",epochs=None,batch_size=None,
                            workers=0,device='cpu',output=tmp_path/"continuous",resume=None,encoder_weights=None)
    run.train(args);complete=torch.load(args.output/"last.pt",weights_only=True)
    args.output=tmp_path/"resumed";save=run.atomic_save
    class Interrupted(Exception):pass
    def interrupt(value,path):
        save(value,path)
        if Path(path).name=='last.pt':raise Interrupted()
    with monkeypatch.context() as patch:
        patch.setattr(run,'atomic_save',interrupt)
        with pytest.raises(Interrupted):run.train(args)
    args.resume=args.output/"last.pt";run.train(args)
    resumed=torch.load(args.resume,weights_only=True)
    assert complete['epoch']==resumed['epoch']==1
    for key,value in complete['model'].items():torch.testing.assert_close(value,resumed['model'][key],rtol=0,atol=0,msg=key)
    image=tmp_path/"rectangular.png";Image.new('RGB',(51,37),(140,65,25)).save(image)
    run.predict(argparse.Namespace(checkpoint=args.resume,device='cpu',image=image,size=32,tile=32,overlap=8,
                                   fov=None,threshold=.5,output=tmp_path/"prediction"))
    probability=np.load(tmp_path/"prediction/probability.npy")
    assert probability.shape==(37,51) and np.isfinite(probability).all() and probability.min()>=0 and probability.max()<=1
    evaluation=argparse.Namespace(checkpoint=args.resume,device='cpu',manifest=data/"test.json",size=32,
                                 tile=None,overlap=8,threshold=.5,scope='fov',auc_bins=None,output=tmp_path/"evaluation")
    run.evaluate(evaluation);r=json.loads((tmp_path/"evaluation/metrics.json").read_text())
    assert r['metrics']['valid_pixels']>0 and 0<=r['metrics']['AUC']<=1
    rows=json.loads((data/"test.json").read_text());[row.pop('fov') for row in rows];(data/"no_fov.json").write_text(json.dumps(rows))
    evaluation.manifest=data/"no_fov.json"
    with pytest.raises(ValueError,match='FOV evaluation'):run.evaluate(evaluation)


def test_demo_cli_and_checkpoint(tmp_path):
    subprocess.run([sys.executable,str(ROOT/'demo.py'),'--steps','1','--size','32','--output',str(tmp_path)],check=True,capture_output=True,text=True)
    document=(tmp_path/'MSRNet_Demo.html').read_text()
    assert all(f'id="{key}"' in document for key in ('stage','threshold','opacity','prediction','truthToggle'))
    assert '<script src=' not in document and 'https://' not in document
    model,state=load_model(tmp_path/'demo.pt');assert model.config.backbone=='demo'
