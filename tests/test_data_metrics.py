import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import torch

import prepare_data
from msrnet.data import VesselDataset,read_mask,validate_disjoint
from msrnet.metrics import VesselMetrics
from msrnet.model import VGGEncoder
from msrnet.synthetic import write_demo_data


def test_dataset_fov_augmentation_and_overlap(tmp_path):
    root=write_demo_data(tmp_path/"data",size=40)
    train=VesselDataset(root/"train.json",32,True);val=VesselDataset(root/"val.json",32)
    validate_disjoint(train,val)
    x,y,v,d,meta=train[0]
    assert x.shape==(3,32,32) and y.shape==v.shape==d.shape==(1,32,32)
    assert set(y.unique().tolist())<= {0.,1.} and set(v.unique().tolist())<={0.,1.}
    assert not (y*(1-v)).any() and torch.isfinite(d).all()
    with pytest.raises(ValueError,match="share"):validate_disjoint(train,train)
    Image.fromarray(np.full((4,4),7,np.uint8)).save(tmp_path/"invalid.png")
    with pytest.raises(ValueError,match="values"):read_mask(tmp_path/"invalid.png")


def test_source_group_splits_and_four_folds(tmp_path):
    rows=[{"image":f"images/{subject}_{eye}.png","mask":f"masks/{subject}_{eye}.png","group":str(subject)} for subject in range(8) for eye in ("L","R")]
    manifest=tmp_path/"pairs.json";manifest.write_text(json.dumps(rows))
    prepare_data.split(argparse.Namespace(manifest=manifest,output=tmp_path/"split",seed=42,val_fraction=.25))
    train=json.loads((tmp_path/"split/train.json").read_text());val=json.loads((tmp_path/"split/val.json").read_text())
    assert not {x['group'] for x in train}&{x['group'] for x in val}
    prepare_data.folds(argparse.Namespace(manifest=manifest,output=tmp_path/"folds",seed=42,folds=4))
    subjects=[]
    for i in range(4):
        held=json.loads((tmp_path/f"folds/fold_{i}/test.json").read_text())
        remaining=json.loads((tmp_path/f"folds/fold_{i}/trainval_all.json").read_text())
        assert not {x['group'] for x in held}&{x['group'] for x in remaining}
        subjects.extend({x['group'] for x in held})
    assert sorted(subjects)==list(map(str,range(8)))


@pytest.mark.parametrize("bins",[None,10])
def test_metrics_auc_ties_and_fov(bins):
    p=np.array([[.1,.5],[.5,.9]],np.float32);y=np.array([[0,1],[0,1]],np.uint8)
    metric=VesselMetrics(.5,bins);metric.update(p,y);r=metric.results()
    assert r['Acc']==.75 and r['Se']==1 and r['Sp']==.5 and r['F1']==.8
    assert r['MCC']==pytest.approx(1/np.sqrt(3)) and r['AUC']==pytest.approx(.875)
    metric=VesselMetrics(.5,bins);metric.update(p,y,np.array([[1,1],[0,1]]));r=metric.results()
    assert r['Acc']==1 and r['valid_pixels']==3
    single=VesselMetrics(auc_bins=bins);single.update(np.zeros((2,2)),np.zeros((2,2)))
    assert single.results()['AUC'] is None and single.results()['Se'] is None


def test_strict_vgg_encoder_import(tmp_path):
    encoder=VGGEncoder('demo');state={'features.'+key:value for key,value in encoder.features.state_dict().items()}
    torch.save({'state_dict':state},tmp_path/"encoder.pt")
    loaded=VGGEncoder('demo');loaded.load_pretrained(tmp_path/"encoder.pt")
    for key,value in encoder.features.state_dict().items():torch.testing.assert_close(value,loaded.features.state_dict()[key])


def test_drive_adapter_keeps_official_split_and_first_observer(tmp_path):
    root=tmp_path/'DRIVE'
    for split,key in [('training','21'),('test','01')]:
        for name in ('images','1st_manual','mask'):(root/split/name).mkdir(parents=True,exist_ok=True)
        Image.new('RGB',(40,32),(100,60,20)).save(root/split/'images'/f'{key}_{split}.tif')
        Image.new('L',(40,32),255).save(root/split/'1st_manual'/f'{key}_manual1.gif')
        Image.new('L',(40,32),255).save(root/split/'mask'/f'{key}_{split}_mask.gif')
    prepare_data.drive(argparse.Namespace(root=root,output=root/'manifests'))
    train=VesselDataset(root/'manifests/train_all.json',32);test=VesselDataset(root/'manifests/test.json',32)
    validate_disjoint(train,test)
    assert train.masks[0].name=='21_manual1.gif' and test.fovs[0].name=='01_test_mask.gif'
