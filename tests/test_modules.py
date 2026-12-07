import numpy as np
import pytest
import torch
from torch.nn import functional as F
from msrnet import MSRNet,ModelConfig
from msrnet.modules import warp_pixels,CAAM,NAM,RCAD
from msrnet.losses import signed_distance,VesselLoss

torch.set_num_threads(2)


def test_flow_identity_pixel_units_and_gradients():
    x=torch.arange(20,dtype=torch.float64).reshape(1,1,4,5).requires_grad_()
    flow=torch.zeros(1,2,4,5,dtype=torch.float64,requires_grad=True)
    torch.testing.assert_close(warp_pixels(x,flow),x,atol=1e-12,rtol=0)
    shift=flow.detach().clone();shift[:,0]=1
    expected=torch.cat((x[:,:,:,1:],x[:,:,:,-1:]),3)
    torch.testing.assert_close(warp_pixels(x,shift),expected,atol=1e-12,rtol=0)
    warp_pixels(x,flow).square().sum().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(flow.grad).all()


def test_coordinate_axes_and_normalization_weights():
    x=torch.randn(2,8,5,9)
    module=CAAM(8,reduction=4).eval();gh,gw=module.gates(x)
    assert gh.shape==(2,8,5,1) and gw.shape==(2,8,1,9)
    torch.testing.assert_close(module(x),x*gh*gw)
    nam=NAM(8).eval()
    with torch.no_grad():nam.norm.weight.copy_(torch.tensor([0.,-1.,2.,0.,1.,3.,0.,1.]))
    weights=nam.norm.weight.abs()/nam.norm.weight.abs().sum()
    torch.testing.assert_close(nam(x),x*(nam.norm(x)*weights[None,:,None,None]).sigmoid())
    with torch.no_grad():nam.norm.weight.zero_()
    assert torch.isfinite(nam(x)).all()


def test_recurrent_cell_uses_previous_state():
    torch.manual_seed(5);cell=RCAD(8).eval();skip=torch.rand(1,8,7,9)
    empty,flow=cell(None,skip);nonempty,_=cell(torch.ones(1,8,3,4),skip)
    assert flow.shape==(1,2,7,9) and flow.abs().max()==0
    assert not torch.allclose(empty,nonempty)


@pytest.mark.parametrize("shape",[(32,32),(35,51)])
def test_complete_five_output_model_and_gradients(shape):
    torch.manual_seed(5)
    model=MSRNet(ModelConfig(backbone="demo",channels=8,reduction=4))
    x=torch.rand(2,3,*shape);target=(torch.rand(2,1,*shape)>.7).float();valid=torch.ones_like(target)
    distance=torch.stack([torch.from_numpy(signed_distance(y[0].numpy()))[None] for y in target])
    output=model(x);assert len(model.decoder)==1 and len(output["stages"])==5
    assert output["logits"].shape==target.shape
    loss=VesselLoss()(output,target,valid,distance);loss["total"].backward()
    for name,p in model.named_parameters():
        assert p.grad is not None,name
        assert torch.isfinite(p.grad).all(),name


def test_boundary_transform_sign_and_five_stage_loss():
    target=np.zeros((7,7),np.uint8);target[2:5,2:5]=1
    distance=signed_distance(target)
    assert distance[3,3]==-1 and distance[2,3]==0 and distance[1,3]==1
    assert distance[1,1]==pytest.approx(np.sqrt(2))
    assert not signed_distance(np.zeros((5,5))).any() and not signed_distance(np.ones((5,5))).any()
    y=torch.from_numpy(target).float()[None,None];d=torch.from_numpy(distance)[None,None]
    valid=torch.ones_like(y);logits=torch.randn_like(y,requires_grad=True)
    value=VesselLoss()({"stages":[logits]*5},y,valid,d)["total"]
    expected=5*(.99*F.binary_cross_entropy_with_logits(logits,y)+.01*(logits.sigmoid()*d).mean())
    torch.testing.assert_close(value,expected)
    invalid=VesselLoss()({"stages":[logits]*5},y,torch.zeros_like(valid),d)["total"]
    assert invalid.item()==0;invalid.backward();assert torch.isfinite(logits.grad).all()
