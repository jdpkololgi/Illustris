"""Small tensor checks only; these are not training or calibration evidence."""
import os
os.environ.setdefault('GRAPHWEB_CFM_DATA_CONFIG','configs/e2e_coupled_data_lowz_20261029.json')
import unittest
import copy
import json
import tempfile
from pathlib import Path
import torch
from torch import nn
from workflows.sbi.cfm_sampling_model_v2 import (
    View, packed, depth_gain, training_targets, Stage, stage_canvas)
from workflows.sbi.e2e_vdm_context_models import block_mean, replicate, decode_density
from workflows.sbi.e2e_global_canvas import Geometry
from workflows.sbi.cfm_sampling_train_v2 import train_step,save_checkpoint,validated_receipt,fit_depth_reference,sha256


class Velocity(nn.Module):
    def __init__(self):
        super().__init__();self.weight=nn.Parameter(torch.tensor(.1))
    def schedule(self,t):return t
    def forward(self,z,t,condition):return z*self.weight


class TinyStage(Stage):
    """Exercise the production loss/canvas without allocating production U-Nets."""
    def __init__(self):
        nn.Module.__init__(self);self.stage='coarse';self.flow=Velocity()
        self.location=nn.Conv3d(2,1,1);self.register_buffer('depth_ref',torch.tensor(2.))
    def parts(self,local,wide,coarse_log=None):
        if coarse_log is not None:raise ValueError('matter conditioning')
        return packed(wide),self.location(wide.structural),depth_gain(wide.depth,self.depth_ref)


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(17)
        self.x=torch.cat([torch.randn(1,1,4,4,4),torch.ones(1,1,4,4,4)],1)
        self.v=View(self.x,torch.ones(1,1,4,4,4))

    def test_redaction_and_depth(self):
        deep=View(self.x,self.v.depth*100)
        self.assertTrue(torch.equal(packed(self.v),packed(deep)))
        self.assertEqual(torch.count_nonzero(packed(self.v)[:,2:]),0)
        m=TinyStage();_,a,g=m.parts(self.v,self.v);_,b,h=m.parts(deep,deep)
        self.assertTrue(torch.equal(a,b));self.assertTrue((g>h).all())
        # Explicit depth does change physical-space mean after exponentiation.
        noise=torch.stack([-torch.ones_like(a),torch.ones_like(a)])
        self.assertFalse(torch.allclose((a+g*noise).exp().mean(0),(b+h*noise).exp().mean(0)))

    def test_target_roundtrip(self):
        rho=torch.randn(1,1,8,8,8,dtype=torch.float64).exp()
        mass=block_mean(rho);logmass,u=training_targets(rho,mass)
        gain=replicate(depth_gain(mass,2.));loc=u*.3
        residual=(u-loc)/gain
        out=decode_density(logmass.exp(),loc+gain*residual)
        torch.testing.assert_close(out,rho,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(block_mean(out),mass,rtol=1e-12,atol=1e-12)

    def test_training_gradients(self):
        m=TinyStage();loss=m.objective(self.v,self.v,torch.randn_like(self.v.depth),
                                     noise=torch.ones_like(self.v.depth),t=torch.tensor([.4]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for p in m.parameters():
            self.assertIsNotNone(p.grad);self.assertTrue(torch.isfinite(p.grad).all())
        m.eval()
        with self.assertRaises(ValueError):m.objective(self.v,self.v,self.v.depth)

    def test_shared_overlap(self):
        m=TinyStage().eval();noise=torch.randn_like(self.v.depth)
        one=Geometry(((0,0,0),),(4,4,4),(0,0,0),(4,4,4))
        two=Geometry(((0,0,0),(0,0,0)),one.shape,one.origin,one.window)
        a,_=stage_canvas(m,[(self.v,self.v)],noise,one,nfe=4)
        b,w=stage_canvas(m,[(self.v,self.v)]*2,noise,two,nfe=4)
        torch.testing.assert_close(a,b);self.assertTrue((w==2).all())

    def test_update_ema_and_exclusive_checkpoint(self):
        m=TinyStage();ema=copy.deepcopy(m).eval().requires_grad_(False)
        opt=torch.optim.AdamW(m.parameters(),lr=.001)
        before=m.flow.weight.detach().clone()
        loss=train_step(m,ema,opt,(self.v,self.v,self.v.depth,self.v.depth),
                        noise=torch.ones_like(self.v.depth),t=torch.tensor([.4]))
        self.assertGreater(loss,0);self.assertFalse(torch.equal(before,m.flow.weight))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'new.pt';binding={'model_schema':'cfm-sampling-model-v2'}
            save_checkpoint(p,m,ema,opt,1,binding)
            with self.assertRaises(FileExistsError):save_checkpoint(p,m,ema,opt,1,binding)

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):depth_gain(-self.v.depth,2.)
        with self.assertRaises(ValueError):packed(View(self.x*float('nan'),self.v.depth))
        with self.assertRaises(ValueError):training_targets(-self.v.depth,self.v.depth)

    def test_wide_mass_aggregation_at_edge(self):
        import numpy as np
        from workflows.sbi.cfm_sampling_smoke_v2 import Aggregated
        raw=np.ones((9,8,7),dtype='f4')
        coarse=Aggregated(raw)
        self.assertEqual(coarse.shape,(3,2,2))
        summed=coarse[(slice(0,3),slice(0,2),slice(0,2))]
        self.assertEqual(float(summed.sum()),float(raw.sum()))
        self.assertEqual(float(summed[-1,-1,-1]),12.)
        geometry=Aggregated(raw,average=True)[(slice(0,3),slice(0,2),slice(0,2))]
        np.testing.assert_array_equal(summed/64,geometry)

    def test_reference_rejects_development_and_empty_panel(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'dev.json').write_text(json.dumps(dict(schema='cfm-sampling-training-v2',phase='ph006')))
            with self.assertRaises(PermissionError):validated_receipt(p/'dev.json')
            (p/'gate.json').write_text(json.dumps(dict(passed=True)))
            (p/'panel.json').write_text(json.dumps(dict(samples=[])))
            with self.assertRaises(ValueError):
                fit_depth_reference([],p/'ref.json',p/'gate.json',p/'panel.json')
            self.assertFalse((p/'ref.json').exists())

    def test_reference_full_panel_observations_only(self):
        import numpy as np
        phases=json.loads(Path('configs/shared_phase_policy_20261027.json').read_text())['training']
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);paths=[];samples=[]
            for phase in phases:
                for cap,depth in [('NGC',2.),('SGC',4.)]:
                    stem=phase+'_'+cap;payload=p/(stem+'.npz')
                    # No truth keys exist: fitting must read observations only.
                    np.savez(payload,local_depth=np.full((1,2,2,2),depth),
                             wide_depth=np.full((1,2,2,2),2*depth),
                             local_structure=np.ones((2,2,2,2)),wide_structure=np.ones((2,2,2,2)))
                    r=dict(schema='cfm-sampling-training-v2',phase=phase,cap=cap,pair_id=stem,view_bit=0,
                           selection_omitted_phase=phase,selection_fit_phases=[s for s in phases if s!=phase],
                           payload=dict(path=str(payload),sha256=sha256(payload)))
                    r.update({k:'0'*64 for k in ('view_manifest_sha256','window_sha256','selection_sha256','target_sha256')})
                    receipt=p/(stem+'.json');receipt.write_text(json.dumps(r));paths.append(receipt)
                    samples.append(dict(phase=phase,cap=cap,pair_id=stem))
            (p/'gate.json').write_text(json.dumps(dict(passed=True)))
            (p/'panel.json').write_text(json.dumps(dict(samples=samples)))
            result=fit_depth_reference(paths,p/'reference.json',p/'gate.json',p/'panel.json')
            self.assertEqual(result['reference'],dict(coarse=6.,fine=3.))
            with self.assertRaises(ValueError):
                fit_depth_reference(paths[:-1],p/'bad.json',p/'gate.json',p/'panel.json')


if __name__=='__main__':unittest.main()
