"""Small synthetic checks; no catalogue reads or scheduler actions."""
import copy
import unittest
import numpy as np
import torch
from workflows.sbi.p12_sampling_loader_v1 import structural, radial_density, SHELLS, parent_rows
from workflows.sbi.p12_sampling_model_v1 import Encoder, Posterior, ordered_theta, eigenvalues


class SamplingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_four_scoring_shells(self):
        self.assertEqual(SHELLS, (.01,.25,.35,.45,.55))
        np.testing.assert_array_equal(np.searchsorted(SHELLS,[.01,.15,.25,.35,.45,.549],'right')-1,[0,0,1,2,3,3])

    def test_parent_identity_join(self):
        np.testing.assert_array_equal(parent_rows([20,10,30],[10,30]),[1,2])
        with self.assertRaises(ValueError):parent_rows([20,10,30],[11])
        with self.assertRaises(ValueError):parent_rows([20,10,10],[10])

    def test_uniform_response_and_stale_arm(self):
        rng=np.random.default_rng(4)
        exp=np.ones((12,12,12))*8
        obs=exp*(1+rng.uniform(0,.5,exp.shape));mask=np.ones_like(exp)
        x,d=structural(obs,exp,mask,5)
        thin,td=structural(obs*.4,exp*.4,mask,5)
        stale,_=structural(obs*.4,exp,mask,5)
        np.testing.assert_allclose(x,thin,atol=1e-6)
        np.testing.assert_allclose(td,d*.4,rtol=1e-6)
        self.assertGreater(np.abs(stale[0]-x[0]).mean(),.5)

    def test_radial_response(self):
        edges=np.arange(121)*.005
        selection=dict(bin_edges=edges,density=[np.ones(120)])
        out=radial_density(selection,0,np.array([.2,.3,.4,.5,.6]))
        self.assertEqual(out[0],1.)
        self.assertEqual(out[3],.2)
        self.assertEqual(out[32],.3)
        self.assertEqual(out[100],.6)
        self.assertEqual(out[-1],1.)

    def test_ordered_roundtrip(self):
        y=torch.tensor([[-.5,.2,.7],[.1,.1001,2.]])
        torch.testing.assert_close(eigenvalues(ordered_theta(y)),y)
        with self.assertRaises(ValueError):ordered_theta(torch.zeros(1,3))

    def test_actual_unet_joint_gradient_and_frozen_control(self):
        # Minimum spatial shape with a nondegenerate bottleneck.
        enc=Encoder(base=2,features=4)
        flow=Posterior(features=4,hidden=8)
        x=torch.randn(1,2,16,16,16)
        pts=torch.zeros(1,1,1,3,3)
        before=copy.deepcopy(enc.state_dict())
        opt=torch.optim.Adam(list(enc.parameters())+list(flow.parameters()),lr=.001)
        h,loc=enc(x,pts)
        flow.loss(torch.randn(3,3),h,loc,torch.ones(3),1.).mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in enc.unet.parameters()))
        opt.step()
        self.assertTrue(any(not torch.equal(before[k],v) for k,v in enc.state_dict().items()))
        enc.zero_grad(set_to_none=True);enc.requires_grad_(False)
        frozen=copy.deepcopy(enc.state_dict())
        h,loc=enc(x,pts)
        flow.zero_grad();flow.loss(torch.randn(3,3),h,loc,torch.ones(3),1.).mean().backward()
        torch.optim.Adam(flow.parameters()).step()
        self.assertTrue(all(p.grad is None for p in enc.parameters()))
        self.assertTrue(all(torch.equal(frozen[k],v) for k,v in enc.state_dict().items()))

    def test_depth_only_scales_paired_draws(self):
        flow=Posterior(features=4,hidden=8)
        h=torch.randn(3,4);loc=torch.randn(3,3);noise=torch.randn(5,3,3)
        a=flow.draw(h,loc,torch.ones(3),1.,noise,steps=4)
        b=flow.draw(h,loc,torch.ones(3)*.25,1.,noise,steps=4)
        torch.testing.assert_close((a-loc)/flow.spread(torch.ones(3),1.),
                                  (b-loc)/flow.spread(torch.ones(3)*.25,1.))
        self.assertTrue((eigenvalues(b).diff(dim=-1)>0).all())

    def test_optimizer_restart(self):
        flow=Posterior(features=4,hidden=8);opt=torch.optim.Adam(flow.parameters())
        h=torch.randn(3,4);loc=torch.randn(3,3);truth=torch.randn(3,3)
        def step(model,optimizer,i):
            torch.manual_seed(42+i)
            optimizer.zero_grad()
            model.loss(truth,h,loc,torch.ones(3),1.).mean().backward();optimizer.step()
        step(flow,opt,0)
        state=copy.deepcopy((flow.state_dict(),opt.state_dict()))
        step(flow,opt,1)
        resumed=Posterior(features=4,hidden=8);resumed.load_state_dict(state[0])
        ropt=torch.optim.Adam(resumed.parameters());ropt.load_state_dict(state[1])
        step(resumed,ropt,1)
        for k,v in flow.state_dict().items():torch.testing.assert_close(v,resumed.state_dict()[k],rtol=0,atol=0)

if __name__=='__main__':unittest.main()
