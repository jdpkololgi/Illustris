import unittest
import numpy as np
from workflows.sbi.cfm_sampling_views_v1 import membership
from workflows.sbi.cfm_sampling_response_v1 import structure,depth_mix,probability

class Pilot(unittest.TestCase):
    def test_views(self):
        z=np.arange(.0005,.6,.001); ids=np.arange(len(z))
        bits,q,s=membership(ids,z,'ph006','NGC')
        np.testing.assert_equal(q.sum(1)[1:],q[1].sum())
        for i in range(9):
            pick=(bits&(2<<i))!=0
            np.testing.assert_array_equal(np.bincount(s[pick&(s>=0)&(s<5)],minlength=5),q[1+i%3])
        self.assertTrue(np.all(bits[(s<0)|(s>=5)]==1023))
        np.testing.assert_equal(probability(np.array([.009,.01,.15,.549,.55]),np.arange(5)/5),[1,0,.2,.8,1])
    def test_boundary(self):
        e=np.ones((32,32,32));e[:12]=0
        for f in (1,4):
            x,v,b=structure(2*e,e,e,3.383,f)
            self.assertTrue(v.any() and (~v).any());np.testing.assert_allclose(x[v],1)
            xx,vv,_=structure(e,e/2,e,3.383,f)
            np.testing.assert_allclose(x,xx);np.testing.assert_array_equal(v,vv)
    def test_depth(self):
        # Mean preservation requires centred physical residuals, not just a separate channel.
        x=np.array([.5,1.5])
        shallow=depth_mix(1,x,.2,1);deep=depth_mix(1,x,5,1)
        self.assertGreater(shallow.std(),deep.std());self.assertEqual(shallow.mean(),deep.mean())
        self.assertNotEqual(np.exp(shallow).mean(),np.exp(deep).mean())
        self.assertNotEqual(depth_mix(1,x+.1,.2,1).mean(),depth_mix(1,x+.1,5,1).mean())
