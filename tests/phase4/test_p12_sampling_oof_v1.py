import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock
import numpy as np
import torch
from workflows.sbi import p12_sampling_oof_v1 as oof


class OOFTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        loader=mock.MagicMock();loader.training_phases=('ph000','ph001')
        loader.__enter__.return_value=loader
        self.guard=mock.patch.object(oof,'load_contract',return_value=loader)
        self.guard.start();self.addCleanup(self.guard.stop)

    def receipt(self):
        checkpoint=self.root/'encoder.pt';checkpoint.write_bytes(b'fixture')
        cfg=oof.READ(oof.CONFIG)
        shards=[]
        for bit in range(10):
            p=self.root/f'view{bit}.npz'
            np.savez(p,ids=np.array([1,2,3]),prediction=np.arange(9).reshape(3,3)*.1,
                     theta=np.arange(9).reshape(3,3)*.2,depth=np.ones(3),
                     weight=np.ones(3),shell=np.array([0,1,3]))
            shards.append(dict(path=p.name,sha256=oof.sha(p),rows=3,core=1,view=bit))
        r=dict(schema='p12-sampling-oof-v1',phase='ph000',fit='omit_ph000',pilot=True,
               encoder_training_phases=['ph001'],checkpoint=str(checkpoint),
               checkpoint_sha=oof.sha(checkpoint),config_sha=oof.sha(oof.CONFIG),
               recipe_sha=oof.sha(oof.ROOT/cfg['shared_views']),shards=shards)
        p=self.root/'COMPLETE.json';p.write_text(json.dumps(r));return p,r

    def test_refuse_leak_and_partial_production(self):
        p,r=self.receipt()
        with self.assertRaises(ValueError):oof.receipts([p],False)
        r['encoder_training_phases'].append('ph000');p.write_text(json.dumps(r))
        with self.assertRaises(ValueError):oof.receipts([p],True)

    def test_assemble_fit_and_exact_resume(self):
        p,_=self.receipt();table=self.root/'table'
        oof.assemble(SimpleNamespace(receipts=[p],pilot=True,output=table))
        self.assertEqual(oof.READ(table/'COMPLETE.json')['rows'],30)
        def args(dst,updates,resume=False):
            return SimpleNamespace(table=table,pilot=True,device='cpu',batch=8,
                                   output=self.root/dst,updates=updates,resume=resume)
        oof.fit(args('whole',2));oof.fit(args('resumed',1));oof.fit(args('resumed',2,True))
        a=torch.load(self.root/'whole/posterior.pt',weights_only=False)
        b=torch.load(self.root/'resumed/posterior.pt',weights_only=False)
        self.assertEqual(a['cursor'],b['cursor'])
        for k,v in a['posterior'].items():torch.testing.assert_close(v,b['posterior'][k],rtol=0,atol=0)

    def test_refuse_unpaired_views(self):
        p,r=self.receipt();r['shards'].pop();p.write_text(json.dumps(r))
        with self.assertRaises(ValueError):
            oof.assemble(SimpleNamespace(receipts=[p],pilot=True,output=self.root/'bad'))
