import unittest

import torch

from workflows.abacus_tweb.lowz_litept import PatchBatchNorm1d


class PatchNormalizationTest(unittest.TestCase):
    def test_checkpoint_and_training_parity(self):
        original = torch.nn.BatchNorm1d(2, eps=0.001, momentum=0.01)
        fixed = PatchBatchNorm1d(2, eps=original.eps, momentum=original.momentum)
        fixed.load_state_dict(original.state_dict(), strict=True)
        patch = torch.tensor([[4., 2.], [1., 6.], [8., 3.]])
        torch.testing.assert_close(fixed(patch), original(patch))
        for key, value in original.state_dict().items():
            torch.testing.assert_close(fixed.state_dict()[key], value)

    def test_patch_statistics_without_evaluation_state_changes(self):
        layer = PatchBatchNorm1d(2).eval()
        layer.running_mean.fill_(12.)
        before = {k: v.clone() for k, v in layer.state_dict().items()}
        x = torch.tensor([[1., 2.], [3., 8.], [5., 3.]])
        expected = (x - x.mean(0)) / (x.var(0, unbiased=False) + layer.eps).sqrt()
        torch.testing.assert_close(layer(x), expected)
        torch.testing.assert_close(layer(x[:1]), (x[:1]-12.) / (1.+layer.eps)**0.5)
        for key, value in before.items():
            torch.testing.assert_close(layer.state_dict()[key], value)
