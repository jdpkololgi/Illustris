"""Paired parent-view development loss for the first P12-B segment."""
import json
import os
from pathlib import Path
import numpy as np
import torch
from workflows.sbi.p12b_parent_ddp import Joint, CONFIG, READ, arrays, ordered_theta


@torch.inference_mode()
def main():
    root = Path(os.environ['P12_RUN'])
    torch.set_num_threads(16)
    states = [torch.load(root/name, map_location='cpu', weights_only=False)
              for name in ('loss_probe_early.pt', os.environ.get('P12_PROBE_CHECKPOINT','loss_probe_later.pt'))]
    assert states[0]['binding'] == states[1]['binding']
    assert states[0]['cursor'] < states[1]['cursor']
    assert states[0]['transform'] == states[1]['transform']
    mean, std, reference = states[0]['transform']
    torch.manual_seed(42)
    model = Joint(READ(CONFIG)).eval()
    inputs = sorted((root.parent/'p12_sampling_checks_v1/62433423').glob('ph006*view0_known.npz'))
    assert len(inputs)==2
    for state in [None, *states]:
        if state:
            model.load_state_dict(state['model'])
        scores = []
        for path in inputs:
            with np.load(path) as data:
                batch = dict(data)
            batch['points'] = torch.tensor(batch['points'])
            x, points, depth = arrays(batch,'cpu')
            h, loc = model.encoder(x,points)
            theta = (ordered_theta(torch.tensor(batch['truth']).float())-torch.tensor(mean))/torch.tensor(std)
            weight = torch.tensor(batch['weight'])
            for seed in range(16):
                torch.manual_seed(20261202+seed)
                loss = model.flow.loss(theta,h,loc,depth,reference)
                scores.append(float((weight*loss).sum()/weight.sum()))
        vals = np.reshape(scores,(2,16)).mean(axis=1)
        print(json.dumps(dict(patches=state['cursor'] if state else 0,
                              sgc=vals[0],ngc=vals[1],equal_cap=vals.mean())),flush=True)


if __name__=='__main__':
    main()
