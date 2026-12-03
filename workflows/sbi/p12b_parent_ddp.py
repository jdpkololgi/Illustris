"""Checkpointed joint training on parent-view corrected P12 patches, one patch per rank."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from workflows.sbi.p12_sampling_loader_v1 import load_contract, structural, grid_coordinates
from workflows.sbi.p12_sampling_model_v1 import Encoder, Posterior, ordered_theta
from workflows.sbi.p12_sampling_train_v1 import arrays, save, sha, CONFIG, READ


class Parent:
    def __init__(self, loader):
        self.loader = loader
        self.weights = {}

    def patch(self, phase, core):
        loader = self.loader
        adapter = loader.field_adapter(phase)
        patch = adapter.extract(core, 56, ('counts', 'expected_counts', 'exposure_binary'), alignment_voxels=8)
        grid = adapter.manifest['caps'][('SGC', 'NGC')[int(patch.cap)]]
        x, depth = structural(*patch.values, grid['cell_mpc'])
        lo = np.maximum(0, (patch.core_start-48)//8*8) - patch.context_start
        hi = np.minimum(grid['shape'], ((patch.core_stop+55)//8)*8) - patch.context_start
        sl = tuple(slice(i,j) for i,j in zip(lo,hi))
        ids = patch.authoritative_parent_id
        truth = loader.targets_by_parent(phase)
        if phase not in self.weights:
            with np.load(loader.phase_records[phase]['inputs']['assignment']) as assignment:
                w = np.zeros(len(truth), dtype='f4')
                w[assignment['parent_node_id']] = loader.row_weights(phase)
                self.weights[phase] = w
        return dict(x=x[(slice(None),)+sl], depth=depth[sl], truth=truth[ids],
                    weight=self.weights[phase][ids],
                    points=grid_coordinates(patch.authoritative_frac_index_local-lo,depth[sl].shape,'cpu'))


class Joint(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = Encoder(config['unet_base'],config['latent_dimensions'])
        self.flow = Posterior(config['latent_dimensions'],config['head_hidden'])

    def forward(self,x,points,theta,depth,reference):
        features,location = self.encoder(x,points)
        return self.flow.loss(theta,features,location,depth,reference)


class Supervised(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = Encoder(config['unet_base'],config['latent_dimensions'])

    def forward(self,x,points,theta,depth,reference):
        _,location = self.encoder(x,points)
        return (location-theta).square().mean(-1)


def fit(loader, parent, output, rank, world, deadline, supervised=False):
    config = READ(CONFIG)
    binding = dict(source=sha(Path(__file__)),config=sha(CONFIG),world=world,
                   contract=sha(loader.root/'TRAINING_LOADER_READY.json'),
                   selection=sha(loader.root/'transforms/field/selection_manifest.json'),
                   seed=42, view='unmodified_parent')
    path = output/'checkpoint.pt'
    if supervised:
        binding['objective'] = 'p12a_supervised'
    state = torch.load(path,map_location='cpu',weights_only=False) if path.exists() else None
    # The first four-GPU segment used the identical update rule without an epoch cap.
    legacy = dict(binding, world=4, source='50243f8e6c37d2979bc3e4a1d76f496aaa70c559dbf5ab076c31ea65f02d5c92')
    if world==16 and state is None and not supervised:
        raise ValueError('16-rank continuation requires an existing checkpoint')
    if state and state['binding'] not in (binding, legacy):
        raise ValueError('resume binding mismatch')
    if state:
        transform = state['transform']
    else:
        samples = []
        depths = []
        for phase in loader.training_phases[rank::world]:
            cores = loader._array(phase,'training_core_id.npy')
            for core in np.random.default_rng(42+int(phase[2:])).choice(cores,2,replace=False):
                b = parent.patch(phase,int(core))
                samples.extend(ordered_theta(torch.tensor(b['truth'])).numpy()[::4])
                depths.extend(arrays(b,'cpu')[2].numpy()[::4])
        parts = [None]*world
        dist.all_gather_object(parts,(np.asarray(samples),np.asarray(depths)))
        y = np.concatenate([v[0] for v in parts])
        transform = (y.mean(0).tolist(), y.std(0).tolist(), float(np.median(np.concatenate([v[1] for v in parts]))))
    mean,std,reference = transform
    if reference<=0 or min(std)<=0 or not np.isfinite([*mean,*std,reference]).all():
        raise ValueError('invalid training transform')
    mean,std = (torch.tensor(v,device='cuda') for v in (mean,std))
    torch.manual_seed(42)
    network = Supervised(config) if supervised else Joint(config)
    model = DistributedDataParallel(network.cuda(),device_ids=[torch.cuda.current_device()])
    groups = [dict(params=network.encoder.parameters(),lr=config['encoder_learning_rate'])]
    if not supervised:
        groups.append(dict(params=network.flow.parameters(),lr=config['posterior_learning_rate']))
    optimizer = torch.optim.AdamW(groups,weight_decay=.0001)
    cursor = 0
    if state:
        model.module.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        cursor = state['cursor']
    epoch = 0
    refs = loader.training_epoch(seed=42,epoch=1)
    size = len(refs)
    objective_sum = torch.zeros((), dtype=torch.float64, device='cuda')
    window_updates = 0
    while cursor < 4 * size:
        if cursor//size+1 != epoch:
            epoch = cursor//size+1
            refs = loader.training_epoch(seed=42,epoch=epoch)
        active = min(world,size-cursor%size)
        ref = refs[cursor%size+min(rank,active-1)]
        b = parent.patch(ref.phase,ref.core_id)
        x,points,depth = arrays(b,'cuda')
        theta = (ordered_theta(torch.as_tensor(b['truth'],device='cuda',dtype=torch.float32))-mean)/std
        torch.manual_seed(42+cursor+rank)
        optimizer.zero_grad()
        loss = model(x,points,theta,depth,reference)
        weights = torch.as_tensor(b['weight'],device='cuda')
        loss = (loss*weights).sum()*ref.phase_objective_scale/loader.phase_records[ref.phase]['phase_weight_denominator']
        loss = loss*(world/active if rank<active else 0.)
        objective_sum += loss.detach()
        window_updates += 1
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'],error_if_nonfinite=True)
        optimizer.step()
        first = cursor==(state['cursor'] if state else 0)
        cursor += active
        stop = torch.tensor(int(time.time()>=deadline),device='cuda')
        dist.all_reduce(stop,op=dist.ReduceOp.MAX)
        if first:
            check = next(model.module.encoder.parameters()).detach().clone()
            dist.broadcast(check,0)
            if not torch.equal(check,next(model.module.encoder.parameters()).detach()):
                raise RuntimeError('rank weights disagree')
        if first or cursor%100<world or stop.item() or cursor%size==0:
            dist.all_reduce(objective_sum)
            if rank==0:
                save(dict(binding=binding,model=model.module.state_dict(),optimizer=optimizer.state_dict(),
                          transform=transform,cursor=cursor),path)
                if supervised and cursor%size==0:
                    os.link(path,output/f'epoch{epoch}.pt')
                print(json.dumps(dict(epoch=epoch,patches=cursor,patches_per_epoch=size,ranks=world,
                                      train_objective_mean=objective_sum.item()/(world*window_updates),
                                      window_updates=window_updates)),flush=True)
            objective_sum.zero_()
            window_updates = 0
        if stop.item():
            break


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--supervised',action='store_true')
    args=p.parse_args()
    rank=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    if dist.get_world_size() not in (4,16):
        raise ValueError('requires four or sixteen ranks')
    args.output.mkdir(parents=True,exist_ok=True)
    with load_contract('full') as loader:
        fit(loader,Parent(loader),args.output,dist.get_rank(),dist.get_world_size(),int(os.environ['P12_DEADLINE']),args.supervised)
    dist.barrier()
    dist.destroy_process_group()

if __name__=='__main__':
    main()
