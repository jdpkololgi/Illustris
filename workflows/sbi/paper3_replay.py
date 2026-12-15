"""Replay Loa SGC member 0 with read-only observers on the accepted Heun states."""
import json
import os
from pathlib import Path
import sys

import h5py
import numpy as np
import lowz_confirmation_inputs as binding

folder = binding.BASE / "lowz_loa_response_61911856"
archive = folder / "SGC/predictions/draw_000"
inputs = binding.read(archive/"INPUTS.json")
runner = Path(__file__).with_name("lowz_loa_draw.py")
assert binding.sha(runner) == inputs["runner"]
output = binding.BASE / ("paper3_replay_" + os.environ["SLURM_JOB_ID"])
output.mkdir(exist_ok=False)
sys.argv = [str(runner), "density", "SGC", "0", str(folder/"RESPONSE_PREPARED.json"),
            inputs["response_manifest"]]
# Import the checksum-bound runner through its definitions, before its production write dispatch.
source, dispatch = runner.read_text().split("\nif stage=='density':\n")
assert "assert not dest.exists()" in dispatch
scope = {"__file__": str(runner), "__name__": "loa_replay"}
exec(compile(source,str(runner),"exec"),scope)
canvas = scope["canvas"]
coarse_run = scope["coarse_run"]
fine_run = canvas.integrate
project = canvas.project
chart = scope["p"].views.load_chart(scope["NORM"])
start = np.array([48, 160, 88])
size = np.array([96, 96, 4])
frames = {"coarse": [], "fine": []}


def capture(stage, step, state, geom):
    with h5py.File(archive/"density/FIELD.h5") as original:
        offset = (original.attrs["origin_mpc_h"]-scope["grid"]["origin_mpc_h"])/6.766
    np.testing.assert_allclose(offset,np.rint(offset),atol=1.e-5)
    factor = 4 if stage == "coarse" else 1
    index = (np.rint(offset).astype(int)+start)//factor - np.array(geom.origin)
    assert np.all(index>=0) and np.all(index+size//factor<=geom.shape)
    sl = tuple(slice(i,i+n) for i,n in zip(index,size//factor))
    values = state[(0,0,*sl)].detach().cpu().numpy().copy()
    assert step == len(frames[stage])
    frames[stage].append(values)
    np.save(output/f"{stage}_{step:02}.npy",values)
    print(stage,step,flush=True)


def coarse(model, stage, conditions, state, geometry, nfe):
    capture("coarse",0,state,geometry)
    return coarse_run(model,stage,conditions,state,geometry,nfe,
                      on_step=lambda step,x: capture("coarse",step,x,geometry))


def fine(model, conditions, noise, geom, nfe):
    # Frozen fine solver projects the initial state, then predictor and corrector in turn.
    calls = 0
    def observe(x):
        nonlocal calls
        result = project(x)
        if calls % 2 == 0:
            capture("fine",calls//2,result,geom)
        calls += 1
        return result
    canvas.project = observe
    try:
        result = fine_run(model,conditions,noise,geom,nfe)
        assert calls == nfe+1
        return result
    finally:
        canvas.project = project


scope["coarse_run"] = coarse
canvas.integrate = fine
scope["density"]("SGC",output/"density")
assert all(len(v)==33 for v in frames.values())
original = archive/"density/FIELD.h5"
assert binding.sha(original) == binding.read(archive/"density/COMPLETE.json")["field"]["sha256"]
with h5py.File(original) as old, h5py.File(output/"density/FIELD.h5") as new:
    for name in ("coverage","support","rho"):
        np.testing.assert_array_equal(new[name][:],old[name][:])
    np.testing.assert_array_equal(new.attrs["origin_mpc_h"],old.attrs["origin_mpc_h"])
cs = chart["coarse_logrho"]
meta = dict(archive=str(archive),start=start.tolist(),size=size.tolist(),endpoint_exact=True,
            coarse_mean=float(cs["mean"][0]),coarse_std=float(cs["std"][0]),
            fine_std=float(chart["fine_residual"]["std"][0]),inputs=inputs)
(output/"VERIFIED.json").write_text(json.dumps(meta,indent=2))
print("VERIFIED",output)

