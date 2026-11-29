"""One-shot post-prediction access for the paired P12-A confirmation only."""
import hashlib
import json
import os
import socket
import sys
from pathlib import Path

ROOT=Path('/pscratch/sd/d/dkololgi/abacus/p12a_blind_v2_62190393')
CFG='46a53300003439e3e9af907d86a19507d8b71b32ca100337d0894e21924829fe'
PH=('ph018','ph019')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
    return h.hexdigest()
def context():
    if not (__debug__ and socket.gethostname().startswith('nid') and os.environ.get('SLURM_STEP_ID') and os.environ.get('P12_PAIRED_CONFIRMATION')=='62190393'):
        raise PermissionError('Not a registered blind scoring step')
    if digest(Path(__file__).resolve().parents[2]/'configs/p12a_lowz_blind_v2_freeze.json')!=CFG:
        raise PermissionError('Unrecognized evaluation contract')
    return ROOT/'predictions/BOTH_PHASES_FROZEN.json', ROOT/'truth'/('ACCESS_'+os.environ['SLURM_JOB_ID']+'.json')
def authorize():
    seal,ticket=context();s=json.loads(seal.read_text())
    expected={f'{ph}_{v}_{i}.npz' for ph in PH for v in ('v1','v2') for i in range(16)}
    assert s['freeze_sha256']==CFG and s['truth_accessed'] is False and set(s['artifacts'])==expected
    assert s['fields_sha256']==digest(ROOT/'inputs/FIELDS_READY.json')
    for file,h in s['artifacts'].items():assert digest(seal.parent/file)==h
    ticket.parent.mkdir(exist_ok=False)
    with ticket.open('x') as f:json.dump(dict(seal=digest(seal),contract=CFG),f)
def require(phase):
    if phase not in PH:raise PermissionError(phase)
    seal,ticket=context()
    if json.loads(ticket.read_text())!=dict(seal=digest(seal),contract=CFG):raise PermissionError('Unverified predictions')
    return ROOT/'truth'/phase/'backend_optimized_ngrid_2048_rsmooth_7'
if __name__=='__main__':authorize()
