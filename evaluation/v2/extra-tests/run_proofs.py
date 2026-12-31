"""Kaggle only. The notebook supervisor owns the hard wall-clock deadline."""
import concurrent.futures as cf
import importlib.util
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import time
import urllib.error

import numpy as np
import models
import proof1
from sources import (S3, Store, Grid, manifest, permitted, private_weight, file_hash,
                     read_mesh, require, save, v1_url, digest, ROOT)


def work(store, inputs, out, state, pool):
    import torch
    spec = manifest()
    require(torch.cuda.device_count()==2 and all('T4' in torch.cuda.get_device_name(i) for i in range(2)),
            'two T4 devices required')
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    state['stage']='weights'
    weight = private_weight(inputs)
    public = v1_url(spec)
    store.get(public, 25_000_000, spec['v1_sha256'])
    state['weights'] = {'v1':spec['v1_sha256'], 'v2':file_hash(weight)}
    state['versions'] = {'torch':str(torch.__version__), 'numpy':np.__version__}
    # Match V1's published CPU bfloat16 pass. One V2 replica per T4, disjoint blocks.
    v1 = models.load(store.root/digest(public.encode()), 'v1', 'cpu')
    v2 = [models.load(weight,'v2',f'cuda:{i}')for i in range(2)]
    state['stage']='geometry'
    grids = [read_mesh(store, k) for k in spec['surfaces']]
    rays = proof1.reference(grids,spec['t5'])
    del grids
    state['registered_blocks']=proof1.inventory(rays)
    state['stage']='inputs'
    save(out/'state.json',state)
    ct = Grid(store,spec['volumes']['ct'])
    m7 = Grid(store,spec['volumes']['m7'])
    # Verify all requests and decoding before the first forward pass.
    for o in rays:
        ct.array(o)
        m7.array(o)
    require(len(store.log)==len(permitted(spec)),'unverified objects')
    save(out/'receipts-1.json',store.log)
    state['stage']='proof1'
    state['inputs']={'bytes':store.total,'requests':store.attempts}
    save(out/'state.json',state)
    results=[]
    origins=list(rays)
    for start in range(0,len(origins),2):
        store.check()
        batch=origins[start:start+2]
        blocks=[(ct.array(o),m7.array(o)>0)for o in batch]
        futures=[pool.submit(models.predict,v2[i],*blk) for i,blk in enumerate(blocks)]
        for i,o in enumerate(batch):
            store.check()
            m2=futures[i].result()
            m1=models.predict(v1,*blocks[i])
            masks={'m7':blocks[i][1],'v1':m1,'v2':m2}
            item=dict(origin_zyx=list(o),counts=proof1.measure(masks,rays[o]))
            save(out/('proof1-%02d.json'%(start+i)),item)
            results.append(item)
            state['completed_1']=len(results)
            save(out/'state.json',state)
            print('Proof 1: %d/24'%len(results),flush=True)
    state['proof1']=proof1.report(results,spec['t5'])
    save(out/'proof1.json',state['proof1'])
    return v1,v2


def ink_dependencies():
    # Called only after proof1.json is closed. An optional reader install
    # must not be a precondition for running the independent surface proof.
    # 1.23.2, and possibly the host's own copy, has no CPU kernel for the reader's 3D integer
    # convolutions. 1.29.0 has it, checked against exact arithmetic. Always use this one version.
    deps=ROOT/'reader-deps'
    needed=[k for k in ('flatbuffers','coloredlogs','humanfriendly') if not importlib.util.find_spec(k)]
    subprocess.run([sys.executable,'-m','pip','--isolated','install','--quiet','--no-input',
                    '--index-url','https://pypi.org/simple','--only-binary=:all:','--no-deps',
                    '--no-cache-dir','--target',str(deps),'onnxruntime==1.29.0',*needed],
                   check=True,timeout=300)
    sys.path.insert(0,str(deps))
    import onnxruntime
    require(onnxruntime.__version__=='1.29.0','reader runtime')


def run(out,inputs,deadline):
    state={'status':'incomplete','stage':'setup','completed_1':0}
    store=None
    try:
        require(out.is_dir() and (out/'started.json').is_file(),'missing supervisor')
        with (out/'proofs.lock').open('x')as lock:
            lock.write('single execution\n')
        with tempfile.TemporaryDirectory(prefix='proofs-') as folder, cf.ThreadPoolExecutor(max_workers=2) as pool:
            store=Store(Path(folder)/'inputs',permitted(manifest()),deadline)
            nets=work(store,inputs,out,state,pool)
            state['stage']='proof2-setup'
            save(out/'state.json',state)
            ink_dependencies()
            import proof2
            store.allowed=store.allowed|proof2.assets(proof2.sites.source(),proof2.registered()['sites'])
            require(len(store.allowed)+4<=500,'budget for second proof')
            state['proof2']=proof2.run(store,nets,out,state)
            state.update(status='complete',stage='done')
    except Exception as err:
        state['error_class']=type(err).__name__
        if isinstance(err,urllib.error.HTTPError):
            state['http_status']=err.code
        if type(err)==RuntimeError and len(str(err))<120 and '/' not in str(err) and '\\' not in str(err):
            state['reason']=str(err)
    if store is not None:
        state['inputs']={'bytes':store.total,'requests':store.attempts}
    save(out/'result.json',state)
    return state['status']=='complete'


if __name__=='__main__':
    output=Path(sys.argv[1])
    if (output/'proofs.lock').exists():
        raise SystemExit('Already started. Do not repeat.')
    raise SystemExit(0 if run(output,Path('/kaggle/input'),float(sys.argv[2])) else 1)
