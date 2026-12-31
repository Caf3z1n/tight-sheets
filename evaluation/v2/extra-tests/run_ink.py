"""Proof 2 alone. Proof 1 was completed and saved by the first run and is not repeated.
The reader is downloaded and exercised on noise before any geometry, scan or label is read."""
import concurrent.futures as cf
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from run_proofs import ink_dependencies
from sources import Store, manifest, private_weight, file_hash, require, save, v1_url, digest

# Weight fingerprint recorded by the run that completed proof 1.
V2_SHA256 = 'df45358955409a00631295614e2f822c06f3f73af0a19880d324c8e5f371820d'


def preflight(folder, deadline):
    """Reader only: delivery, hash, layout, seven passes on noise. No papyrus data at all."""
    ink_dependencies()
    import proof2
    began = time.monotonic()
    store = Store(folder, (), deadline)
    forward = proof2.reader(proof2.get_reader(store, proof2.sites.source()))
    noise = np.random.default_rng(0).integers(0, 255, (28, 128, 128), dtype='u1')
    for name in proof2.ARMS:
        out = forward(proof2.view(noise, np.zeros((128, 128))))
        require(out.shape == (128, 128), 'reader output')
    print('Reader ready: %d arms on noise in %.0f s' % (len(proof2.ARMS), time.monotonic()-began), flush=True)


def run(out, inputs, deadline):
    state = {'status': 'incomplete', 'stage': 'reader', 'proof1': 'completed in the first run, not repeated'}
    store = None
    try:
        require(out.is_dir() and (out/'started.json').is_file(), 'missing supervisor')
        with (out/'proofs.lock').open('x') as lock:
            lock.write('single execution\n')
        with tempfile.TemporaryDirectory(prefix='proofs-') as folder:
            preflight(Path(folder)/'preflight', deadline)
            import models
            import proof2
            import torch
            require(torch.cuda.device_count() == 2, 'two T4 devices required')
            torch.set_num_threads(4)
            state['stage'] = 'weights'
            spec = manifest()
            public = v1_url(spec)
            wanted = {public} | proof2.assets(proof2.sites.source(), proof2.registered()['sites'])
            store = Store(Path(folder)/'inputs', wanted, deadline)
            store.get(public, 25_000_000, spec['v1_sha256'])
            weight = private_weight(inputs)
            state['weights'] = {'v1': spec['v1_sha256'], 'v2': file_hash(weight)}
            require(state['weights']['v2'] == V2_SHA256, 'different V2 weight')
            v1 = models.load(store.root/digest(public.encode()), 'v1', 'cpu')
            v2 = [models.load(weight, 'v2', f'cuda:{i}') for i in range(2)]
            print('Weights ready', flush=True)
            state['proof2'] = proof2.run(store, (v1, v2), out, state)
            state.update(status='complete', stage='done')
    except Exception as err:
        state['error_class'] = type(err).__name__
        if state['stage'] == 'reader':
            # Nothing of the papyrus has been read at this stage.
            state['detail'] = str(err)[:300]
        if type(err) == RuntimeError and len(str(err)) < 160 and '/' not in str(err) and '\\' not in str(err):
            state['reason'] = str(err)
        print('Stopped at', state['stage'], type(err).__name__, state.get('reason', ''), flush=True)
    if store is not None:
        state['inputs'] = {'bytes': store.total, 'requests': store.attempts}
    save(out/'result.json', state)
    return state['status'] == 'complete'


if __name__ == '__main__':
    output = Path(sys.argv[1])
    if (output/'proofs.lock').exists():
        raise SystemExit('Already started. Do not repeat.')
    raise SystemExit(0 if run(output, Path('/kaggle/input'), float(sys.argv[2])) else 1)
