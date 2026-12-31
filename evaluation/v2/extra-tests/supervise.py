"""Run inside the new private notebook after the input is attached."""
from pathlib import Path
import importlib.metadata
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time


def atomic(path, data):
    pending=path.with_suffix('.tmp')
    with pending.open('w',encoding='utf8')as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    pending.replace(path)


def supervise(start, package, destination, program='run_proofs.py'):
    end=start+6*3600-60
    result=destination/'result.json'
    env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
             PIP_DISABLE_PIP_VERSION_CHECK='1')
    modules=package/'deps'
    env['PYTHONPATH']=str(modules)
    def child(cmd, budget=6*3600):
        left=min(end-time.monotonic(),budget)
        if left<=0:
            raise TimeoutError
        p=subprocess.Popen(cmd,cwd=package,env=env,start_new_session=True)
        try:
            status=p.wait(timeout=left)
        except BaseException:
            os.killpg(p.pid,signal.SIGKILL)
            p.wait(timeout=10)
            raise
        if status:
            raise RuntimeError('worker stopped')
    def wheel(requirement):
        child([sys.executable,'-m','pip','--isolated','install','--quiet','--no-input',
               '--index-url','https://pypi.org/simple','--only-binary=:all:','--no-deps',
               '--no-cache-dir','--target',str(modules),requirement],300)
    try:
        if not Path('/kaggle/input').is_dir():
            raise RuntimeError('Kaggle required')
        # Pin the architecture library, retain Kaggle's own CUDA/PyTorch.
        arch=package/'architecture.txt'
        arch.write_text('dynamic-network-architectures==0.4.5 --hash=sha256:b0347f74b0078d5129215526ed58e9b37172c23f22d8636384008daccf8cbdd2\n')
        child([sys.executable,'-m','pip','--isolated','install','--quiet','--no-input',
               '--index-url','https://pypi.org/simple','--only-binary=:all:','--no-deps',
               '--require-hashes','--no-cache-dir','--target',str(modules),'-r',str(arch)],300)
        for name in ('numcodecs','tifffile','imagecodecs'):
            if not importlib.util.find_spec(name):
                wheel(name)
        child([sys.executable,'-B',program,str(destination),str(end-10)])
        if not result.is_file():
            raise RuntimeError('missing result')
    except BaseException as exc:
        if not result.exists():
            state=destination/'state.json'
            data=json.loads(state.read_bytes()) if state.exists() else {'stage':'environment'}
            data.update(status='incomplete',error_class=type(exc).__name__)
            atomic(result,data)
    data=json.loads(result.read_bytes())
    data['elapsed_seconds']=round(time.monotonic()-start,2)
    atomic(result,data)
    print(json.dumps(data,allow_nan=False))
    if data['status']!='complete':
        raise RuntimeError('Incomplete. Keep partial results. Do not start again.')
