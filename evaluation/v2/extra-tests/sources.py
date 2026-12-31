"""Strict reads of registered public objects. No listing, credentials, fallback or sparse fills."""
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import shutil
import time
import urllib.request
import urllib.error

import numpy as np
import tifffile
import numcodecs

S3 = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
ROOT = Path(__file__).resolve().parent
MAX_BYTES = 5_000_000_000
MAX_REQUESTS = 500
FLOOR = 15_000_000_000
# Masked CT chunks that the public archive does not store (404, fill_value 0). Listed before any run.
# V1's historical test also read them as zeros. Every other missing object still stops the run.
EMPTY = frozenset(S3 + 'PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr/0/' + k
                  for k in ('42/10/13', '43/10/13'))
LOCK = '457872730382a670d8b433ee1a215b22fc12ce2a88379d4b1c94d90ad31cc08d'


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, data):
    tmp = path.with_suffix('.pending')
    with tmp.open('w', encoding='utf8', newline='\n') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def manifest():
    raw = (ROOT/'locais-500.json').read_bytes()
    require(digest(raw) == LOCK, 'manifest mismatch')
    return json.loads(raw)


def v1_url(spec):
    return ('https://raw.githubusercontent.com/Caf3z1n/tight-sheets/' +
            spec['public_commit'] + '/weights/tight_sheets.pt')


def chunks(meta, origin, size=192):
    start = np.array(origin, dtype=int)
    side = np.asarray(size, dtype=int)
    c = np.array(meta['chunks'], dtype=int)
    require(np.all(start >= 0) and np.all(start + side <= meta['shape']), 'outside volume')
    return list(itertools.product(*(range(a, b+1) for a, b in zip(start//c, (start+side-1)//c))))


def chunk_key(spec, idx):
    return spec['prefix'] + spec['metadata'].get('dimension_separator', '.').join(map(str, idx))


def permitted(spec):
    urls = {v1_url(spec)}
    for prefix in spec['surfaces']:
        urls.update(S3 + prefix + axis + '.tif' for axis in 'zyx')
    for v in spec['volumes'].values():
        urls.add(S3+v['prefix']+'.zarray')
        for o in spec['t5']:
            urls.update(S3+chunk_key(v, i) for i in chunks(v['metadata'], o))
    return urls


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Store:
    """Single writer. All failures are terminal; never substitute a value."""
    def __init__(self, directory, allowed, deadline):
        self.root = Path(directory)
        self.root.mkdir(exist_ok=False)
        self.allowed = frozenset(allowed)
        self.deadline = deadline
        self.attempts = 0
        self.total = 0
        self.log = {}
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def check(self, reserve=0):
        require(time.monotonic() < self.deadline, 'deadline')
        require(self.total + reserve <= MAX_BYTES, 'byte limit')
        require(shutil.disk_usage(self.root).free >= FLOOR + reserve, 'disk reserve')

    def get(self, url, cap=128*1024**2, expected=None):
        require(url in self.allowed, 'unregistered input')
        key = digest(url.encode())
        path = self.root/key
        if key in self.log:
            data = path.read_bytes()
            require(digest(data) == self.log[key]['sha256'], 'cache corruption')
        else:
            require(self.attempts < MAX_REQUESTS, 'request limit')
            self.check()
            self.attempts += 1
            req = urllib.request.Request(url, headers={'Accept-Encoding': 'identity'})
            with self.http.open(req, timeout=60) as r:
                require(r.status == 200 and r.geturl() == url, 'unexpected response')
                n = int(r.headers['Content-Length'])
                require(0 < n <= cap, 'invalid length')
                self.check(n)
                data = r.read(n+1)
                self.total += len(data)
                require(len(data) == n, 'truncated response')
            with path.open('xb') as f:
                f.write(data)
            self.log[key] = dict(bytes=n, sha256=digest(data))
        if expected is not None:
            require(digest(data) == expected, 'wrong asset')
        return data


    def empty(self, url):
        """A registered absent chunk must answer 404 now; anything else stops the run."""
        require(url in self.allowed and url in EMPTY, 'unregistered empty chunk')
        key = digest(url.encode())
        if key not in self.log:
            require(self.attempts < MAX_REQUESTS, 'request limit')
            self.check()
            self.attempts += 1
            try:
                with self.http.open(urllib.request.Request(url), timeout=60):
                    pass
            except urllib.error.HTTPError as err:
                if err.code != 404:
                    raise
            else:
                raise RuntimeError('registered empty chunk now exists')
            self.log[key] = dict(bytes=0, absent=404)


class Grid:
    def __init__(self, store, spec):
        self.store = store
        self.spec = spec
        self.meta = json.loads(store.get(S3+spec['prefix']+'.zarray', 16384))
        require(self.meta == spec['metadata'], 'grid metadata mismatch')
        require(self.meta['dtype'] == '|u1' and self.meta['order'] == 'C'
                and not self.meta['filters'] and self.meta['zarr_format'] == 2, 'unsupported grid')
        self.codec = numcodecs.get_codec(self.meta['compressor']) if self.meta['compressor'] else None

    def array(self, origin, size=192):
        c = np.asarray(self.meta['chunks'])
        origin = np.array(origin)
        shape = np.broadcast_to(size, (3,))
        a = np.empty(tuple(shape), dtype=np.uint8)
        filled = 0
        for i in chunks(self.meta, origin, size):
            url = S3+chunk_key(self.spec, i)
            if url in EMPTY:
                require(self.meta['fill_value'] == 0, 'fill value')
                self.store.empty(url)
                raw = bytes(int(np.prod(c)))
            else:
                data = self.store.get(url)
                raw = self.codec.decode(data) if self.codec else data
            block = np.frombuffer(raw, np.uint8).reshape(tuple(c))
            base = c*i
            lo = np.maximum(origin, base)
            hi = np.minimum(origin+shape, base+c)
            def region(offset):
                return tuple(slice(x, y) for x, y in zip(lo-offset, hi-offset))
            a[region(origin)] = block[region(base)]
            filled += int(np.prod(hi-lo))
        require(filled == a.size, 'coverage')
        return a


def read_mesh(store, prefix):
    a = [tifffile.imread(io.BytesIO(store.get(S3+prefix+x+'.tif')), maxworkers=1) for x in 'zyx']
    g = np.stack(a, -1).astype('f4')
    require(g.ndim == 3 and np.isfinite(g).all() and (g[..., 0] > 0).any(), 'invalid mesh')
    return g


def private_weight(base):
    # The private Kaggle notebook output must be attached as input by the owner.
    files = [p for p in base.rglob('peso_ajuste.pt') if 'folhas-kaggle' in p.relative_to(base).parts[:-1]]
    require(len(files) == 1 and files[0].is_file(), 'attach exactly one folhas-kaggle/peso_ajuste.pt')
    return files[0]
