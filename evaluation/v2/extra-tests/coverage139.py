"""Intersect the previously registered geometric census with annotation support only."""
import json
import struct
from collections import defaultdict
import numpy as np
from numcodecs import blosc
import sites
from sources import digest, require, ROOT, S3

CENSUS='5e431a645d07a1f01dbcccb4fc9060e08b518f18ecacbd89d4be9fb6acceed1b'


def crc32c(data):
    v=0xffffffff
    for b in data:
        v^=b
        for _ in range(8):
            v=(v>>1)^(0x82f63b78 if v&1 else 0)
    return v^0xffffffff


class Annotation:
    """Single-shard Zarr v3, checked index and explicit presence of every requested inner chunk."""
    def __init__(self,meta,data):
        outer=np.array(meta['chunk_grid']['configuration']['chunk_shape'])
        require(meta['data_type']=='uint8' and meta['zarr_format']==3 and meta['dimension_names']==['y','x']
                and np.all(outer>=meta['shape']) and (outer%512==0).all(),'annotation dimensions')
        codec,=meta['codecs']
        c=codec['configuration']
        require(codec['name']=='sharding_indexed' and c['chunk_shape']==[512,512]
                and c['index_location']=='end' and [q['name'] for q in c['codecs']]==['bytes','blosc']
                and [q['name']for q in c['index_codecs']]==['bytes','crc32c']
                and c['index_codecs'][0]['configuration']['endian']=='little','unknown shard')
        h,w=outer//512
        self.end=len(data)-h*w*16-4
        index=data[self.end:-4]
        require(self.end>=0 and crc32c(index)==struct.unpack('<I',data[-4:])[0],'shard CRC32C')
        self.index=np.frombuffer(index,'<u8').reshape(h,w,2)
        self.data=data

    def patch(self,item,mandatory=True):
        y,x=item['y'],item['x']
        require(y%128==x%128==0,'annotation alignment')
        a,n=map(int,self.index[y//512,x//512])
        if a==n==2**64-1 and not mandatory:
            return None  # absent supervision, not a negative label
        require(n>0 and 0<=a<a+n<=self.end,'missing or corrupt annotation subchunk')
        raw=blosc.decompress(self.data[a:a+n])
        arr=np.frombuffer(raw,dtype='u1').reshape(512,512)
        y%=512;x%=512
        return arr[y:y+128,x:x+128]>0


def prefix(case,kind):
    require(kind in ('inklabels','supervision'),'unknown annotation')
    return S3+case['label_prefix']+kind+'.zarr/0/'


def supports(spec,store):
    items={}
    for key,case in spec['cases'].items():
        p=prefix(case,'supervision')
        require(json.loads(store.get(p+'zarr.json'))==case['meta'],'supervision metadata')
        raw=store.get(p+'c/0/0')
        items[int(key)]=Annotation(case['meta'],raw)
    return items


def select(spec,grids,masks):
    raw=(ROOT/'geometria.json').read_bytes()
    require(digest(raw)==CENSUS,'unsealed census')
    rows=json.loads(raw)
    queues=defaultdict(list)
    for row in rows:
        queues[row['w']].append(row)
    selected=[]
    cache={}
    while len(selected)<12:
        before=len(selected)
        for w in sorted(queues):
            if len(selected)==12:break
            while queues[w]:
                item=queues[w].pop(0)
                if any(np.all(np.abs(np.subtract(item['o'],r['o']))<192)for r in selected):continue
                support=masks[w].patch(item,mandatory=False)
                if support is None or support[sites.TEST].sum()<256:continue
                if w not in cache:cache[w]=sites.setup(grids,w)
                ok=sites.full(*cache[w],item)[3]
                if (ok&support)[sites.TEST].sum()>=256:
                    selected.append(item)
                    break
        if before==len(selected):break
    return selected
