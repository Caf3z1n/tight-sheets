"""Build the geometric census first. No reader, prediction array or annotation access."""
import json
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates, minimum_filter
from sources import ROOT, require, digest, read_mesh

PIN='7fee20f811d371dbeb7c3643d7b761e9ab932287ec6f22bcc04b4e17a69c9e0d'
PITCH=20
SIDE=128
TEST=np.s_[16:112,16:112]


def source():
    raw=(ROOT/'fontes-139.json').read_bytes()
    require(digest(raw)==PIN,'ink sources mismatch')
    return json.loads(raw)


def surfaces(store, spec):
    data={}
    for w,r in spec['surfaces'].items():
        g=read_mesh(store,r['prefix'])
        for name,expected in zip('zyx',r['digests'],strict=True):
            url='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'+r['prefix']+name+'.tif'
            require(store.log[digest(url.encode())]['sha256']==expected,'changed sheet reference')
        if w in spec['cases']:
            case=spec['cases'][w]
            require([x*PITCH for x in g.shape[:2]]==case['meta']['shape']==case['grid']['metadata']['shape'][1:]
                    and np.allclose(np.array(r['scale'])*PITCH,1.),'label coordinates')
        data[int(w)]=g
    return data


class GridSurface:
    def __init__(self,g):
        self.grid=g.astype('f8')
        valid=(g>0).all(2)
        raw=np.cross(*np.gradient(self.grid,axis=(0,1)))
        mag=np.linalg.norm(raw,axis=-1)
        self.ok=(minimum_filter(valid,3,mode='constant')&(mag>1))
        self.normal=raw/np.maximum(mag[...,None],1)
        # A fold can cancel interpolated normals even when no vertices are empty.
        # Require all four directions to lie in one open hemisphere with
        # projection above 0.5, so every convex combination is well defined.
        ns=[self.normal[:-1,:-1],self.normal[1:,:-1],self.normal[:-1,1:],self.normal[1:,1:]]
        avg=sum(ns)
        size=np.linalg.norm(avg,axis=-1)
        for n in ns:
            self.ok[:-1,:-1] &= (n*avg).sum(-1)>.5*size

    def fits(self,y,x):
        a,b=y//PITCH,x//PITCH
        c,d=(y+127)//PITCH+2,(x+127)//PITCH+2
        return c<=len(self.ok) and d<=self.ok.shape[1] and self.ok[a:c,b:d].all()

    def sample(self,y,x,axis):
        uv=np.stack(np.meshgrid((y+axis)/PITCH,(x+axis)/PITCH,indexing='ij'))
        def at(m):
            return np.stack([map_coordinates(v,uv,order=1)for v in np.moveaxis(m,-1,0)],-1)
        n=at(self.normal)
        mag=np.linalg.norm(n,axis=-1)
        require(mag.min()>.5,'degenerate normal')
        return at(self.grid),n/mag[...,None]


class Faces:
    """Nearest hits on both sides via ray-triangle intersection in calibrated ZYX."""
    def __init__(self,g):
        valid=(g>0).all(-1)
        y,x=np.where(valid[1:,1:] & valid[1:,:-1] & valid[:-1,1:] & valid[:-1,:-1])
        quads=g[y[:,None]+[0,0,1,1],x[:,None]+[0,1,1,0]].astype('f8')
        t=np.concatenate([quads[:,[0,1,2]],quads[:,[0,2,3]]])
        t=t[(np.linalg.norm(t-np.roll(t,1,axis=1),axis=2)<=48).all(1)]
        require(len(t)>0,'no neighbor triangles')
        self.tree=cKDTree(t.mean(1))
        self.a=t[:,0]
        self.u=t[:,1]-self.a
        self.v=t[:,2]-self.a

    def cast(self,pos,n):
        shape=pos.shape[:-1]
        pos=pos.reshape(-1,3);n=n.reshape(-1,3)
        dist=np.full((len(pos),2),np.inf)
        for start in range(0,len(pos),2048):
            # Furthest vertex-to-centroid distance <= 2*48/3.
            matches=self.tree.query_ball_point(pos[start:start+2048],62.00001,return_sorted=False)
            sizes=np.array(list(map(len,matches)))
            if not sizes.sum():continue
            j=np.concatenate([row for row in matches if row])
            k=start+np.repeat(np.arange(len(matches)),sizes)
            u,v=self.u[j],self.v[j]
            dot=lambda a,b:np.einsum('ij,ij->i',a,b)
            p=np.cross(n[k],v)
            det=dot(u,p)
            inv=np.divide(1.,det,out=np.zeros_like(det),where=abs(det)>1.e-9)
            rel=pos[k]-self.a[j]
            alpha=dot(rel,p)*inv
            q=np.cross(rel,u)
            beta=dot(n[k],q)*inv
            t=dot(v,q)*inv
            ok=(inv!=0)&(alpha>=-1.e-7)&(beta>=-1.e-7)&(alpha+beta<=1.0000001)&(abs(t)<=30)
            np.minimum.at(dist,(k[ok],(t[ok]>=0).astype(int)),abs(t[ok]))
        return dist.reshape(*shape,2)


def valid_points(pair,p,n,origin):
    d1,d2=[f.cast(p,n) for f in pair]
    gaps=np.minimum(d1,d2)
    low=gaps.min(-1)
    two=(d1[...,0]<d2[...,0]) != (d1[...,1]<d2[...,1])
    eligible=(np.isfinite(gaps).all(-1)&two&(low>=5)&(low<12)
              &((p-origin>=10)&(p-origin<=181)).all(-1))
    return gaps,eligible


def setup(grids,w):
    return GridSurface(grids[w]), (Faces(grids[w-1]),Faces(grids[w+1]))


def census(spec,grids):
    avoided=np.array(spec['excluded_139'])
    axis=np.arange(24,105,16)
    rows=[]
    for key,case in spec['cases'].items():
        w=int(key)
        surface,pair=setup(grids,w)
        h,b=case['meta']['shape']
        pending=[]
        for y in range(0,h-127,128):
            for x in range(0,b-127,128):
                if not surface.fits(y,x):continue
                p,n=surface.sample(y,x,axis)
                center=surface.sample(y,x,np.array([63.5]))[0][0,0]
                o=np.rint((center-96)/64).astype(int)*64
                if o[0]<5568 or (np.abs(avoided-o)<192).all(1).any():continue
                if (o<0).any() or (o+192>spec['volumes']['ct']['metadata']['shape']).any():continue
                pending.append((y,x,o,p,n))
        for i in range(0,len(pending),60):
            sub=pending[i:i+60]
            p,n=[np.stack([v[q]for v in sub])for q in (3,4)]
            origins=np.array([v[2]for v in sub])[:,None,None,:]
            _,ok=valid_points(pair,p,n,origins)
            for (y,x,o,_,_),count in zip(sub,ok.sum((1,2))):
                if count>=9:
                    rows.append(dict(w=w,y=y,x=x,o=o.tolist(),tight=int(count)))
    return sorted(rows,key=lambda a:(-a['tight'],a['w'],a['y'],a['x']))


def full(surface,pair,item):
    y,x=item['y'],item['x']
    require(surface.fits(y,x),'missing target mesh')
    pts,n=surface.sample(y,x,np.arange(SIDE))
    gaps,ok=valid_points(pair,pts,n,np.array(item['o']))
    return pts,n,gaps,ok
