"""Rays between neighbouring sheets, and the score. Fixed before any trained model was measured."""
import numpy as np
from scipy.spatial import cKDTree as KD
from scipy.ndimage import map_coordinates as mc, label
N=192; M=20
def make(P,Nr,rng,o,n=400):
    """P: {winding: points}, block frame. Pairs i,i+1; returns a,q,gap,w,curv"""
    out=[]
    for w in sorted(P):
        if w+1 not in P: continue
        p=P[w]; q=P[w+1]; nn=Nr[w]
        m=((p>M)&(p<N-M)).all(1); idx=np.where(m)[0]
        if len(idx)<200 or len(q)<200: continue
        idx=rng.choice(idx,min(n,len(idx)),replace=False)
        t=KD(q); d,j=t.query(p[idx],distance_upper_bound=60); k=np.isfinite(d); idx=idx[k];d=d[k];j=j[k]
        v=q[j]-p[idx]; s=(v*nn[idx]).sum(1)          # must be outwards, close to the normal, and mutual
        k=(d>=3)&(s>.9*d)&((q[j]>4)&(q[j]<N-5)).all(1)
        e,_=KD(p).query(q[j]); k&=e>.8*d
        idx=idx[k]; 
        if not len(idx): continue
        nb=KD(p).query(p[idx],k=1)[1]
        T=KD(p); c=np.array([1-np.linalg.norm(nn[b].mean(0)) for b in T.query_ball_point(p[idx],14)])
        out.append(np.c_[p[idx],q[j[k]],d[k],np.full(len(idx),w),c])
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0,9),np.float32)
def profile(vol,R,scale=1.,off=0.,binary=True):
    """values along each ray, from 4 voxels before (at most half a gap) to 4 after, 0.25 apart"""
    a,q,g=R[:,:3],R[:,3:6],R[:,6]; e=np.minimum(g/2,4); res=[]
    for A,Q,G,E in zip(a,q,g,e):
        t=np.arange(-E,G+E+1e-6,.25); x=A+(Q-A)*(t/G)[:,None]
        res.append((t,mc(vol,((x+off)*scale).T,order=1,mode="nearest")))
    return res
def score(prof,R,thr):
    """0 ok, 1 merged, 2 a sheet missed, 3 resolved with an extra sheet between"""
    out=np.zeros(len(prof),np.int8)
    for i,((t,v),g) in enumerate(zip(prof,R[:,6])):
        tol=min(2.,.35*g); b=v>thr; ed=np.flatnonzero(np.diff(np.r_[0,b.astype(np.int8),0])); runs=[(t[s],t[f-1]) for s,f in zip(ed[::2],ed[1::2])]
        A=[k for k,(s,f) in enumerate(runs) if s<=tol and f>=-tol]; Q=[k for k,(s,f) in enumerate(runs) if s<=g+tol and f>=g-tol]
        if set(A)&set(Q): out[i]=1
        elif not A or not Q: out[i]=2
        else: out[i]=3 if any(s>tol and f<g-tol for s,f in runs) else 0
    return out
def comps(mask,P,rng,n=300):
    """same component for points of the same sheet / of neighbouring sheets"""
    L,_=label(mask,np.ones((3,3,3))); ids={}
    for w,p in P.items():
        p=p[((p>4)&(p<N-5)).all(1)]
        if len(p)<200: continue
        p=p[rng.choice(len(p),n)]; v=np.round(p).astype(int); best=np.zeros(n,int)
        for r in sorted(np.stack(np.meshgrid(*[[-1,0,1]]*3),-1).reshape(-1,3).tolist(),key=lambda a:np.abs(a).sum()):
            x=L[tuple((v+r).T)]; best=np.where(best==0,x,best)
        ids[w]=best
    same=[];diff=[]
    for w,b in ids.items():
        c=rng.permutation(b); same.append(((b==c)&(b>0)).mean())
        if w+1 in ids: c=ids[w+1]; diff.append(((b==c)&(b>0)).mean())
    return np.mean(same) if same else np.nan, np.mean(diff) if diff else np.nan
