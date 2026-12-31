"""Inference and scoring primitives. No training, data readers or notebook side effects.
Original code by Caf3z1n (MIT, see the LICENSE file of this repository).
"""
import numpy as np
from scipy.spatial import cKDTree as KD
from scipy.ndimage import gaussian_filter as gf, map_coordinates as mc
N=192
M=20

# evaluation/blk.py (SHA-256 6bd19e68d0dc1d697d79af1a045cbf1ecb16e044e3c09d37e23527ba702e1840)

def dense(g,o,n,pad=6,step=.6):
    """points and normals of a quad grid inside a block, bilinear, ~step voxels apart"""
    ok=(g[...,0]>0); q=ok[:-1,:-1]&ok[1:,:-1]&ok[:-1,1:]&ok[1:,1:]
    c=(g[:-1,:-1]+g[1:,1:])/2; q&=((c>o-pad-20)&(c<o+n+pad+20)).all(-1)
    i,j=np.where(q)
    if not len(i): return np.zeros((0,3)),np.zeros((0,3))
    a,b,c_,d=g[i,j],g[i+1,j],g[i,j+1],g[i+1,j+1]
    L=max(np.percentile(np.linalg.norm(b-a,axis=1),98),np.percentile(np.linalg.norm(c_-a,axis=1),98)); k=int(np.ceil(min(L,40)/step))
    P=[];N=[]
    t=(np.arange(k)+.5)/k
    for u in t:
        for v in t:
            p=(1-u)*(1-v)*a+u*(1-v)*b+(1-u)*v*c_+u*v*d
            m=((p>o-pad)&(p<o+n+pad)).all(1)
            if m.any():
                du=((1-v)*(b-a)+v*(d-c_))[m]; dv=((1-u)*(c_-a)+u*(d-b))[m]; nn=np.cross(du,dv); nn/=np.linalg.norm(nn,axis=1,keepdims=True)+1e-9
                P.append(p[m]);N.append(nn)
    return (np.concatenate(P),np.concatenate(N)) if P else (np.zeros((0,3)),np.zeros((0,3)))

def orient(p,nn,c):  # outwards from the umbilicus
    f=np.sign((nn[:,1]*(p[:,1]-c[0])+nn[:,2]*(p[:,2]-c[1])).sum()); return nn*(f if f else 1)

# evaluation/rays.py (SHA-256 72c369c24847c060c1cc5a4e25324354628e8f1fe35d6e6584fff3924d069b66)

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

# revisao-v2/cab.py (SHA-256 16572293245d72176edcd17249209278657d6551f167396b61214cee81a2655c)

def nets():
    import torch,torch.nn as nn
    class Res(nn.Module):
        def __init__(s,a,b,st=1):
            super().__init__(); s.c1=nn.Conv3d(a,b,3,st,1,bias=False); s.n1=nn.InstanceNorm3d(b,affine=True); s.c2=nn.Conv3d(b,b,3,1,1,bias=False); s.n2=nn.InstanceNorm3d(b,affine=True); s.a=nn.LeakyReLU(.01); s.sk=nn.Conv3d(a,b,1,st,bias=False) if a!=b or st>1 else nn.Identity()
        def forward(s,x): return s.a(s.n2(s.c2(s.a(s.n1(s.c1(x)))))+s.sk(x))
    class Complemento(nn.Module):
        """CT and the published m7 mask in; band and position out"""
        def __init__(s,f):
            super().__init__(); s.e=nn.ModuleList([Res(2,f[0])]+[nn.Sequential(Res(f[i],f[i+1],2),Res(f[i+1],f[i+1])) for i in range(len(f)-1)]); s.u=nn.ModuleList([nn.ConvTranspose3d(f[i+1],f[i],2,2) for i in range(len(f)-1)][::-1]); s.d=nn.ModuleList([Res(2*f[i],f[i]) for i in range(len(f)-1)][::-1]); s.o=nn.Conv3d(f[0],2,1)
        def forward(s,x):
            h=[]
            for l in s.e: x=l(x); h.append(x)
            for u,d,k in zip(s.u,s.d,h[-2::-1]): x=d(torch.cat([u(x),k],1))
            return s.o(x)
    class Ajuste(nn.Module):
        """the public m7 network, all its weights kept as a start, plus one more output: the position between two sheets"""
        def __init__(s,net,norm):
            super().__init__(); s.net=net; s.norm=norm; l=net.decoder.seg_layers[-1]; s.pos=nn.Conv3d(l.in_channels,1,1); nn.init.zeros_(s.pos.weight); nn.init.zeros_(s.pos.bias); s.f=None; l.register_forward_pre_hook(s.keep)
        def keep(s,m,a): s.f=a[0]
        def forward(s,x):
            y=s.net(x[:,:1]); y=y[0] if isinstance(y,(list,tuple)) else y; return torch.cat([y[:,1:2]-y[:,:1],s.pos(s.f)],1)
    return Complemento,Ajuste

def normalize(ct,n):
    x=ct.astype(np.float32)
    if n["kind"]=="ct": return (np.clip(x,n["lo"],n["hi"])-n["mean"])/max(n["std"],1e-8)
    return (x-x.mean())/max(float(x.std()),1e-8)

# revisao-v2/medir.py (SHA-256 4bd5d0c9d7c29a758a00aa1703e74e4fae0421573a6c50d77eed72849058360b)

def cut(T,lo,r=3.,s=.7):
    m=T>lo
    if m.mean()>.5: return m        # a network that marks half of the block is broken, and the cut would run out of memory
    S=gf(T,s); g=np.gradient(S); idx=np.argwhere(m); h=np.empty((len(idx),3,3),np.float32)
    for i in range(3):
        q=np.gradient(g[i])
        for j in range(3): h[:,i,j]=q[j][m]
    w,v=np.linalg.eigh((h+h.transpose(0,2,1))/2); n=v[:,:,2]; a=mc(S,(idx+n*r).T,order=1,mode="nearest"); b=mc(S,(idx-n*r).T,order=1,mode="nearest"); val=(S[m]<a)&(S[m]<b)&(w[:,2]>0)&(w[:,2]>np.abs(w[:,0])*.5); o=m.copy(); o[tuple(idx[val].T)]=False; return o
