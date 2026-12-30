import glob,re,tifffile,numpy as np,sys,os,time
from blk import *
import rays
from concurrent.futures import ProcessPoolExecutor as P
N=np.array([192]*3); DIR=sys.argv[3]; Z0,Z1=int(sys.argv[4]),int(sys.argv[5]); FULL=DIR=='tr'
def load():
    ms={}
    for d in glob.glob("mesh/PHerc0139/*"):
        w=int(re.search(r"-w(\d+)_",d)[1])
        try: ms[w]=np.stack([tifffile.imread(f"{d}/{a}.tif") for a in "zyx"],-1).astype(np.float32)
        except Exception: pass
    return ms
ms=load(); a=np.concatenate([ms[w][ms[w][...,0]>0] for w in ms])
zc=np.arange(1500,9000,250); cen=np.array([[np.median(ms[23][(ms[23][...,0]>0)&(abs(ms[23][...,0]-z)<200)],0)[k] if ((ms[23][...,0]>0)&(abs(ms[23][...,0]-z)<200)).sum()>20 else np.nan for k in(1,2)] for z in zc]); g=np.isfinite(cen[:,0]); 
def center(z): return np.array([np.interp(z,zc[g],cen[g,k]) for k in(0,1)])
CT=Z("PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0")
S="PHerc0139/representations/predictions/surfaces/20250728140407-surface-"
M7=Z(S+"20260413222639-surface-m7-L0-th0.2.zarr/0"); RE=Z(S+"20250701154204-surface-recto-090.zarr/0")
def sheets(o):
    o=np.array(o); c=center(o[0]+96); L=[]; Pp={}; Nr={}
    for w in sorted(ms):
        p,nn=dense(ms[w],o,N)
        if len(p)<400: continue
        nn=orient(p,nn,c); Pp[w]=p-o; Nr[w]=nn; s=sdf(p,nn,o,N) if FULL else 0
        if s is not None: L.append((w,s))
    return L,Pp,Nr
def one(o):
    f=DIR+"/%d_%d_%d.npz"%tuple(o)
    if os.path.exists(f): return
    o=np.array(o); L,Pp,Nr=sheets(o)
    if len(L)<3: return
    R=rays.make(Pp,Nr,np.random.default_rng(int(o.sum())),o); R=R[~np.isin(R[:,7],[34,41,45,46])]
    pts={f"p{w}":p[np.random.default_rng(1).choice(len(p),min(len(p),4000),replace=False)].astype(np.float32) for w,p in Pp.items()}
    if not FULL:
        if len(R)<100: return
        np.savez_compressed(f,ct=CT.get(o,N),m7=M7.get(o,N)>0,re=RE.get(o,N)>0,rays=R,**pts); return tuple(int(x) for x in o),len(L),len(R),np.percentile(R[:,6],[5,50,95]).round(1)
    # order outwards; interval index per voxel: sheet i below, sheet i+1 above
    S=np.stack([s for _,s in L]); W=np.array([w for w,_ in L])
    below=np.where(S>=0,S,np.inf); above=np.where(S<0,-S,np.inf)
    i=below.argmin(0); j=above.argmin(0); di=np.take_along_axis(below,i[None],0)[0]; dj=np.take_along_axis(above,j[None],0)[0]
    gap=di+dj; phi=di/np.maximum(gap,1e-6); jump=W[j]-W[i]
    bad=~np.isfinite(gap)|(jump!=1)|np.isin(W[i],[34,41,45,46])|np.isin(W[j],[42,46])
    same=np.isfinite(gap)&(gap<3)
    np.savez_compressed(f,ct=CT.get(o,N),m7=M7.get(o,N)>0,re=RE.get(o,N)>0,rays=R,**pts,phi=(np.nan_to_num(phi)*250).astype(np.uint8),gap=np.where(np.isfinite(gap),np.clip(gap*4,0,255),0).astype(np.uint8),bad=bad|same,w=np.where(bad,0,W[i]).astype(np.uint8))
    return (tuple(int(x) for x in o),len(L),round(float((~(bad|same)).mean()),2))
if __name__=="__main__":
    n=int(sys.argv[1]); os.makedirs(DIR,exist_ok=True); r=np.random.default_rng(int(sys.argv[2])); 
    k=a[(a[:,0]>=Z0)&(a[:,0]<Z1)]; pick=np.unique((k//192).astype(int),axis=0,return_counts=True); q=pick[0][pick[1]>150]
    q=q[r.permutation(len(q))[:n]]*192; print(len(pick[0]),(pick[1]>150).sum()); t=time.time()
    with P(4) as ex:
        for x in ex.map(one,list(q)): print(x,round(time.time()-t),flush=True)
