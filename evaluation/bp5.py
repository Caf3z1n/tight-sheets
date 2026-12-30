import glob,re,tifffile,numpy as np,os
from blk import *; import rays
Nn=np.array([192]*3); ms={}
for d in glob.glob("mesh/PHerc0500P2/*wrap*"):
    ms[int(re.search(r"wrap(\d+)_",d)[1])]=np.stack([tifffile.imread(f"{d}/{a}.tif") for a in "zyx"],-1).astype(np.float32)
CT=Z("PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr/0"); M7=Z("PHerc0500P2/representations/predictions/surfaces/20250820143440-surface-20260413222639-surface-m7-L0-th0.2.zarr/0")
a=np.concatenate([g[g[...,0]>0] for g in ms.values()]); print(a.min(0),a.max(0),{w:g[g[...,0]>0].mean(0).round() for w,g in sorted(ms.items())})
c1=ms[1][ms[1][...,0]>0].mean(0); c13=ms[13][ms[13][...,0]>0].mean(0); c=c1[1:]-3*(c13-c1)[1:]  # any point on the inner side
q=np.unique((a//192).astype(int),axis=0,return_counts=True); q=q[0][q[1]>200]*192; os.makedirs("t5",exist_ok=True)
for o in q:
    Pp={};Nr={}
    for w in ms:
        p,nn=dense(ms[w],o,Nn)
        if len(p)>400: Pp[w]=p-o; Nr[w]=orient(p,nn,c)
    if len(Pp)<3: continue
    R=rays.make(Pp,Nr,np.random.default_rng(int(o.sum())),o)
    if len(R)<100: continue
    np.savez_compressed("t5/%d_%d_%d.npz"%tuple(o),ct=CT.get(o,Nn),m7=M7.get(o,Nn)>0,rays=R,**{f"p{w}":p[::max(1,len(p)//4000)].astype(np.float32) for w,p in Pp.items()}); print(o,len(Pp),len(R),np.percentile(R[:,6],[5,50,95]).round(1),flush=True)
