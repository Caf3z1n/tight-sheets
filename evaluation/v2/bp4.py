import glob,re,numpy as np,sys,os,time,json
from blk import *; import rays
from concurrent.futures import ProcessPoolExecutor as PE
Nn=np.array([192]*3); SL=int(sys.argv[1]); n=int(sys.argv[2]); seed=int(sys.argv[3]); OUT="bp4"
ms=[]
u=json.load(open("umb.json"))["control_points"]; uz=np.array(sorted([c["z"],c["y"],c["x"]] for c in u),float)/4
for f in sorted(glob.glob(f"p4/{SL}_*.npz")):
    d=np.load(f); g=d["g"]/4; g[d["g"][...,0]<=0]=-1; ms.append((g,d["t"],int(d["w1"])))
CT=Z("PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2")
S="PHercParis4/representations/predictions/surfaces/20260411134726-surface-"
M7=Z(S+"20260413222639-surface-m7-L2-th0.2.zarr/0"); R0=Z(S+"20260413141734-surface-recto-2um-ps256-L0-th0.45.zarr/0"); R2=Z(S+"20260413141734-surface-recto-2um-ps256-L0-th0.45.zarr/2")
def one(o):
    o=np.array(o); f=OUT+"/%d_%d_%d.npz"%tuple(o)
    if os.path.exists(f): return
    c=np.array([np.interp(o[0]+96,uz[:,0],uz[:,k]) for k in(1,2)]); cb=o+96; th=np.arctan2(cb[1]-c[0],cb[2]-c[1]); P={};Nr={}
    for g,t,w0 in ms:
        k=((g>o-12)&(g<o+204)).all(-1)
        if not k.any(): continue
        n_=np.round((t-th)/(2*np.pi)); ids=w0+1+n_
        for w in np.unique(ids[k&np.isfinite(ids)]):
            gg=g.copy(); gg[ids!=w]=-1
            p,nn=dense(gg,o,Nn)
            if len(p)>400: P.setdefault(int(w),[]).append(p-o); Nr.setdefault(int(w),[]).append(orient(p,nn,c))
    P={w:np.concatenate(v) for w,v in P.items()}; Nr={w:np.concatenate(v) for w,v in Nr.items()}
    if len(P)<4: return
    rng=np.random.default_rng(int(o.sum())); R=rays.make(P,Nr,rng,o)
    if len(R)<100: return
    big=R0.get(o*4,Nn*4)>0   # the 2.4 um model at its own resolution
    e=[np.round(np.concatenate([np.array(v) for _,v in rays.profile(big.astype(np.float32),R,4.,.375)])*200).astype(np.uint8)]
    pts={f"p{w}":p[rng.choice(len(p),min(len(p),4000),replace=False)].astype(np.float32) for w,p in P.items()}
    np.savez_compressed(f,ct=CT.get(o,Nn),m7=M7.get(o,Nn)>0,r2=R2.get(o,Nn)>0,rays=R,r0prof=e[0],**pts)
    return tuple(int(x) for x in o),len(P),len(R),round(float(np.median(R[:,6])),1)
if __name__=="__main__":
    os.makedirs(OUT,exist_ok=True); r=np.random.default_rng(seed)
    z0=int(np.ceil(SL/4/1)); q=[]
    a=np.concatenate([g[(g[...,0]>z0+40)&(g[...,0]<z0+150)][::9] for g,_,_ in ms]); b=np.unique((a[:,1:]//192).astype(int),axis=0,return_counts=True); b=b[0][b[1]>40]; b=b[r.permutation(len(b))[:n]]
    t=time.time(); print(len(b))
    with PE(4) as ex:
        for x in ex.map(one,[(z0,*(k*192)) for k in b]): print(x,round(time.time()-t),flush=True)
