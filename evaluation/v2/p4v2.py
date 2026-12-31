"""Second papyrus for the test: PHerc. Paris 4 at 9.6 um. A pair counts only where two sources agree: the spiral mesh says windings w and w+1, and
the public 2.4 um model sees exactly those two sheets there. Its position (not the mesh's) is the reference."""
import sys,os,json,base64,zlib,numpy as np,time
os.chdir("."); SL=sys.argv[1]; sys.argv=["bp4.py",SL,"0","0"]; sys.path.insert(0,"."); import bp4 as b, rays
from blk import *
from scipy.ndimage import map_coordinates as mc
from concurrent.futures import ProcessPoolExecutor as PE
def one(o):
    o=np.array(o); c=np.array([np.interp(o[0]+96,b.uz[:,0],b.uz[:,k]) for k in(1,2)]); cb=o+96; th=np.arctan2(cb[1]-c[0],cb[2]-c[1]); P={};Nr={}
    for g,t,w0 in b.ms:
        k=((g>o-12)&(g<o+204)).all(-1)
        if not k.any(): continue
        ids=w0+1+np.round((t-th)/(2*np.pi))
        for w in np.unique(ids[k&np.isfinite(ids)]):
            gg=g.copy(); gg[ids!=w]=-1; p,nn=dense(gg,o,b.Nn)
            if len(p)>400: P.setdefault(int(w),[]).append(p-o); Nr.setdefault(int(w),[]).append(orient(p,nn,c))
    P={w:np.concatenate(v) for w,v in P.items()}; Nr={w:np.concatenate(v) for w,v in Nr.items()}
    if len(P)<4: return
    r=np.random.default_rng(int(o.sum())); R=rays.make(P,Nr,r,o)
    if len(R)<100: return
    big=(b.R0.get(o*4,b.Nn*4)>0).astype(np.float32); out=[]
    for x in R:
        A,Q,G=x[:3],x[3:6],x[6]
        if G<4 or G>60: continue
        n=(Q-A)/G; t=np.arange(-3,G+3.01,.125); v=mc(big,((A+n*t[:,None]+.375)*4).T,order=1,mode="constant")>.5; ed=np.flatnonzero(np.diff(np.r_[0,v.astype(np.int8),0])); runs=[(t[s],t[f-1]) for s,f in zip(ed[::2],ed[1::2])]
        if len(runs)!=2 or runs[0][0]<=-2.9 or runs[1][1]>=G+2.9: continue
        a,q=[(s+f)/2 for s,f in runs]
        if abs(a)>2 or abs(q-G)>2 or q-a<4: continue
        out.append(np.r_[A+n*a,A+n*q,q-a,x[7:]])
    if len(out)<60: return
    R=np.array(out,np.float32); R=R[((R[:,:6]>5)&(R[:,:6]<187)).all(1)]; k=R[:,6]<12; i=np.r_[r.permutation(np.flatnonzero(k))[:300],r.permutation(np.flatnonzero(~k))[:300]]
    return o.tolist(),R[np.sort(i)],int(k.sum())
if __name__=="__main__":
    z0=int(np.ceil(int(SL)/4)); a=np.concatenate([g[(g[...,0]>z0+40)&(g[...,0]<z0+150)][::9] for g,_,_ in b.ms]); q,c=np.unique((a[:,1:]//192).astype(int),axis=0,return_counts=True); q=q[c>40]; q=q[np.random.default_rng(20261230).permutation(len(q))]; seen={tuple(int(v) for v in f[:-4].split("_")) for f in os.listdir("bp4")}; L=[(z0,*(k*192).tolist()) for k in q]; L=[x for x in L if x not in seen][:34]; t=time.time(); print(len(q),"blocos possiveis")
    with PE(4) as e: Q=[x for x in e.map(one,L) if x]
    np.savez(f"p4_{SL}.npz",**{"_".join(map(str,o)):R for o,R,_ in Q}); print(SL,len(Q),"blocos",sum(len(R) for _,R,_ in Q),"raios; apertados",sum((R[:,6]<12).sum() for _,R,_ in Q),round(time.time()-t),"s")
