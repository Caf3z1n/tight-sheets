import numpy as np,glob,rays,time
from scipy.ndimage import gaussian_filter as gf, map_coordinates as mc, binary_dilation as bd
from ev import rates
from concurrent.futures import ProcessPoolExecutor as P
def across(T,m,s=.7):
    S=gf(T,s); g=np.gradient(S); idx=np.argwhere(m); h=np.empty((len(idx),3,3),np.float32)
    for i in range(3):
        q=np.gradient(g[i])
        for j in range(3): h[:,i,j]=q[j][m]
    w,v=np.linalg.eigh((h+h.transpose(0,2,1))/2); return S,idx,w,v
def cut(T,lo,r=2.,s=.7):
    """T>lo without the valleys: voxels lower than both sides, across the sheet"""
    m=T>lo; S,idx,w,v=across(T,m,s); n=v[:,:,2]; a=mc(S,(idx+n*r).T,order=1,mode="nearest"); b=mc(S,(idx-n*r).T,order=1,mode="nearest"); val=(S[m]<a)&(S[m]<b)&(w[:,2]>0)&(w[:,2]>np.abs(w[:,0])*.5); o=m.copy(); o[tuple(idx[val].T)]=False; return o
def f(x):
    d=np.load(x); T=np.load("out/d2/"+x.split("/")[-1][:-1]+"y").astype(np.float32); r=d["rays"]; r=r[np.random.default_rng(0).permutation(len(r))[:1200]]; o={}
    add=lambda k,v:o.__setitem__(k,rays.score(rays.profile(v.astype(np.float32),r),r,.5))
    add("m7",d["m7"])
    for lo in(-.4,-.2,0,.1,.2): add(f"T>{lo}",T>lo); add(f"vale {lo} r2",cut(T,lo)); add(f"vale {lo} r3",cut(T,lo,3.))
    return r[:,6],o
if __name__=="__main__":
    with P(3) as e: Q=list(e.map(f,sorted(glob.glob("dev2/*.npz"))[::2]))
    g=np.concatenate([q[0] for q in Q])
    for k in Q[0][1]: print(f"{k:16s}",rates(np.concatenate([q[1][k] for q in Q]),g))
