"""python ev.py dev A7 B7      choose target and threshold on the 15 kept-aside training blocks
   python ev.py test <tag> <thr> te|t5     once"""
import numpy as np,glob,sys,torch,rays,time
torch.set_num_threads(4)
def blocks(w):
    if w!="dev": return sorted(glob.glob(w+"/*.npz"))
    fs=sorted(glob.glob("tr/*.npz")); return [fs[i] for i in sorted(np.random.default_rng(99).permutation(len(fs))[:15])]
def rates(s,g):
    r={}
    for n,a,b in(("5-12",5,12),("12+",12,60)):
        m=(g>=a)&(g<b); r[n]=[round(float((s[m]==k).mean())*100,1) for k in range(4)]+[int(m.sum())]
    return r
def boot(a,b,g,bl,lo,hi,ok=(0,),n=2000):
    m=(g>=lo)&(g<hi); d=(np.isin(a,ok).astype(float)-np.isin(b,ok))[m]; bl=bl[m]; u,i=np.unique(bl,return_inverse=True); S=np.bincount(i,d);C=np.bincount(i); r=np.random.default_rng(0).integers(0,len(u),(n,len(u))); v=S[r].sum(1)/C[r].sum(1)*100
    return round(d.mean()*100,1),np.percentile(v,[2.5,97.5]).round(1).tolist(),len(u)
if __name__=="__main__":
    mode=sys.argv[1]; tags=sys.argv[2:] if mode=="dev" else [sys.argv[2]]; bs=blocks("dev" if mode=="dev" else sys.argv[4]); R=[];pub={};P={t:[] for t in tags}; bl=[]; M={t:load(t) for t in tags}; t0=time.time()
    for i,f in enumerate(bs):
        d=np.load(f); r=d["rays"]; 
        if len(r)<20: continue
        if len(r)>1500 and mode=="dev": r=r[np.random.default_rng(0).permutation(len(r))[:1500]]
        R.append(r); bl+= [i]*len(r)
        for k in("m7","re"):
            if k in d.files: pub.setdefault(k,[]).append(rays.score(rays.profile(d[k].astype(np.float32),r),r,.5))
        for t in tags:
            v=predict(M[t],d["ct"],d["m7"],t[0]); P[t]+=rays.profile(v,r)
            if mode!="dev": np.save(f"out/{sys.argv[4]}_{t}_{f.split('/')[-1][:-4]}.npy",(np.clip(v if t[0]=='A' else (v+1)/2,0,1)*255).astype(np.uint8))
        print(i,round(time.time()-t0),end=" ",flush=True)
    R=np.concatenate(R); g=R[:,6]; bl=np.array(bl); pub={k:np.concatenate(v) for k,v in pub.items()}; print("\n[certo, coladas, perdida, a mais, n]")
    for k,s in pub.items(): print(k,rates(s,g))
    if mode=="dev":
        for t in tags:
            for th in((.2,.3,.4,.5,.6,.7) if t[0]=="A" else(-.4,-.2,0,.2,.4,.6)): print(t,th,rates(rays.score(P[t],R,th),g),flush=True)
    else:
        t=tags[0]; s=rays.score(P[t],R,float(sys.argv[3])); print(t,rates(s,g)); C=R[:,8]; q=np.quantile(C,.9)
        ok=(0,3) if sys.argv[4]=="t5" else (0,)
        for k,b in pub.items(): print("menos",k,"5-12",boot(s,b,g,bl,5,12,ok),"12+",boot(s,b,g,bl,12,60,ok),"5-12 coladas",boot(s,b,g,bl,5,12,(1,)),"curva 5-12",boot(s[C>=q],b[C>=q],g[C>=q],bl[C>=q],5,12,ok))
        np.savez(f"out/score_{sys.argv[4]}_{t}.npz",s=s,g=g,bl=bl,C=C,**pub)
