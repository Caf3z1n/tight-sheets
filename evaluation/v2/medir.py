"""Version 2: choice on the control blocks, written down, then one test. python medir.py prever <rede> | escolher | prova"""
import sys,os,glob,json,time,base64,zlib,hashlib,numpy as np
import cab
from scipy.ndimage import gaussian_filter as gf, map_coordinates as mc
from concurrent.futures import ProcessPoolExecutor as P
W,O=cab.W,cab.OUT; N=192; TH=(-.6,-.4,-.2,0,.2); SECO=os.environ.get("FOLHAS_SECO")=="1"; TAGS=("dev",) if os.environ.get("ENSAIO")=="1" else ("dev","te","p4")
P4=("PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2","PHercParis4/representations/predictions/surfaces/20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr/0")
def p4_rays():
    d=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"p4.json"))); return {k:np.concatenate([(a:=np.frombuffer(zlib.decompress(base64.b64decode(v)),np.uint16).reshape(-1,7).astype(np.float32))[:,:6]/256,np.linalg.norm(a[:,3:6]/256-a[:,:3]/256,axis=1,keepdims=True),a[:,:1]*0,a[:,6:]/65535],1) for k,v in d.items()}
def cut(T,lo,r=3.,s=.7):
    m=T>lo
    if m.mean()>.5: return m        # a network that marks half of the block is broken, and the cut would run out of memory
    S=gf(T,s); g=np.gradient(S); idx=np.argwhere(m); h=np.empty((len(idx),3,3),np.float32)
    for i in range(3):
        q=np.gradient(g[i])
        for j in range(3): h[:,i,j]=q[j][m]
    w,v=np.linalg.eigh((h+h.transpose(0,2,1))/2); n=v[:,:,2]; a=mc(S,(idx+n*r).T,order=1,mode="nearest"); b=mc(S,(idx-n*r).T,order=1,mode="nearest"); val=(S[m]<a)&(S[m]<b)&(w[:,2]>0)&(w[:,2]>np.abs(w[:,0])*.5); o=m.copy(); o[tuple(idx[val].T)]=False; return o
_G={}
def _bloco(a):
    o,t=a
    try:
        if t=="p4":
            f=f"{W}/p4/%d_%d_%d.npz"%tuple(o)
            if os.path.exists(f): return
            if "p" not in _G: _G["p"]=(cab.Z(P4[0]),cab.Z(P4[1]),p4_rays())
            c,m,R=_G["p"]; np.savez_compressed(f,ct=c.get(o,[N]*3),m7=m.get(o,[N]*3)>0,rays=R["_".join(map(str,o))])
        else:
            if "s" not in _G: _G["s"]=(cab.S139(),[cab.Z(p) for p in cab.VOL["139"]])
            cab.test_block(*_G["s"],o,t)
    except Exception as e: return repr(e)
def blocos():
    J=[(o,t) for t in TAGS if t!="p4" for o in cab.CFG[t]]+([([int(x) for x in k.split("_")],"p4") for k in p4_rays()] if "p4" in TAGS else [])
    for t in TAGS: os.makedirs(f"{W}/{t}",exist_ok=True)
    with P(2) as e: r=[x for x in e.map(_bloco,J) if x]
    print("blocos",{t:len(glob.glob(f"{W}/{t}/*.npz")) for t in TAGS},r[:3],flush=True); assert not r
def prever(kind):
    import torch
    dev="cuda" if torch.cuda.is_available() else "cpu"; Comp,Aj=cab.nets(); v1=kind=="v1"; ck=torch.load(os.environ["FOLHAS_V1"] if v1 else f"{O}/peso_{kind}.pt",map_location="cpu",weights_only=False)
    m=Aj(*cab.m7_net(None if SECO else os.environ["FOLHAS_M7"])) if kind=="ajuste" else Comp((20,40,80,160,224) if v1 else ((8,16,32) if SECO else cab.LARG)); m.load_state_dict({k:(v.float() if v.is_floating_point() else v) for k,v in ck["ema"].items()}); m=m.to(dev).eval(); h=np.hanning(130)[1:-1]; G=torch.tensor((h[:,None,None]*h[None,:,None]*h[None,None]+1e-3).astype(np.float32),device=dev); print(kind,"horas",round(ck.get("horas",0),2),"passos",ck.get("it"),flush=True)
    for t in TAGS:
        os.makedirs(f"{W}/s_{kind}_{t}",exist_ok=True)
        for x in sorted(glob.glob(f"{W}/{t}/*.npz")):
            q=f"{W}/s_{kind}_{t}/"+x.split("/")[-1][:-1]+"y"
            if os.path.exists(q): continue
            d=np.load(x); X=torch.from_numpy(np.stack([cab.normalize(d["ct"],ck["norm"]),d["m7"].astype(np.float32)*2-1])).float().to(dev); o=torch.zeros(2,N,N,N,device=dev); ww=torch.zeros(N,N,N,device=dev)
            with torch.no_grad():
                for a in(0,64):
                    for b in(0,64):
                        for c in(0,64):
                            s=(slice(a,a+128),slice(b,b+128),slice(c,c+128))
                            with torch.autocast(dev,torch.float16 if dev=="cuda" else torch.bfloat16): y=m(X[(slice(None),)+s][None])[0].float()
                            o[(0,)+s]+=(torch.sigmoid(y[0])*2-1)*G; o[(1,)+s]+=torch.tanh(y[1])*G; ww[s]+=G
            np.save(q,(o/ww).cpu().numpy().astype(np.float16))
def mapa(rede,t,n):
    f=lambda k: np.load(f"{W}/s_{k}_{t}/{n}.npy").astype(np.float32)
    return (f("ajuste")+f("complemento"))/2 if rede=="media" else f(rede)
def _nota(a):
    x,t,cand,mx=a; d=np.load(x); n=x.split("/")[-1][:-4]; r=d["rays"]; o={}
    if len(r)>mx: r=r[np.random.default_rng(0).permutation(len(r))[:mx]]
    s=lambda v: cab.score(cab.profile(v.astype(np.float32),r),r,.5)
    for k in("m7","re"):
        if k in d.files: o[k]=s(d[k])
    M={}
    for nome,rede,c,lim in cand:
        if rede not in M: M[rede]=mapa(rede,t,n)
        o[nome]=s(cut(M[rede][c],lim))
    return r[:,6],o,r[:,8]
def notas(t,cand,mx):
    with P(os.cpu_count()) as e: Q=[q for q in e.map(_nota,[(x,t,cand,mx) for x in sorted(glob.glob(f"{W}/{t}/*.npz"))]) if len(q[0])>=20]
    return np.concatenate([q[0] for q in Q]),{k:np.concatenate([q[1][k] for q in Q]) for k in Q[0][1]},np.concatenate([[i]*len(q[0]) for i,q in enumerate(Q)]),np.concatenate([q[2] for q in Q])
def rates(s,g): return {n:[round(float((s[m]==k).mean())*100,1) for k in range(4)]+[int(m.sum())] for n,m in(("5-12",(g>=5)&(g<12)),("12+",(g>=12)&(g<60)))}
def escolher():
    redes=[k for k in("ajuste","complemento") if os.path.exists(f"{W}/s_{k}_dev")]; redes+=["media"] if len(redes)==2 else []
    cand=[(f"{r}|{c}|{l}",r,c,l) for r in redes for c in(0,1) for l in TH]+[("v1","v1",0,-.4)]; g,S,_,_=notas("dev",cand,1200); R={k:rates(v,g) for k,v in S.items()}; b=R["m7"]; best=None; print("ordem: certo, coladas, perdida, a mais, n")
    ok=lambda r:r["12+"][0]>=b["12+"][0]-1 and r["5-12"][1]<=b["5-12"][1]+1 and r["5-12"][3]<=b["5-12"][3]+2
    for k,r in R.items():
        q="|" in k and ok(r); print(f"{k:22s}",r["5-12"],r["12+"],"ok" if q else "",flush=True)
        if q and (best is None or r["5-12"][0]>R[best]["5-12"][0]): best=k
    regra="certo" if best else "menos coladas"; best=best or min((k for k in R if "|" in k),key=lambda k:R[k]["5-12"][1]); print("ESCOLHA",best,"pela regra:",regra); json.dump(dict(escolha=best,regra=regra,controle=R),open(O+"/escolha-v2.json","w"),indent=1)
def prova():
    e=json.load(open(O+"/escolha-v2.json"))["escolha"]; r,c,l=e.split("|"); assert not os.path.exists(O+"/prova-v2.json"),"a prova ja foi usada"; D=dict(escolha=e)
    for t in("te","p4"):
        g,S,bl,C=notas(t,[("v2",r,int(c),float(l)),("v1","v1",0,-.4)],10**6); o=D[t]={k:rates(v,g) for k,v in S.items()}; o["blocos"]=int(len(np.unique(bl))); q=C>=np.quantile(C,.9)
        for p in("m7","v1","re"):
            if p in S: o["v2 menos "+p]={"certo 5-12":cab.boot(S["v2"],S[p],g,bl,5,12,(0,)),"coladas 5-12":cab.boot(S["v2"],S[p],g,bl,5,12,(1,)),"a mais 5-12":cab.boot(S["v2"],S[p],g,bl,5,12,(3,)),"certo 12+":cab.boot(S["v2"],S[p],g,bl,12,60,(0,)),"10% mais curvos":cab.boot(S["v2"][q],S[p][q],g[q],bl[q],5,12,(0,))}
        np.savez_compressed(f"{O}/notas-{t}.npz",g=g,bl=bl,C=C,**S)
    json.dump(D,open(O+"/prova-v2.json","w"),indent=1); print("PROVA",json.dumps(D),flush=True)
if __name__=="__main__": dict(blocos=blocos,escolher=escolher,prova=prova,prever=lambda:prever(sys.argv[2]))[sys.argv[1]]()
