"""Choose on dev2, then the single test. python final.py dev2 <peso> | python final.py prova <peso>
The choice is written to disk before the test, and the test refuses to run twice for the same weight."""
import sys,os,glob,json,hashlib,numpy as np,time
os.environ.setdefault("OMP_NUM_THREADS","4"); sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","training"))
from concurrent.futures import ProcessPoolExecutor as P
import rays
from ev import rates,boot
from ridge2 import cut
TH=(-.6,-.4,-.2,0,.2,.4); D="./"
def forward(peso,tag,h):
    import torch,cab; torch.set_num_threads(4); ck=torch.load(peso,map_location="cpu",weights_only=False); w=ck["ema"]; C,_=cab.nets(); f=tuple([w["e.0.c1.weight"].shape[0]]+[w[f"e.{i}.0.c1.weight"].shape[0] for i in range(1,5)]); m=C(f); m.load_state_dict({k:v.float() for k,v in w.items()}); m.eval(); W=np.hanning(130)[1:-1]; G=torch.tensor((W[:,None,None]*W[None,:,None]*W[None,None]+1e-3).astype(np.float32)); os.makedirs(f"out/{h}/{tag}",exist_ok=True); t=time.time(); print(f,"horas",round(ck.get("horas",0),2),"passos",ck["it"])
    for i,x in enumerate(sorted(glob.glob(tag+"/*.npz"))):
        q=f"out/{h}/{tag}/"+x.split("/")[-1][:-1]+"y"
        if os.path.exists(q): continue
        d=np.load(x); X=torch.from_numpy(np.stack([cab.normalize(d["ct"],ck["norm"]),d["m7"].astype(np.float32)*2-1])); o=torch.zeros(2,192,192,192); ww=torch.zeros(192,192,192)
        with torch.no_grad():
            for a in(0,64):
                for b in(0,64):
                    for c in(0,64):
                        s=(slice(a,a+128),slice(b,b+128),slice(c,c+128))
                        with torch.autocast("cpu",torch.bfloat16): y=m(X[(slice(None),)+s][None])[0].float()
                        o[(0,)+s]+=(torch.sigmoid(y[0])*2-1)*G; o[(1,)+s]+=torch.tanh(y[1])*G; ww[s]+=G
        np.save(q,(o/ww).numpy().astype(np.float16)); print(i,round(time.time()-t),end=" ",flush=True)
    print()
def f(a):
    x,h,tag,cand,mx=a; d=np.load(x); T=np.load(f"out/{h}/{tag}/"+x.split("/")[-1][:-1]+"y").astype(np.float32); r=d["rays"]
    if len(r)>mx: r=r[np.random.default_rng(0).permutation(len(r))[:mx]]
    s=lambda v: rays.score(rays.profile(v.astype(np.float32),r),r,.5); o={k:s(d[k]) for k in("m7","re") if k in d.files}
    for c,t,v in cand: o[f"{c}|{t}|{v}"]=s(cut(T[c],t,3.) if v else T[c]>t)
    return r,o,x
def run(h,tag,cand,mx):
    with P(4) as e: Q=list(e.map(f,[(x,h,tag,cand,mx) for x in sorted(glob.glob(tag+"/*.npz"))]))
    Q=[q for q in Q if len(q[0])>=20]; g=np.concatenate([q[0][:,6] for q in Q]); return g,{k:np.concatenate([q[1][k] for q in Q]) for k in Q[0][1]},np.concatenate([[i]*len(q[0]) for i,q in enumerate(Q)]),np.concatenate([q[0][:,8] for q in Q])
if __name__=="__main__":
    mode,peso=sys.argv[1:3]; h=hashlib.sha256(open(peso,"rb").read()).hexdigest()[:10]; esc=D+f"escolha-{h}.json"; res=D+f"prova-{h}.json"
    if mode=="dev2":
        forward(peso,"dev2",h); cand=[(c,t,v) for c in(0,1) for t in TH for v in(0,1)]; g,S,_,_=run(h,"dev2",cand,1200); b=rates(S["m7"],g); best=None; R={k:rates(v,g) for k,v in S.items()}
        for k,r in R.items():
            ok="|" in k and r["12+"][0]>=b["12+"][0]-1 and r["5-12"][1]<=b["5-12"][1]+3; print(f"{k:12s}",r,"ok" if ok else "")
            if ok and (best is None or r["5-12"][0]>R[best]["5-12"][0]): best=k
        print("ESCOLHA (saida 0 faixa, 1 posicao | limiar | corte):",best,R.get(best)); json.dump(dict(peso=h,escolha=best,dev2=R),open(esc,"w"),indent=1)
    else:
        e=json.load(open(esc))["escolha"]; assert e and not os.path.exists(res),"no choice, or the test was already used"; c,t,v=e.split("|"); O={}
        for tag,ok in(("te",(0,)),("t5",(0,3))):
            forward(peso,tag,h); g,S,bl,C=run(h,tag,[(int(c),float(t) if "." in t else int(t),int(v))],10**6); k=[x for x in S if "|" in x][0]; o=O[tag]={x if x!=k else "rede":rates(y,g) for x,y in S.items()}
            q=C>=np.quantile(C,.9)
            for p in("m7","re"):
                if p in S: o["menos_"+p]={"5-12":boot(S[k],S[p],g,bl,5,12,ok),"12+":boot(S[k],S[p],g,bl,12,60,ok),"coladas 5-12":boot(S[k],S[p],g,bl,5,12,(1,)),"a mais 5-12":boot(S[k],S[p],g,bl,5,12,(3,)),"10% mais curvos, 5-12":boot(S[k][q],S[p][q],g[q],bl[q],5,12,ok)}
            np.savez_compressed(f"out/{h}/{tag}-notas.npz",g=g,bl=bl,C=C,**{x.replace("|","_"):y for x,y in S.items()})
        json.dump(dict(peso=h,escolha=e,**O),open(res,"w"),indent=1); print(json.dumps(O,indent=1))
