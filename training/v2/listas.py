import sys,json,os,numpy as np
os.chdir("."); sys.argv=["x","0","0","te","0","1"]; sys.path.insert(0,"."); import b139s as b
old=json.load(open("../../training/blocos.json")); a=b.a
def elig(z0,z1):
    k=a[(a[:,0]>=z0)&(a[:,0]<z1)]; q,c=np.unique((k//192).astype(int),axis=0,return_counts=True); return (q[c>150]*192)
te=elig(6336,7872); usados={tuple(x) for x in old["te"]}|{tuple(int(v) for v in f[:-4].split("_")) for f in os.listdir("te")}; r=np.random.default_rng(20261230); te=[x for x in te.tolist() if tuple(x) not in usados]; dv=elig(5760,6144).tolist()
N=dict(dev=[dv[i] for i in sorted(r.permutation(len(dv))[:36])],te=[te[i] for i in sorted(r.permutation(len(te))[:100])],treino=old["treino"],ensaio=old["ensaio"])
tr=max(x[0] for x in N["treino"])+192; print(len(te),len(dv),{k:len(v) for k,v in N.items()},"treino ate z",tr,"controle z",min(x[0] for x in N["dev"]),max(x[0] for x in N["dev"])+192,"teste z",min(x[0] for x in N["te"]),"ensaio",[e[0] for e in N["ensaio"]]); json.dump(N,open("blocos.json","w"),separators=(",",":"))
