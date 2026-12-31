"""Recover the papyrus sheets that a surface model loses where sheets are tight. Training and test, public data only."""
import os,sys,json,time,glob,re,io,subprocess,traceback
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import urllib.request as U, urllib.parse as Q
W=os.environ.get("FOLHAS_TMP","/tmp/folhas"); OUT=os.environ.get("FOLHAS_OUT","/kaggle/working"); N=192; NN=np.array([N]*3)
CFG=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"blocos.json")))
# ---------------------------------------------------------------- public data
B="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
def url(k,tries=5):
    for a in range(tries):
        try: return U.urlopen(B+Q.quote(k),timeout=60).read()
        except U.HTTPError as e:
            if e.code in(403,404): return None
        except Exception: pass
        time.sleep(1+2*a)
    raise OSError(k)
def ls(prefix):
    out=[];tok=None
    while 1:
        x=U.urlopen(B+"?list-type=2&max-keys=1000&delimiter=/&prefix="+Q.quote(prefix)+(("&continuation-token="+Q.quote(tok,safe="")) if tok else ""),timeout=60).read().decode()
        out+=re.findall(r"<CommonPrefixes><Prefix>([^<]+)",x); m=re.search(r"<NextContinuationToken>([^<]+)",x)
        if not m: return out
        tok=m[1]
class Z:
    def __init__(s,p):
        import numcodecs
        s.p=p.rstrip("/")+"/"; m=json.loads(url(s.p+".zarray")); s.c=np.array(m["chunks"]); s.sh=np.array(m["shape"]); s.dec=numcodecs.get_codec(m["compressor"]) if m["compressor"] else None; s.sep=m.get("dimension_separator",".")
    def chunk(s,i):
        d=url(s.p+s.sep.join(map(str,i)))
        return np.zeros(s.c,np.uint8) if d is None else np.frombuffer(s.dec.decode(d) if s.dec else d,np.uint8).reshape(s.c)
    def get(s,o,n):
        o=np.array(o);n=np.array(n);out=np.zeros(n,np.uint8);a=o//s.c;b=(o+n-1)//s.c
        idx=[(i,j,k) for i in range(a[0],b[0]+1) for j in range(a[1],b[1]+1) for k in range(a[2],b[2]+1)]
        with ThreadPoolExecutor(8) as ex:
            for i,d in zip(idx,ex.map(s.chunk,idx)):
                g=np.array(i)*s.c;lo=np.maximum(g,o);hi=np.minimum(g+s.c,o+n)
                out[tuple(slice(l-q,h-q) for l,h,q in zip(lo,hi,o))]=d[tuple(slice(l-q,h-q) for l,h,q in zip(lo,hi,g))]
        return out
P139="PHerc0139/representations/predictions/surfaces/20250728140407-surface-"
VOL={"139":("PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0",P139+"20260413222639-surface-m7-L0-th0.2.zarr/0",P139+"20250701154204-surface-recto-090.zarr/0"),
     "500":("PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr/0","PHerc0500P2/representations/predictions/surfaces/20250820143440-surface-20260413222639-surface-m7-L0-th0.2.zarr/0",None)}
def meshes():
    import tifffile
    jobs=[]
    for tag,scroll,scan,pat in(("139","PHerc0139","20250728140407-9.362um",r"-w(0\d\d)_"),("500","PHerc0500P2","20250820143440-9.362um",r"wrap(\d\d)_")):
        for s in ls(scroll+"/segments/"):
            m=re.search(pat,s)
            if m: n=s.split("/")[2]; jobs.append((tag,int(m[1]),f"{s}mesh/{n.split('-')[0]}-on-{scan}.tifxyz/"))
    os.makedirs(W+"/mesh",exist_ok=True)
    def one(j):
        d=[url(j[2]+a+".tif") for a in "zyx"]
        if None in d: return
        np.save(f"{W}/mesh/{j[0]}_{j[1]:03d}.npy",np.stack([tifffile.imread(io.BytesIO(x)) for x in d],-1).astype(np.float32))
    with ThreadPoolExecutor(12) as ex: list(ex.map(one,jobs))
    n=[len(glob.glob(f"{W}/mesh/{t}_*.npy")) for t in("139","500")]; print("meshes",n); assert n==[37,13],n
def load_meshes(t): return {int(f[-7:-4]):np.load(f) for f in sorted(glob.glob(f"{W}/mesh/{t}_*.npy"))}
# ---------------------------------------------------------------- labels
def dense(g,o,n,pad=6,step=.6):
    ok=(g[...,0]>0); q=ok[:-1,:-1]&ok[1:,:-1]&ok[:-1,1:]&ok[1:,1:]; c=(g[:-1,:-1]+g[1:,1:])/2; q&=((c>o-pad-20)&(c<o+n+pad+20)).all(-1); i,j=np.where(q)
    if not len(i): return np.zeros((0,3)),np.zeros((0,3))
    a,b,c_,d=g[i,j],g[i+1,j],g[i,j+1],g[i+1,j+1]; L=max(np.percentile(np.linalg.norm(b-a,axis=1),98),np.percentile(np.linalg.norm(c_-a,axis=1),98)); k=int(np.ceil(min(L,40)/step)); P=[];M=[]; t=(np.arange(k)+.5)/k
    for u in t:
        for v in t:
            p=(1-u)*(1-v)*a+u*(1-v)*b+(1-u)*v*c_+u*v*d; m=((p>o-pad)&(p<o+n+pad)).all(1)
            if m.any():
                x=np.cross(((1-v)*(b-a)+v*(d-c_))[m],((1-u)*(c_-a)+u*(d-b))[m]); x/=np.linalg.norm(x,axis=1,keepdims=True)+1e-9; P.append(p[m]);M.append(x)
    return (np.concatenate(P),np.concatenate(M)) if P else (np.zeros((0,3)),np.zeros((0,3)))
def sdf(p,nn,o,n):
    from scipy.ndimage import distance_transform_edt as edt
    v=np.floor(p-o+.5).astype(int); m=((v>=0)&(v<n)).all(1); v=v[m];p=p[m]-o;nn=nn[m]
    if len(v)<400: return None
    id=np.full(tuple(n),-1,np.int32); id[tuple(v.T)]=np.arange(len(v)); _,ix=edt(id<0,return_indices=True); k=id[tuple(ix)].ravel()
    d=np.indices(tuple(n)).reshape(3,-1).T.astype(np.float32)-p[k].astype(np.float32); s=(d*nn[k].astype(np.float32)).sum(1); lat=np.sqrt(np.maximum((d*d).sum(1)-s*s,0)); s[lat>np.maximum(1.5,.35*np.abs(s))]=np.nan
    return s.reshape(tuple(n)).astype(np.float32)
def orient(p,nn,c):
    f=np.sign((nn[:,1]*(p[:,1]-c[0])+nn[:,2]*(p[:,2]-c[1])).sum()); return nn*(f if f else 1)
class S139:
    def __init__(s):
        s.ms=load_meshes("139"); v=s.ms[23]; v=v[v[...,0]>0]; z=np.arange(1500,9000,250); c=np.array([np.median(v[abs(v[:,0]-q)<200],0)[1:] if (abs(v[:,0]-q)<200).sum()>20 else [np.nan]*2 for q in z]); k=np.isfinite(c[:,0]); s.c=lambda q:np.array([np.interp(q,z[k],c[k,i]) for i in(0,1)]); s.no=[34,41,45,46]
class S500:
    def __init__(s):
        s.ms=load_meshes("500"); a,b=[s.ms[w][s.ms[w][...,0]>0].mean(0)[1:] for w in(1,13)]; c=a-3*(b-a); s.c=lambda q:c; s.no=[]
def sheets(S,o):
    P={};M={}
    for w in sorted(S.ms):
        p,nn=dense(S.ms[w],o,NN)
        if len(p)>=400: P[w]=p; M[w]=orient(p,nn,S.c(o[0]+96))
    return P,M
def train_block(S,vol,o):
    f=f"{W}/tr/%d_%d_%d.npy"%tuple(o); o=np.array(o)
    if os.path.exists(f): return
    P,M=sheets(S,o); L=[(w,sdf(P[w],M[w],o,NN)) for w in P]; L=[(w,s) for w,s in L if s is not None]
    if len(L)<3: return
    s=np.stack([x for _,x in L]); w=np.array([x for x,_ in L]); b=np.where(s>=0,s,np.inf); a=np.where(s<0,-s,np.inf); i=b.argmin(0); j=a.argmin(0); di=np.take_along_axis(b,i[None],0)[0]; dj=np.take_along_axis(a,j[None],0)[0]; gap=di+dj; ok=np.isfinite(gap)
    phi=np.where(ok,di/np.where(ok,np.maximum(gap,1e-6),1),0); bad=~ok|(w[j]-w[i]!=1)|np.isin(w[i],[34,41,45,46])|np.isin(w[j],[42,46])|(gap<3)
    if (~bad).mean()<.1: return
    x=np.stack([vol[0].get(o,NN),(phi*250).astype(np.uint8),np.where(ok,np.clip(np.where(ok,gap,0)*4,0,255),0).astype(np.uint8),bad.astype(np.uint8),(vol[1].get(o,NN)>0).astype(np.uint8)])
    np.save(f+".part.npy",x); os.replace(f+".part.npy",f)
def rehearsal(k):
    """blocks of other scrolls: only what m7 itself marks counts, so the network does not forget them"""
    r=np.random.default_rng(1000+k); name,ct,m7=CFG["ensaio"][k%len(CFG["ensaio"])]; f=f"{W}/re/{k:04d}_{name}.npy"
    if os.path.exists(f): return
    C=Z(ct);M=Z(m7)
    for _ in range(40):
        o=np.array([r.integers(int(s*.2),int(s*.8)) for s in M.sh])//192*192; m=M.get(o,NN)>0
        if .04<m.mean()<.4:
            c=C.get(o,NN)
            if (c==0).mean()<.05: np.save(f+".part.npy",np.stack([c,m.astype(np.uint8)])); os.replace(f+".part.npy",f); return
def builder(part,parts):
    S=S139(); vol=[Z(p) for p in VOL["139"][:2]]
    for i,o in enumerate(CFG["treino"]):
        if i%parts!=part: continue
        if time.time()>float(os.environ["FOLHAS_CONSTRUIR_ATE"]): break
        try:
            train_block(S,vol,o)
            if i//parts%3==0: rehearsal(i//3)
        except Exception as e: print("block",o,repr(e),flush=True)
# ---------------------------------------------------------------- rays and score (frozen in PROTOCOLO.md, same code as rays.py)
def make_rays(P,Nr,rng,n=400,M=20):
    from scipy.spatial import cKDTree as KD
    out=[]
    for w in sorted(P):
        if w+1 not in P: continue
        p=P[w];q=P[w+1];nn=Nr[w]; m=((p>M)&(p<N-M)).all(1); idx=np.where(m)[0]
        if len(idx)<200 or len(q)<200: continue
        idx=rng.choice(idx,min(n,len(idx)),replace=False); d,j=KD(q).query(p[idx],distance_upper_bound=60); k=np.isfinite(d); idx=idx[k];d=d[k];j=j[k]; v=q[j]-p[idx]; s=(v*nn[idx]).sum(1); k=(d>=3)&(s>.9*d)&((q[j]>4)&(q[j]<N-5)).all(1); T=KD(p); e,_=T.query(q[j]); k&=e>.8*d; idx=idx[k]
        if not len(idx): continue
        c=np.array([1-np.linalg.norm(nn[b].mean(0)) for b in T.query_ball_point(p[idx],14)]); out.append(np.c_[p[idx],q[j[k]],d[k],np.full(len(idx),w),c])
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0,9),np.float32)
def profile(vol,R):
    from scipy.ndimage import map_coordinates as mc
    res=[]
    for A,Q_,G in zip(R[:,:3],R[:,3:6],R[:,6]):
        E=min(G/2,4); t=np.arange(-E,G+E+1e-6,.25); x=A+(Q_-A)*(t/G)[:,None]; res.append((t,mc(vol,x.T,order=1,mode="nearest")))
    return res
def score(prof,R,thr):
    out=np.zeros(len(prof),np.int8)
    for i,((t,v),g) in enumerate(zip(prof,R[:,6])):
        tol=min(2.,.35*g); b=v>thr; ed=np.flatnonzero(np.diff(np.r_[0,b.astype(np.int8),0])); runs=[(t[s],t[f-1]) for s,f in zip(ed[::2],ed[1::2])]
        A=[k for k,(s,f) in enumerate(runs) if s<=tol and f>=-tol]; Q_=[k for k,(s,f) in enumerate(runs) if s<=g+tol and f>=g-tol]
        if set(A)&set(Q_): out[i]=1
        elif not A or not Q_: out[i]=2
        else: out[i]=3 if any(s>tol and f<g-tol for s,f in runs) else 0
    return out
def test_block(S,vol,o,tag):
    f=f"{W}/{tag}/%d_%d_%d.npz"%tuple(o); o=np.array(o)
    if os.path.exists(f): return
    P,M=sheets(S,o); R=make_rays({w:p-o for w,p in P.items()},M,np.random.default_rng(int(o.sum()))); R=R[~np.isin(R[:,7],S.no)]
    np.savez_compressed(f,ct=vol[0].get(o,NN),m7=vol[1].get(o,NN)>0,rays=R,**({"re":vol[2].get(o,NN)>0} if vol[2] else {}))
def test_builder():
    S=S139(); v=[Z(p) for p in VOL["139"]]
    for tag in("dev","te"):
        for o in CFG[tag]: test_block(S,v,o,tag)
    S=S500(); v=[Z(p) if p else None for p in VOL["500"]]
    for o in CFG["t5"]: test_block(S,v,o,"t5")
    open(W+"/teste_pronto","w").write("ok")
# ---------------------------------------------------------------- networks
LARG=tuple(int(x) for x in os.environ.get("FOLHAS_LARG","32,64,128,256,320").split(","))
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
def build(cls,kw,imp):
    import pydoc
    kw=dict(kw)
    for k in imp:
        if kw.get(k) is not None: kw[k]=pydoc.locate(kw[k])
    return pydoc.locate(cls)(input_channels=1,num_classes=2,deep_supervision=False,**kw)
def m7_net(folder=None):
    """the public checkpoint, or the same kind of network with random weights for a dry run"""
    import torch
    if folder is None:
        k=dict(n_stages=4,features_per_stage=[8,16,32,32],conv_op="torch.nn.modules.conv.Conv3d",kernel_sizes=[[3]*3]*4,strides=[[1]*3]+[[2]*3]*3,n_blocks_per_stage=[1,1,1,1],n_conv_per_stage_decoder=[1]*3,conv_bias=True,norm_op="torch.nn.modules.instancenorm.InstanceNorm3d",norm_op_kwargs=dict(eps=1e-5,affine=True),dropout_op=None,dropout_op_kwargs=None,nonlin="torch.nn.LeakyReLU",nonlin_kwargs=dict(inplace=True))
        return build("dynamic_network_architectures.architectures.unet.ResidualEncoderUNet",k,["conv_op","norm_op","dropout_op","nonlin"]),dict(kind="z")
    p=[f for f in glob.glob(folder+"/**/plans.json",recursive=True)][0]; folder=os.path.dirname(p); pl=json.load(open(p)); cf=pl["configurations"]["3d_fullres"]; ar=cf["architecture"]; net=build(ar["network_class_name"],ar["arch_kwargs"],ar["_kw_requires_import"])
    ck=torch.load(folder+"/fold_0/checkpoint_best.pth",map_location="cpu",weights_only=False)["network_weights"]; ck={k.replace("module.","").replace("_orig_mod.",""):v for k,v in ck.items()}; r=net.load_state_dict(ck,strict=False); print("m7 loaded; missing",len(r.missing_keys),"unexpected",len(r.unexpected_keys),"spacing",cf.get("spacing"),flush=True); assert not r.missing_keys
    sch=str(cf["normalization_schemes"][0]); ip=pl["foreground_intensity_properties_per_channel"]["0"]; print("normalization",sch,ip,flush=True)
    return net,(dict(kind="ct",lo=ip["percentile_00_5"],hi=ip["percentile_99_5"],mean=ip["mean"],std=ip["std"]) if "CT" in sch else dict(kind="z"))
def agrees(m,norm,dev):
    """before any training: does the loaded network give back the published m7 mask?"""
    import torch
    r=[]
    for f in sorted(glob.glob(W+"/tr/*_*_*.npy"))[:4]:
        x=np.load(f,mmap_mode="r"); s=(slice(32,160),)*3; ct=normalize(np.asarray(x[0]),norm)[s]; h=np.asarray(x[4])[s]>0
        with torch.no_grad(),torch.autocast(dev,torch.float16 if dev=="cuda" else torch.bfloat16): p=torch.sigmoid(m(torch.from_numpy(np.stack([ct,ct])[None]).to(dev))[0,0].float()).cpu().numpy()>.2
        r.append(2*(p&h).sum()/max(p.sum()+h.sum(),1))
    print("agreement with the published m7 mask (Dice)",np.round(r,3).tolist(),flush=True); return float(np.median(r))
def normalize(ct,n):
    x=ct.astype(np.float32)
    if n["kind"]=="ct": return (np.clip(x,n["lo"],n["hi"])-n["mean"])/max(n["std"],1e-8)
    return (x-x.mean())/max(float(x.std()),1e-8)
# ---------------------------------------------------------------- training
def sampler(seed,norm,C):
    rng=np.random.default_rng(seed); pool=[];ens=[];last=0
    while 1:
        if time.time()-last>60:
            for f in sorted(glob.glob(W+"/tr/*_*_*.npy")):
                if ".part" not in f and f not in [p[0] for p in pool]:
                    x=np.load(f,mmap_mode="r"); g=np.asarray(x[2][::3,::3,::3]); b=np.asarray(x[3][::3,::3,::3]); pool.append((f,x,.15+float(((b==0)&(g<48)).mean()),(float(np.asarray(x[0][::4,::4,::4]).mean()),float(np.asarray(x[0][::4,::4,::4]).std()))))
            ens=[np.load(f,mmap_mode="r") for f in sorted(glob.glob(W+"/re/*.npy")) if ".part" not in f]; last=time.time(); wt=np.array([p[2] for p in pool]); wt/=wt.sum()
        reh=len(ens)>3 and rng.random()<.25
        if reh: X=ens[rng.integers(len(ens))]; blk=None
        else: X=pool[rng.choice(len(pool),p=wt)][1]
        o=[int(rng.integers(0,N-C+1)) for _ in range(3)]; s=tuple(slice(a,a+C) for a in o)
        ct_=np.asarray(X[(0,)+s]); m7=np.asarray(X[(-1,)+s]).astype(np.float32)
        if norm["kind"]=="ct": ct=normalize(ct_,norm)
        else: t=np.asarray(X[0][::4,::4,::4]).astype(np.float32); ct=(ct_-t.mean())/max(t.std(),1e-6)
        if reh:
            from scipy.ndimage import maximum_filter
            band=m7.copy(); v=(maximum_filter(m7,7)>0).astype(np.float32); T=band*0; vp=v*0; w=v*0+.5
        else:
            phi=np.asarray(X[(1,)+s]).astype(np.float32)/250; g=np.asarray(X[(2,)+s]).astype(np.float32)/4; v=(np.asarray(X[(3,)+s])==0).astype(np.float32)
            if v.mean()<.2: continue
            d=np.minimum(phi,1-phi)*g; band=(d<=1.5).astype(np.float32); T=np.cos(np.pi*np.minimum(d/np.clip(g/2,1,6),1)).astype(np.float32); vp=v; w=np.clip(10/np.maximum(g,1),.5,2.5).astype(np.float32)
        M=m7.copy()
        if rng.random()<.4: a=[int(rng.integers(0,C-32)) for _ in range(3)]; h=[int(rng.integers(24,80)) for _ in range(3)]; M[tuple(slice(i,i+j) for i,j in zip(a,h))]=0
        x=[ct,M*2-1,band,T,v,vp,w]
        for ax in range(3):
            if rng.random()<.5: x=[np.flip(a,ax) for a in x]
        if rng.random()<.5: x=[a.transpose(0,2,1) for a in x]
        x[0]=x[0]*rng.uniform(.85,1.15)+rng.uniform(-.15,.15)+rng.normal(0,rng.uniform(0,.12),x[0].shape)
        yield np.stack([np.ascontiguousarray(a).astype(np.float32) for a in x])
def train(kind,hours,tiny=False,m7_folder=None):
    import torch,torch.nn.functional as F
    dev="cuda" if torch.cuda.is_available() else "cpu"; torch.backends.cudnn.benchmark=True; Comp,Aj=nets(); C=48 if tiny else 128
    if kind=="ajuste": net,norm=m7_net(None if tiny else m7_folder); m=Aj(net,norm); lr0=1e-4; bs=2
    else: norm=dict(kind="z"); m=Comp((8,16,32) if tiny else LARG); m.norm=norm; lr0=1e-3; bs=2
    m=m.to(dev); old_ck=(glob.glob(f"/kaggle/input/**/peso_{kind}.pt",recursive=True)+[f for f in [os.environ.get("FOLHAS_RETOMAR","")+f"/peso_{kind}.pt"] if os.path.exists(f)]+[None])[0]; done=0.
    if old_ck: q=torch.load(old_ck,map_location="cpu",weights_only=False); m.load_state_dict({k:(v.float() if v.is_floating_point() else v) for k,v in q["ema"].items()}); done=q["horas"]; print("resumed from",old_ck,round(done,2),"h",flush=True)
    elif kind=="complemento" and os.environ.get("FOLHAS_V1") and not tiny: q=torch.load(os.environ["FOLHAS_V1"],map_location="cpu",weights_only=True); m.load_state_dict({k:v.float() for k,v in q["ema"].items()}); m.norm=norm; lr0=5e-4; print("starts from version 1",flush=True)
    elif kind=="ajuste": a=agrees(m,norm,dev); assert tiny or a>.6,"the loaded network does not reproduce m7: stop"
    new=[p for n,p in m.named_parameters() if n.startswith("pos.")]; old=[p for n,p in m.named_parameters() if not n.startswith("pos.")]
    opt=torch.optim.AdamW([dict(params=old,k=1.),dict(params=new,k=10.)] if new else [dict(params=old,k=1.)],lr0,weight_decay=1e-3); sc=torch.amp.GradScaler(dev,enabled=dev=="cuda"); ema={k:v.detach().clone() for k,v in m.state_dict().items()}
    class D(torch.utils.data.IterableDataset):
        def __iter__(s): w=torch.utils.data.get_worker_info(); return sampler(17+(w.id if w else 0)+(100 if kind=="ajuste" else 0),norm,C)
    t0=time.time()-done*3600; it=0; L=[]; ck=f"{OUT}/peso_{kind}.pt"; saved=t0; dl=iter(torch.utils.data.DataLoader(D(),bs,num_workers=0 if tiny else 1,pin_memory=dev=="cuda",**({} if tiny else dict(prefetch_factor=3))))
    def save(): torch.save(dict(kind=kind,norm=norm,it=it,horas=(time.time()-t0)/3600,ema={k:(v.half() if v.is_floating_point() else v).cpu() for k,v in ema.items()}),ck+".part"); os.replace(ck+".part",ck)
    while 1:
        fr=(time.time()-t0)/(hours*3600)
        if fr>=1 or (tiny and it>=6) or time.time()-t0-done*3600>60*float(os.environ.get("FOLHAS_ETAPA_MIN","1e9")): break
        lr=lr0*min(1,(it+1)/200)*(.02+.98*.5*(1+np.cos(np.pi*fr)))
        for g in opt.param_groups: g["lr"]=lr*g["k"]
        try:
            b=next(dl).to(dev,non_blocking=True); x,band,T,v,vp,w=b[:,:2],b[:,2:3],b[:,3:4],b[:,4:5],b[:,5:6],b[:,6:7]
            with torch.autocast(dev,torch.float16 if dev=="cuda" else torch.bfloat16): y=m(x)
            y=y.float(); vw=v*w; ce=(F.binary_cross_entropy_with_logits(y[:,:1],band,reduction="none")*vw).sum()/vw.sum().clamp(min=1); p=torch.sigmoid(y[:,:1])*v; di=1-(2*(p*band).sum()+1)/(p.sum()+(band*v).sum()+1); pw=vp*w; po=(F.smooth_l1_loss(torch.tanh(y[:,1:2]),T,reduction="none",beta=.3)*pw).sum()/pw.sum().clamp(min=1)
            tight=(vp>0)&(w>10/12); cen=(tight&(T>.8)).float(); val=(tight&(T<-.8)).float(); sep=(F.softplus(-y[:,:1])*cen).sum()/cen.sum().clamp(min=50)+1.5*(F.softplus(y[:,:1])*val).sum()/val.sum().clamp(min=50)
            l=ce+di+2*po+sep; opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); sc.step(opt); sc.update()
        except torch.cuda.OutOfMemoryError:
            if bs==1 and C<=96: raise
            opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); (bs,C)=(1,C) if bs>1 else (1,96); print("out of memory: batch",bs,"side",C,flush=True); dl=iter(torch.utils.data.DataLoader(D(),bs,num_workers=1,pin_memory=True,prefetch_factor=3)); continue
        it+=1; L.append([float(ce.detach()),float(di.detach()),float(po.detach()),float(sep.detach())]); k=min(.999,(it+1)/(it+10))
        with torch.no_grad():
            for n,p_ in m.state_dict().items():
                if p_.is_floating_point(): ema[n].mul_(k).add_(p_,alpha=1-k)
        if it%100==0 or tiny: print(kind,it,np.mean(L[-100:],0).round(4).tolist(),f"{(time.time()-t0-done*3600)/it:.2f} s/step, blocks {len(glob.glob(W+'/tr/*.npy'))}, {fr:.0%}",flush=True)
        if time.time()-saved>float(os.environ.get('FOLHAS_GRAVAR_S','1200')): save(); saved=time.time()
    save(); print(kind,"done",it,"steps",flush=True)
# ---------------------------------------------------------------- test
def predictor(kind,tiny,m7_folder):
    import torch
    dev="cuda" if torch.cuda.is_available() else "cpu"; ck=torch.load(f"{OUT}/peso_{kind}.pt",map_location="cpu",weights_only=False); Comp,Aj=nets()
    m=Aj(*m7_net(None if tiny else m7_folder)) if kind=="ajuste" else Comp((8,16,32) if tiny else LARG); m.load_state_dict({k:(v.float() if v.is_floating_point() else v) for k,v in ck["ema"].items()}); m=m.to(dev).eval(); C=128; h=np.hanning(C+2)[1:-1]; G=torch.tensor((h[:,None,None]*h[None,:,None]*h[None,None]+1e-3).astype(np.float32),device=dev)
    @torch.no_grad()
    def run(ct,m7):
        x=torch.from_numpy(np.stack([normalize(ct,ck["norm"]),m7.astype(np.float32)*2-1])).float().to(dev); out=torch.zeros((2,N,N,N),device=dev); ww=torch.zeros((N,N,N),device=dev)
        for a in(0,64):
            for b in(0,64):
                for c in(0,64):
                    s=(slice(a,a+C),slice(b,b+C),slice(c,c+C))
                    with torch.autocast(dev,torch.float16 if dev=="cuda" else torch.bfloat16): y=m(x[(slice(None),)+s][None])[0].float()
                    out[(0,)+s]+=torch.sigmoid(y[0])*G; out[(1,)+s]+=(torch.tanh(y[1])+1)/2*G; ww[s]+=G
        return (out/ww).cpu().numpy()
    return run,m
def rates(s,g):
    r={}
    for n,a,b in(("5-12",5,12),("12+",12,60)):
        k=(g>=a)&(g<b); r[n]=dict(certo=round(float((s[k]==0).mean())*100,1),coladas=round(float((s[k]==1).mean())*100,1),perdida=round(float((s[k]==2).mean())*100,1),a_mais=round(float((s[k]==3).mean())*100,1),n=int(k.sum()))
    return r
def boot(a,b,g,bl,lo,hi,ok):
    m=(g>=lo)&(g<hi); d=(np.isin(a,ok).astype(float)-np.isin(b,ok))[m]; u,i=np.unique(bl[m],return_inverse=True); S=np.bincount(i,d);C=np.bincount(i); r=np.random.default_rng(0).integers(0,len(u),(4000,len(u))); v=S[r].sum(1)/C[r].sum(1)*100
    return dict(dif=round(d.mean()*100,1),ic95=np.percentile(v,[2.5,97.5]).round(1).tolist(),blocos=len(u))
def evaluate(kinds,tiny=False,m7_folder=None,tags=("te","t5")):
    res={}; TH=[.3,.4,.5,.6,.7,.8]; lim=2 if tiny else 999
    for kind in kinds:
        if not os.path.exists(f"{OUT}/peso_{kind}.pt"): continue
        run,_=predictor(kind,tiny,m7_folder); res[kind]={}
        def blocks(tag):
            for f in sorted(glob.glob(f"{W}/{tag}/*.npz"))[:lim]:
                d=np.load(f)
                if len(d["rays"])>=20: yield f,d,run(d["ct"],d["m7"])
        # choice on the kept-aside blocks of the training range
        R=[];P=[[],[]];s7=[]
        for f,d,y in blocks("dev"):
            r=d["rays"]; r=r[np.random.default_rng(0).permutation(len(r))[:1500]]; R.append(r); s7.append(score(profile(d["m7"].astype(np.float32),r),r,.5)); [P[c].extend(profile(y[c],r)) for c in(0,1)]
        R=np.concatenate(R); g=R[:,6]; b7=rates(np.concatenate(s7),g); best=None; grid=[]
        for c in(0,1):
            for t in TH:
                q=rates(score(P[c],R,t),g); grid.append([["faixa","posicao"][c],t,q]); ok=q["12+"]["certo"]>=b7["12+"]["certo"]-1 and q["5-12"]["coladas"]<=b7["5-12"]["coladas"]+3
                if ok and (best is None or q["5-12"]["certo"]>best[2]): best=(c,t,q["5-12"]["certo"])
        if best is None: best=max(((c,t,q["5-12"]["certo"]+q["12+"]["certo"]) for (n,t,q),c in zip(grid,[0]*len(TH)+[1]*len(TH))),key=lambda x:x[2])
        res[kind]["escolha"]=dict(saida=["faixa","posicao"][best[0]],limiar=best[1],m7=b7,grade=grid)
        print(kind,"choice on the kept-aside blocks:",["faixa","posicao"][best[0]],best[1],"| best:",next(q for n,t,q in grid if n==["faixa","posicao"][best[0]] and t==best[1]),"| m7:",b7,flush=True)
        for tag in tags:
            R=[];s=[];pub={"m7":[],"re":[]};bl=[]
            for i,(f,d,y) in enumerate(blocks(tag)):
                r=d["rays"]; R.append(r); bl+=[i]*len(r); s.append(score(profile(y[best[0]],r),r,best[1]))
                for k in pub:
                    if k in d.files: pub[k].append(score(profile(d[k].astype(np.float32),r),r,.5))
                np.save(f"{OUT}/pred_{kind}_{tag}_{os.path.basename(f)[:-4]}.npy",np.packbits(y[best[0]]>best[1]))
                if i<4: picture(d,y[best[0]]>best[1],f"{OUT}/imagem_{kind}_{tag}_{i}.png")
            R=np.concatenate(R);g=R[:,6];bl=np.array(bl);s=np.concatenate(s);ok=(0,3) if tag=="t5" else (0,); o=res[kind][tag]=dict(rede=rates(s,g))
            for k,v in pub.items():
                if v: v=np.concatenate(v); o[k]=rates(v,g); o["menos_"+k]={"5-12":boot(s,v,g,bl,5,12,ok),"12+":boot(s,v,g,bl,12,60,ok),"coladas_5-12":boot(s,v,g,bl,5,12,(1,)),"a_mais_5-12":boot(s,v,g,bl,5,12,(3,))}
        json.dump(res[kind],open(f"{OUT}/resultado_{kind}.json","w"),indent=1); print(json.dumps({k:v for k,v in res[kind].items() if k!="escolha"},indent=1),flush=True)
def picture(d,p,out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig,a=plt.subplots(1,3,figsize=(18,6.4))
    for x,m,t in zip(a,(None,d["m7"][96],p[96]),("CT","public m7","this network")):
        x.imshow(d["ct"][96],cmap="gray"); x.axis("off"); x.set_title(t)
        if m is not None: x.imshow(np.ma.masked_where(~m,m),cmap="autumn",alpha=.7)
    plt.tight_layout(); plt.savefig(out,dpi=60); plt.close()
def onnx(kind,tiny,m7_folder):
    import torch
    _,m=predictor(kind,tiny,m7_folder); torch.onnx.export(m.cpu().float(),torch.zeros(1,2,128,128,128),f"{OUT}/{kind}.onnx",input_names=["ct_m7"],output_names=["faixa_posicao"],opset_version=17,dynamo=False); print(kind,"onnx ok")
if __name__=="__main__":
    for d in("tr","re","dev","te","t5"): os.makedirs(f"{W}/{d}",exist_ok=True)
    a=sys.argv; tiny=os.environ.get("FOLHAS_SECO")=="1"; mf=os.environ.get("FOLHAS_M7")
    if a[1]=="malhas": meshes()
    elif a[1]=="blocos": builder(int(a[2]),int(a[3]))
    elif a[1]=="teste": test_builder()
    elif a[1]=="treinar": train(a[2],float(a[3]),tiny,mf)
    elif a[1]=="medir": evaluate(a[2:],tiny,mf)
    elif a[1]=="ensaio_medir": evaluate(a[2:],tiny,mf,())
    elif a[1]=="onnx": onnx(a[2],tiny,mf)
