import numpy as np,json,urllib.request as U,urllib.parse as Q,numcodecs,time
from scipy.ndimage import distance_transform_edt as edt
from concurrent.futures import ThreadPoolExecutor as T
B="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
class Z:
    def __init__(s,path):
        s.p=path.rstrip("/")+"/"; m=json.loads(U.urlopen(B+Q.quote(s.p+".zarray"),timeout=60).read())
        s.c=np.array(m["chunks"]); s.sh=np.array(m["shape"]); s.dec=numcodecs.get_codec(m["compressor"]) if m["compressor"] else None; s.sep=m.get("dimension_separator",".")
    def chunk(s,i):
        k=s.p+s.sep.join(map(str,i))
        for a in range(5):
            try: d=U.urlopen(B+Q.quote(k),timeout=60).read(); break
            except U.HTTPError as e:
                if e.code in(403,404): return np.zeros(s.c,np.uint8)
                time.sleep(1+a)
            except Exception: time.sleep(1+a)
        else: raise OSError(k)
        return np.frombuffer(s.dec.decode(d) if s.dec else d,np.uint8).reshape(s.c)
    def get(s,o,n):
        o=np.array(o); n=np.array(n); out=np.zeros(n,np.uint8); a=o//s.c; b=(o+n-1)//s.c
        idx=[(i,j,k) for i in range(a[0],b[0]+1) for j in range(a[1],b[1]+1) for k in range(a[2],b[2]+1)]
        with T(8) as ex:
            for i,d in zip(idx,ex.map(s.chunk,idx)):
                g=np.array(i)*s.c; lo=np.maximum(g,o); hi=np.minimum(g+s.c,o+n)
                out[tuple(slice(l-q,h-q) for l,h,q in zip(lo,hi,o))]=d[tuple(slice(l-q,h-q) for l,h,q in zip(lo,hi,g))]
        return out
def dense(g,o,n,pad=6,step=.6):
    """points and normals of a quad grid inside a block, bilinear, ~step voxels apart"""
    ok=(g[...,0]>0); q=ok[:-1,:-1]&ok[1:,:-1]&ok[:-1,1:]&ok[1:,1:]
    c=(g[:-1,:-1]+g[1:,1:])/2; q&=((c>o-pad-20)&(c<o+n+pad+20)).all(-1)
    i,j=np.where(q)
    if not len(i): return np.zeros((0,3)),np.zeros((0,3))
    a,b,c_,d=g[i,j],g[i+1,j],g[i,j+1],g[i+1,j+1]
    L=max(np.percentile(np.linalg.norm(b-a,axis=1),98),np.percentile(np.linalg.norm(c_-a,axis=1),98)); k=int(np.ceil(min(L,40)/step))
    P=[];N=[]
    t=(np.arange(k)+.5)/k
    for u in t:
        for v in t:
            p=(1-u)*(1-v)*a+u*(1-v)*b+(1-u)*v*c_+u*v*d
            m=((p>o-pad)&(p<o+n+pad)).all(1)
            if m.any():
                du=((1-v)*(b-a)+v*(d-c_))[m]; dv=((1-u)*(c_-a)+u*(d-b))[m]; nn=np.cross(du,dv); nn/=np.linalg.norm(nn,axis=1,keepdims=True)+1e-9
                P.append(p[m]);N.append(nn)
    return (np.concatenate(P),np.concatenate(N)) if P else (np.zeros((0,3)),np.zeros((0,3)))
def sdf(p,nn,o,n):
    """signed distance to one sheet, positive outwards; nan where the sheet does not cover"""
    v=np.floor(p-o+.5).astype(int); m=((v>=0)&(v<n)).all(1); v=v[m];p=p[m]-o;nn=nn[m]
    if len(v)<400: return None
    id=np.full(tuple(n),-1,np.int32); id[tuple(v.T)]=np.arange(len(v))
    _,ix=edt(id<0,return_indices=True); k=id[tuple(ix)]
    gz=np.indices(tuple(n)).reshape(3,-1).T.astype(np.float32)
    d=gz-p[k.ravel()]; s=(d*nn[k.ravel()]).sum(1); lat=np.sqrt(np.maximum((d*d).sum(1)-s*s,0))
    s[lat>np.maximum(1.5,.35*np.abs(s))]=np.nan
    return s.reshape(tuple(n)).astype(np.float32)
def orient(p,nn,c):  # outwards from the umbilicus
    f=np.sign((nn[:,1]*(p[:,1]-c[0])+nn[:,2]*(p[:,2]-c[1])).sum()); return nn*(f if f else 1)
