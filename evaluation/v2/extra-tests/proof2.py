"""PHerc0139. Paired discrimination only. No images, text or individual scores are exported."""
import json
import math
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.stats import rankdata
from sources import ROOT, S3, Grid, require, digest, chunks, chunk_key, save
import coverage139 as cov
import sites
import models

LOCK='18c7376c100ce2e382cd77a73a796cc9f8e4382e3b3820e4ae7a6acbdb57cfa8'
ARMS=('original','m7','v1','v2','fixed','fixed_minus','uniform_v2')
# Whole-patch shifts. V2 must beat every one of them, so a plain push of the mesh cannot pass as a gain.
UNIFORM=('fixed','fixed_minus','uniform_v2')
AXIS=np.arange(-6,6.01,.25,dtype='f4')
CENTRAL=np.zeros((128,128),bool)
CENTRAL[sites.TEST]=True


def registered():
    raw=(ROOT/'locais-tinta.json').read_bytes()
    require(digest(raw)==LOCK,'wrong ink site list')
    data=json.loads(raw)
    require(data['census']==cov.CENSUS and len(data['sites'])==12,'unregistered sites')
    return data


def surface_origin(item):
    return [0,item['y'],item['x']]


def assets(spec,sel):
    # The notebook has a single combined set of request/byte counters for both proofs.
    urls=set()
    for mesh in spec['surfaces'].values():
        urls.update(S3+mesh['prefix']+k+'.tif' for k in 'zyx')
    for case in spec['cases'].values():
        urls.update(cov.prefix(case,'supervision')+key for key in ('zarr.json','c/0/0'))
    for item in sel:
        case=spec['cases'][str(item['w'])]
        urls.update(cov.prefix(case,'inklabels')+key for key in ('zarr.json','c/0/0'))
        for grid in spec['volumes'].values():
            urls.add(S3+grid['prefix']+'.zarray')
            urls.update(S3+chunk_key(grid,k)for k in chunks(grid['metadata'],item['o']))
        grid=case['grid']
        urls.add(S3+grid['prefix']+'.zarray')
        urls.update(S3+chunk_key(grid,k)for k in chunks(grid['metadata'],surface_origin(item),(28,128,128)))
    return urls


def get_reader(store,spec):
    # No login, no remote code. Only the pinned weight and its HF delivery chain.
    info=spec['reader']
    src=info['url']
    require(src.startswith('https://huggingface.co/archie-fox/vesuvius-lite-onnx/resolve/'),'reader source')
    url=src
    for _ in range(4):
        store.check(info['size'])
        require(store.attempts<500,'request limit')
        store.attempts+=1
        try:
            response=store.http.open(urllib.request.Request(url,headers={'Accept-Encoding':'identity'}),timeout=60)
        except urllib.error.HTTPError as err:
            with err:
                if err.code not in (301,302,303,307,308):
                    raise
                url=urllib.parse.urljoin(url,err.headers['Location'])
                p=urllib.parse.urlsplit(url)
                require(p.scheme=='https' and (
                    (p.netloc=='huggingface.co' and p.path.startswith('/api/resolve-cache/models/archie-fox/vesuvius-lite-onnx/'))
                    # Hugging Face delivers from a different host per region. Its own domains only;
                    # the file itself is pinned by size and SHA-256 below.
                    or (p.port is None and p.username is None and p.netloc.endswith(('.hf.co','.huggingface.co')))),
                    'unapproved redirect host '+p.netloc.replace('/','')[:60])
                continue
        with response as r:
            require(r.status==200 and r.geturl()==url,'reader request')
            raw=r.read(info['size']+1)
            store.total+=len(raw)
        require(len(raw)==info['size'] and digest(raw)==info['sha256'],'reader hash')
        store.log[digest(src.encode())]=dict(bytes=len(raw),sha256=digest(raw))
        return raw
    raise RuntimeError('too many redirects')


def interpolate(vol,p):
    return map_coordinates(vol,p.T,order=1,mode='nearest',prefilter=False,output=np.float32)


def orient(ct,points,normals,stack,eligible):
    # A single coordinate convention per window, chosen without model outputs or labels.
    select=eligible&CENTRAL
    require(select.sum()>=256,'insufficient alignment support')
    q=points[select][::4]
    n=normals[select][::4]
    t=np.arange(-6,7)
    xyz=q[None]+t[:,None,None]*n[None]
    v=interpolate(ct,xyz.reshape(-1,3)).reshape(len(t),-1)
    native=stack[14+t][:,select][:,::4]
    correlations=[float(np.corrcoef(v[::s].ravel(),native.ravel())[0,1])for s in [1,-1]]
    require(np.isfinite(correlations).all() and max(correlations)>=.5
            and abs(correlations[0]-correlations[1])>=.02,'depth registration failure')
    sign=1 if correlations[0]>correlations[1]else -1
    return sign,max(correlations)


def center_shift(mask,points,normals,ok):
    """Midpoint of the unique closest connected run; unresolved or edge-truncated => unchanged."""
    q,n=points[ok],normals[ok]
    samples=q[:,None,:]+AXIS[None,:,None]*n[:,None,:]
    v=interpolate(mask.astype('f4'),samples.reshape(-1,3)).reshape(len(q),len(AXIS))>.5
    center=len(AXIS)//2
    lo=np.maximum.accumulate(np.where(~v,np.arange(len(AXIS)),-1),axis=1)+1
    hi=np.minimum.accumulate(np.where(~v,np.arange(len(AXIS)),len(AXIS))[:,::-1],axis=1)[:,::-1]-1
    dist=np.where(v,np.abs(np.arange(len(AXIS))-center),len(AXIS))
    ix=dist.argmin(axis=1)
    ids=np.arange(len(q))
    # A tie across distinct runs occurs iff the symmetric nearest samples straddle a negative centre.
    tie=~v[:,center]&v[ids,len(AXIS)-1-ix]
    good=v.any(axis=1)&~tie&(lo[ids,ix]>0)&(hi[ids,ix]<len(AXIS)-1)
    val=np.zeros(len(q),dtype='f4')
    val[good]=(AXIS[lo[ids,ix][good]]+AXIS[hi[ids,ix][good]])*.5
    raw=np.zeros(ok.shape,'f4')
    raw[ok]=val
    abstain=~ok.copy()
    abstain[ok]=~good
    return raw,abstain


def bound(raw,gaps,abstain,measured):
    limit=np.minimum(2.,.35*gaps.min(-1))
    proposal=np.where(abstain,0.,raw)
    actual=np.clip(proposal,-limit,limit)
    def jumps(delta):
        side=np.where(delta<0,gaps[...,0],gaps[...,1])
        return int(np.count_nonzero(measured&(np.abs(delta)>=side*.5)))
    return actual,dict(points=int(measured.sum()),abstentions=int(abstain[measured].sum()),
        limited=int((actual[measured]!=proposal[measured]).sum()),
        proposed_jumps=jumps(proposal),applied_jumps=jumps(actual),
        absolute_sum=float(abs(actual[measured]).sum()))


def view(stack,delta):
    require(stack.shape==(28,128,128) and np.isfinite(delta).all() and np.max(abs(delta))<=2,
            'depth bounds')
    z=np.arange(6,23)[:,None,None]+delta[None]
    k=np.floor(z).astype('i4')
    y,x=np.indices(delta.shape)
    slab=stack[k,y,x]*(1.-(z-k))+stack[k+1,y,x]*(z-k)
    padded=np.pad(slab.astype('f4'),((0,0),(64,64),(64,64)),mode='reflect')
    sd=float(padded.std())
    require(sd>1e-6,'constant stack')
    return np.ascontiguousarray((padded-padded.mean())/sd)[None,None]


def reader(raw):
    import onnxruntime as ort
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.inter_op_num_threads=1
    runtime=ort.InferenceSession(raw,sess_options=opts,providers=['CPUExecutionProvider'])
    inp,=runtime.get_inputs()
    require(len(inp.shape)==5 and all(not isinstance(a,int) or a==b
            for a,b in zip(inp.shape,(1,1,17,256,256))),'reader layout')
    def forward(x):
        scores=np.squeeze(runtime.run(None,{inp.name:x})[0])
        require(scores.shape==(256,256) and np.isfinite(scores).all(),'reader output')
        return scores[64:192,64:192]
    return forward


def auc(y,score):
    pos=int(y.sum());neg=len(y)-pos
    if not pos or not neg:return None
    return float((rankdata(score)[y].sum()-pos*(pos+1)/2)/(pos*neg))


def evaluate(stack,points,n,gaps,eligible,measured,truth,masks,read,sign):
    metrics={};aucs={}
    push={'original':0.,'fixed':float(sign),'fixed_minus':-float(sign)}
    for name in ARMS:
        if name in push:
            raw=np.full(eligible.shape,push[name])
            abstain=np.zeros_like(eligible)
        else:
            raw,abstain=center_shift(masks[name],points,n,eligible)
        applied,metrics[name]=bound(raw,gaps,abstain,measured)
        if name=='v2':
            # Same mean displacement as V2 in this window, without its local shape.
            push['uniform_v2']=float(applied[measured].mean())
        # Uniform controls move the full patch, even outside the comparison footprint.
        if name in UNIFORM:
            require(np.all(applied[measured]==raw[measured]) or name=='uniform_v2','fixed shift violates bound')
            applied=raw
        score=read(view(stack,applied*sign))
        aucs[name]=auc(truth[measured],score[measured])
    return dict(auc=aucs,motion=metrics,eligible=int(measured.sum()),
                positives=int(truth[measured].sum()))


def summary(blocks):
    require(len(blocks)==len(registered()['sites']),'incomplete paired study')
    valid=[v for v in blocks if all(v['auc'][name]is not None for name in ARMS)]
    motion={}
    for name in ARMS:
        totals={k:sum(v['motion'][name][k]for v in blocks)for k in blocks[0]['motion'][name]}
        totals['mean_abs_voxels']=totals.pop('absolute_sum')/totals['points']
        motion[name]=totals
    result=dict(outcome='inconclusive',defined=len(valid),blocks=blocks,motion=motion)
    if not valid:return result
    ix=np.random.default_rng(0).integers(0,len(valid),(2000,len(valid)))
    def table(values):
        vals=np.array(values)
        return dict(mean=float(vals.mean()),ci95=np.percentile(vals[ix].mean(1),[2.5,97.5]).tolist()
                    if len(vals)>1 else None)
    result['auc']={k:table([v['auc'][k]for v in valid])for k in ARMS}
    diffs={k:table([v['auc']['v2']-v['auc'][k]for v in valid])for k in ARMS if k!='v2'}
    result['v2_minus']=diffs
    if len(valid)>=6:
        passed=all(diffs[k]['ci95'][0]>0 for k in ('original',)+UNIFORM) and motion['v2']['applied_jumps']==0
        result['outcome']='success' if passed else 'failure'
    return result


def run(store,nets,out,state):
    config=sites.source()
    record=registered()
    chosen=record['sites']
    state['stage']='proof2-geometry'
    save(out/'state.json',state)
    grids=sites.surfaces(store,config)
    masks=cov.supports(config,store)
    require({str(w):digest(v.data)for w,v in masks.items()}==record['supervision'],'changed supervision')
    require(cov.select(config,grids,masks)==chosen,'site selection mismatch')
    save(out/'sites.json',record)
    state['stage']='proof2-registration'
    ct=Grid(store,config['volumes']['ct'])
    m7=Grid(store,config['volumes']['m7'])
    views={w:Grid(store,config['cases'][str(w)]['grid'])for w in sorted(set(v['w']for v in chosen))}
    prepared=[]
    for i,item in enumerate(chosen):
        store.check()
        w=item['w']
        mesh,pair=sites.setup(grids,w)
        p,n,gaps,ok=sites.full(mesh,pair,item)
        del mesh,pair
        p-=item['o']
        observed=ok&CENTRAL&masks[w].patch(item)
        require(observed.sum()>=256,'lost supervision')
        volume=ct.array(item['o'])
        m7.array(item['o'])
        stack=views[w].array(surface_origin(item),(28,128,128))
        sign,quality=orient(volume,p,n,stack,ok)
        prepared.append((p,n,gaps,ok,observed,sign,quality))
    del grids,masks
    state['stage']='proof2-inputs'
    save(out/'state.json',state)
    read=reader(get_reader(store,config))
    labels={}
    for w in views:
        case=config['cases'][str(w)]
        prefix=cov.prefix(case,'inklabels')
        require(json.loads(store.get(prefix+'zarr.json'))==case['meta'],'label metadata')
        labels[w]=cov.Annotation(case['meta'],store.get(prefix+'c/0/0'))
    truth=[labels[item['w']].patch(item)for item in chosen]
    require(len(store.log)==len(store.allowed)+1,'unaccounted data')
    save(out/'receipts-2.json',store.log)
    state.update(stage='proof2',completed_2=0)
    save(out/'state.json',state)
    blocks=[]
    v1,v2=nets
    for i,item in enumerate(chosen):
        store.check()
        p,n,gaps,ok,observed,sign,quality=prepared[i]
        volume=ct.array(item['o'])
        public=m7.array(item['o'])>0
        predictions={'m7':public,'v1':models.predict(v1,volume,public),
                     'v2':models.predict(v2[i%2],volume,public)}
        stack=views[item['w']].array(surface_origin(item),(28,128,128))
        row=evaluate(stack,p,n,gaps,ok,observed,truth[i],predictions,read,sign)
        row.update(index=i,depth_direction=sign,registration_r=quality)
        save(out/('proof2-%02d.json'%i),row)
        blocks.append(row)
        state.update(completed_2=len(blocks))
        save(out/'state.json',state)
        print('Proof 2: %d/%d'%(len(blocks),len(chosen)),flush=True)
    result=summary(blocks)
    save(out/'proof2.json',result)
    return result
