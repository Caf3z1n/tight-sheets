"""PHerc0500P2: one matched evaluation. Geometry and reporting are independent of torch."""
import itertools
from pathlib import Path

import numpy as np
import frozen
from sources import require, digest

METHODS = ('m7','v1','v2')
PAIRWISE = [('v1','m7'),('v2','m7'),('v2','v1')]
CLASSES = ('strict','glued','missed','extra','historical')
BINS = {'tight':(5,12),'wide':(12,60)}
HISTORIC = {
    'tight': {'m7':[44.3,1.8,53.9,0.0], 'v1':[56.5,3.7,39.4,0.4]},
    'wide':  {'m7':[64.5,0.0,33.8,1.7], 'v1':[67.5,0.0,24.8,7.8]},
}


def rays_at(grids, origin, center):
    where = np.asarray(origin)
    points, normals = {}, {}
    for winding, grid in enumerate(grids, 1):
        p, n = frozen.dense(grid, where, np.array([192]*3))
        if len(p)>400:
            points[winding] = p-where
            normals[winding] = frozen.orient(p,n,center)
    require(len(points)>=3, 'insufficient wraps')
    rays = frozen.make(points,normals,np.random.default_rng(int(where.sum())),where)
    require(len(rays)>=100 and np.isfinite(rays).all(), 'insufficient reference')
    return rays


def reference(grids, origins):
    require(len(grids)==13 and len(origins)==len(set(map(tuple,origins)))==24, 'wrong geometry inventory')
    def avg(g):
        return g[g[...,0]>0].mean(0)
    a,b = avg(grids[0]),avg(grids[12])
    center = a[1:] - 3*(b-a)[1:]
    data = {}
    for origin in sorted(origins,key=lambda v:'_'.join(map(str,v))):
        data[tuple(origin)] = rays_at(grids, origin, center)
    totals = [sum(int(((r[:,6]>=lo)&(r[:,6]<hi)).sum()) for r in data.values()) for lo,hi in BINS.values()]
    require(totals == [19039,22907], 'historical denominator mismatch: '+str(totals))
    return data


def inventory(rays):
    return [{'origin_zyx':list(o), 'sha256':digest(r.astype('<f4').tobytes()),
             'total':len(r), 'excluded_outside_bins':int(((r[:,6]<5)|(r[:,6]>=60)).sum())}
            for o,r in rays.items()]


def measure(masks,rays):
    require(set(masks)==set(METHODS), 'missing method')
    result = {b:{} for b in BINS}
    for method,mask in masks.items():
        require(mask.dtype==bool and mask.shape==(192,)*3,'non-binary or wrong shape')
        profile = frozen.profile(mask.astype('f4'),rays)
        score = frozen.score(profile,rays,.5)
        for name,(lo,hi) in BINS.items():
            selected = score[(rays[:,6]>=lo)&(rays[:,6]<hi)]
            result[name][method] = np.bincount(selected,minlength=4).tolist()
    return result


def stats(rows):
    # Whole matched blocks. Shared bootstrap indices, raw count weights.
    values = np.array([[row[m] for m in METHODS] for row in rows],dtype='i8')
    require(values.shape==(len(rows),3,4) and (values>=0).all(),'invalid count matrix')
    n = values.sum(axis=2)
    require(np.all(n==n[:,:1]), 'unmatched methods')
    x = values[n[:,0]>0]
    require(len(x)>=2,'insufficient matched blocks')
    idx = np.random.default_rng(0).integers(0,len(x),(2000,len(x)))
    batches = np.concatenate([x.sum(0,keepdims=True), x[idx].sum(1)])
    den = batches.sum(2,keepdims=True)
    counts = np.concatenate([batches, batches[:,:,[0]]+batches[:,:,[3]]],axis=2)
    def table(numerators):
        p = numerators/den[:,0]*100
        ci = np.percentile(p[1:],[2.5,97.5],axis=0)
        return {metric:dict(value=float(p[0,j]),ci95=ci[:,j].tolist()) for j,metric in enumerate(CLASSES)}
    rates = {m:table(counts[:,i]) for i,m in enumerate(METHODS)}
    diffs = {a+'-'+b:table(counts[:,METHODS.index(a)]-counts[:,METHODS.index(b)]) for a,b in PAIRWISE}
    return dict(pairs=int(den[0,0,0]),blocks=len(x),percent=rates,paired_pp=diffs)


def classify(by_bin):
    q = by_bin['tight']['paired_pp']
    w = by_bin['wide']['paired_pp']
    primary = q['v2-m7']['historical']
    conditions = {
        'gain_m7': primary['value']>=5 and primary['ci95'][0]>0,
        'glued_m7': q['v2-m7']['glued']['value']<=3,
        'keep_v1': q['v2-v1']['historical']['value']>=-1,
        'reduce_glued_v1': q['v2-v1']['glued']['ci95'][1]<0,
        'keep_wide': w['v2-m7']['historical']['value']>=-2,
    }
    discrepancies = []
    for name,baseline in HISTORIC.items():
        for m,expected in baseline.items():
            got = [round(by_bin[name]['percent'][m][k]['value'],1)for k in CLASSES[:4]]
            if got!=expected:
                discrepancies.append(dict(bin=name,method=m,expected=expected,observed=got))
    verdict = 'not_comparable' if discrepancies else ('success' if all(conditions.values()) else 'failure')
    return dict(outcome=verdict,checks=conditions,historical_differences=discrepancies,
                strict_loss_vs_v1=q['v2-v1']['strict']['value']<0)


def report(results,origins):
    require(len(results)==24 and {tuple(v['origin_zyx']) for v in results}==set(map(tuple,origins)), 'incomplete proof')
    data = {b:stats([v['counts'][b] for v in results])for b in BINS}
    require([data[b]['pairs'] for b in BINS]==[19039,22907], 'missing reference pairs')
    return dict(bins=data,decision=classify(data),classes=list(CLASSES[:4]),blocks=results)
