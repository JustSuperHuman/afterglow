"""Consolidate only the new waist edits, preserving the original correction stack."""
import argparse
import fnmatch
import gc
import json

import numpy as np

from astrawaist_flow import BASE,PAIR,W,boundary,start
from fit import apply_patch


def pack(who,tag,dest,skip=()):
    a,folder=start(who,BASE[who],dest)
    src=W/'work'/tag/who
    paths=[f for f in sorted(src.glob('waistAstra*.npz'))
           if not any(fnmatch.fnmatchcase(f.stem,'*'+k+'*') for k in skip)]
    assert paths
    baseline=W/'work'/BASE[who]/who
    assert all((src/f.name).exists() for f in baseline.glob('*.npz'))
    support=boundary(a)
    names=set()
    vertices=[]
    for path in paths:
        with np.load(path) as f:
            vertices.append(f['ix'])
            names.update(f['names'].tolist())
    names=[k for k in a.names if k in names]
    assert all(('Hip' in k or 'Knee' in k or 'Waist' in k) and not k.endswith('Hip30') for k in names)
    cols=[a.names.index(k) for k in names]
    ix=np.unique(np.concatenate(vertices))
    assert support[ix].all()
    selection=np.ix_(cols,ix)
    pos0=a.morphs()[selection].copy()
    nor0=a.morphs('NORMAL')[selection].copy()
    x0=a.p[ix].copy()
    n0=a.N[a.first[ix]].copy()
    for path in paths:
        apply_patch(a,path)
    pos=a.morphs()[selection]-pos0
    nor=a.morphs('NORMAL')[selection]-nor0
    baseP=a.p[ix]-x0
    baseN=a.N[a.first[ix]]-n0
    # Match the bake's storage precision, retaining the displacement on each
    # welded vertex only where a base or animated control actually changes.
    pos[np.abs(pos).max(-1)<1.e-7]=0.
    nor[np.abs(nor).max(-1)<.000071]=0.
    baseP[np.abs(baseP).max(-1)<1.e-9]=0.
    baseN[np.abs(baseN).max(-1)<.000001]=0.
    active=(np.abs(pos).max(2)>0.)|(np.abs(nor).max(2)>0.)
    joints=active.any(1)
    keep=active.any(0)|(np.abs(baseP).max(1)>0.)|(np.abs(baseN).max(1)>0.)
    assert np.isfinite(pos).all() and np.isfinite(nor).all()
    assert np.isfinite(baseP).all() and np.isfinite(baseN).all()
    dp=baseP[keep].astype('f')
    dn=baseN[keep].astype('f')
    used=ix[keep]
    data=dict(ix=used,rawIndex=a.first[used],names=np.asarray(names)[joints],
              p=pos[joints][:,keep].astype('f'),n=nor[joints][:,keep].astype('f'))
    if np.any(dp) or np.any(dn):
        data.update(baseP=dp,baseN=dn)
    file=folder/(dest+'-Waist.npz')
    np.savez_compressed(file,**data)
    lo=x0[keep].min(0)
    hi=x0[keep].max(0)
    report=dict(source=tag,paths=[f.name for f in paths],base=BASE[who],controls=data['names'].tolist(),
        vertices=len(used),neutral=int(np.count_nonzero(np.linalg.norm(dp,axis=1))),bytes=file.stat().st_size,
        extent=[lo.tolist(),hi.tolist()],peakBaseMM=round(float(np.linalg.norm(dp,axis=1).max()*1000.),4))
    (folder/'waistAstraSources.json').write_text(json.dumps(report,indent=2))
    print(who,file.name,len(used),int(joints.sum()),report['neutral'],report['bytes'],report['peakBaseMM'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('src');ap.add_argument('dest')
    ap.add_argument('--who',choices=PAIR)
    ap.add_argument('--skip',nargs='*',default=[])
    opt=ap.parse_args()
    assert opt.dest.startswith('waistAstra')
    for who in ([opt.who]if opt.who else PAIR):
        pack(who,opt.src,opt.dest,opt.skip)
        gc.collect()
