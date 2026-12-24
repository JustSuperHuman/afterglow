"""Rebase the complete solved lower body on the current arm trials.

Copy only the lower-body control difference, once, by material identity.
On Mr, the older thoracic surface no longer exists on the new base, so
evaluate the same softening operator on the new posterior surface itself.
Keep the material-transfer assertions and all other rig fields intact.
"""
import argparse
import gc
import hashlib
import json
import time

import numpy as np
import torch

from astrawaist_flow import PAIR,W,apply_patch,boundary,start
from astrawaist_lumbar import posterior
from bend_view import ready
from material_transfer import combine
from studio import Model

TARGET={PAIR[0]:'proportionM15',PAIR[1]:'proportionF15'}
KINDS=[('POSITION','p',2.e-7),('NORMAL','n',.00012)]


def lower(k):
    return ('Hip'in k or 'Knee'in k or 'Waist'in k) and not k.endswith('Hip30')


def arms(a):
    """All original curve values outside the permitted controls, including both arms."""
    sums={}
    for side in ['Left','Right','Other']:
        labels=[k for k in a.names if not lower(k) and
            (side in k if side!='Other' else not ('Left'in k or 'Right'in k))]
        sig=hashlib.sha256()
        for label in labels:
            sig.update(label.encode())
            for kind,_,_ in KINDS:
                sig.update(np.ascontiguousarray(a.morphs(kind)[a.names.index(label)]))
        sums[side]=dict(count=len(labels),sha256=sig.hexdigest())
    return sums


def merge(who,src,dest,parent):
    t=time.monotonic()
    a,folder=start(who,parent,dest)
    b=ready(who,src)
    origin=W/'work'/src/who
    base=Model(who,(origin/'base.txt').read_text().strip())
    assert a.names==b.names and a.joints==b.joints
    assert np.array_equal(a.offsets,b.offsets)
    assert len(a.ps)==len(b.ps)
    for x,y in zip(a.ps,b.ps):
        assert x['material']==y['material']
        assert np.array_equal(a.g.accessor(x['indices']),b.g.accessor(y['indices']))
    before=arms(a)
    keep=np.zeros(len(a.p),bool)
    files=[]
    proof=None
    for path in sorted(origin.glob('*.npz')):
        if not path.stem.startswith(('waist','corsage','inseam')):continue
        with np.load(path)as d:
            if 'names' not in d or 'rawIndex' not in d:continue
            assert all(lower(k)for k in d['names']),path
            raw=d['rawIndex']
            j=a.welded[raw]
            assert np.array_equal(a.first[j],raw)
            assert np.array_equal(b.first[d['ix']],raw)
            keep[j]=True
            files.append(path.name)
            if 'baseP' in d:
                assert proof is None,'Use a consolidated source.'
                proof=dict(d)
    assert proof is not None and len(files)>=3
    # Reuse all approved static details with identical material surfaces.
    P=np.zeros_like(a.p)
    N=np.zeros_like(a.p)
    core=a.welded[proof['rawIndex']]
    plane=a.head('LeftUpLeg')[2]
    back=(a.p[:,2]<plane)&(a.p[:,1]>a.hy+.069)&(a.p[:,1]<a.hh+.008)&(abs(a.p[:,0])<.065)
    P[core]=proof['baseP']
    N[core]=proof['baseN']
    if who==PAIR[0]:
        assert not np.any(proof['p'][:,back[core]]) and not np.any(proof['n'][:,back[core]])
        P[back]=0.;N[back]=0.
        current=posterior(a)
        assert back[current['ix']].all()
        P[current['ix']]=current['baseP']
        N[current['ix']]=current['baseN']
        keep[current['ix']]=True
    # Leave every previously changed point beyond the reprojected strip
    # alone. Keep old dynamic responses even where only an adjacent normal
    # differs, without replacing the most recent base normal at that seam.
    different=np.any(a.P[a.first]!=base.P[a.first],1)
    leave=keep&different&~back
    assert not np.any(P[leave]) and not np.any(N[leave])
    keep[leave]=False
    sel=np.flatnonzero(keep)
    raw=a.first[sel]
    remap=b.welded[raw]
    assert np.array_equal(b.first[remap],raw)
    allowed=[i for i,name in enumerate(a.names)if lower(name)]
    delta={}
    unconstrained=~keep
    check=b.welded[a.first]
    skipped={}
    targets={}
    for kind,field,eps in KINDS:
        fit=a.morphs(kind)
        goal=b.morphs(kind)
        values=goal[np.ix_(allowed,remap)]
        targets[field]=values
        diff=values-fit[np.ix_(allowed,sel)]
        # Ignore only roundoff below the storage precision of the source.
        diff[np.abs(diff).max(-1)<eps*.05]=0.
        delta[field]=diff
        outside=max(float(np.max(np.abs(fit[h]-goal[h,check])[unconstrained]))for h in allowed)
        skipped[field]=outside
        assert outside<eps,(who,kind,'uncovered dependency',outside)
    active=(np.abs(delta['p']).max(2)>0.)|(np.abs(delta['n']).max(2)>0.)
    rows=active.any(1)
    used=active.any(0)|(abs(P[sel]).max(1)>0.)|(abs(N[sel]).max(1)>0.)
    ix=sel[used]
    r=a.first[ix]
    conflicts=np.any(a.P[r]!=base.P[r],1)
    normal_difference=np.any(a.N[r]!=base.N[r],1)
    assert not np.any(conflicts&~back[ix]),'a different rest change extends beyond the back'
    held_normals=normal_difference&~back[ix]
    assert not np.any(N[ix][held_normals]) and not np.any(P[ix][held_normals])
    held=a.N[r[held_normals]].copy()
    assert np.array_equal(a.J[r],base.J[r]) and np.array_equal(a.D[r],base.D[r])
    skin_roundoff=float(abs(a.W[r]-base.W[r]).max())
    assert skin_roundoff<1.e-7,skin_roundoff
    names=np.asarray(a.names)[np.asarray(allowed)[rows]]
    payload=dict(ix=ix,rawIndex=r,names=names,baseP=P[ix].astype('f'),baseN=N[ix].astype('f'),
                 **{key:d[rows][:,used].astype('f')for key,d in delta.items()})
    assert all(np.isfinite(payload[key]).all()for key in ['p','n','baseP','baseN'])
    assert not np.any((~boundary(a)[ix])&((abs(payload['baseP']).max(1)>0.)|(abs(payload['baseN']).max(1)>0.)))
    path=folder/(dest+'-Waist.npz')
    np.savez_compressed(path,**payload)
    apply_patch(a,path)
    assert np.allclose(a.N[r[held_normals]],held,rtol=0.,atol=1.e-7)
    assert before==arms(a)
    residual={}
    for kind,key,eps in KINDS:
        after=a.morphs(kind)[np.ix_(allowed,sel)]
        residual[key]=float(abs(after-targets[key]).max())
        assert residual[key]<eps,(who,kind,residual[key])
    report=dict(source=src,parent=parent,base=(folder/'base.txt').read_text().strip(),
        transfer=dest+':'+dest+'-Waist',files=files,vertices=len(ix),keys=names.tolist(),
        reprojectedRestVertices=int(conflicts.sum()),reprojectedNormalVertices=int(normal_difference.sum()),
        controllerOverlapOnBack=int(np.sum(conflicts&active[:,used].any(0))),
        differenceOutsideBack=int(np.sum(conflicts&~back[ix])),
        reservedOutsideBack=int(leave.sum()),
        retainedSourceNormals=int(held_normals.sum()),
        skinRoundoff=skin_roundoff,maxUncoveredDifference=skipped,fitError=residual,
        unchangedControlHashes=before,bytes=path.stat().st_size)
    (W/'metrics'/f'{dest}-{who}-merged.json').write_text(json.dumps(report,indent=2))
    print('assembled',who,'on',parent,len(ix),len(names),'rest',int(conflicts.sum()),
          'error',residual,'seconds',round(time.monotonic()-t,2),flush=True)


def verify(who,dest,parent,proof):
    term=dest+':'+dest+'-Waist'
    combine(who,parent,proof,[term],False)
    gc.collect()
    report=W/'metrics'/f'{dest}-{who}-merged.json'
    d=json.loads(report.read_text())
    a=ready(who,proof)
    assert d['unchangedControlHashes']==arms(a)
    old=W/'work'/dest/who/(dest+'-Waist.npz')
    new=W/'work'/proof/who/old.name
    with np.load(old)as x,np.load(new)as y:
        assert set(x.files)==set(y.files)
        for k in x.files:
            assert np.array_equal(x[k],y[k]),k
    d['verifiedTransfer']=proof
    report.write_text(json.dumps(d,indent=2))
    print('transferred and verified both arm fields',who,term,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('src');ap.add_argument('dest')
    ap.add_argument('--who',choices=PAIR)
    ap.add_argument('--parent')
    ap.add_argument('--verify')
    ap.add_argument('--verify-only',action='store_true')
    opt=ap.parse_args()
    assert opt.dest.startswith('waistAstra')
    if opt.verify:assert opt.verify.startswith('waistAstra')
    torch.set_num_threads(1)
    names=[opt.who] if opt.who else PAIR
    for who in names:
        if not opt.verify_only:merge(who,opt.src,opt.dest,opt.parent or TARGET[who])
        gc.collect()
    if opt.verify:
        for who in names:
            verify(who,opt.dest,opt.parent or TARGET[who],opt.verify)
            gc.collect()
