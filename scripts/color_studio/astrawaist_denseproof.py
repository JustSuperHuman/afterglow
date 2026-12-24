"""Check the ordered incremental patches, unchanged arm curves and runtime drivers."""
from astrawaist_denseverify import *
import hashlib

torch.set_num_threads(2)
set_num_threads(2)


def digest(items):
    h=hashlib.sha256()
    for value in items:h.update(np.ascontiguousarray(value).view(np.uint8))
    return h.hexdigest()


def state(a,names):
    rows=[a.names.index(k) for k in names]
    return dict(static=digest([a.P,a.N,a.J,a.W,a.D,a.first]),
                independent=digest(a.morphs(kind)[i] for kind in ('POSITION','NORMAL') for i in rows))


def proof(who,tag,reference=None,timeline='set100',central=False):
    assert tag.startswith(PREFIX)
    base=reference or BASE[who]
    a=ready(who,base)
    existing=list(a.names)
    used=set(controls(a)[0])
    outside=[k for k in existing if k not in used]
    old=state(a,outside)
    folder=W/'work'/tag/who
    files=sorted(folder.glob('*'+tag+'*.npz'))
    assert len(files) in (1,2)
    for f in files:apply_patch(a,f)
    assert existing==a.names[:len(existing)]
    assert state(a,outside)==old
    assert len(a.names)<=256 and len(set(a.names))==len(a.names)
    with np.load(files[-1]) as d:
        assert not {'baseP','baseN'}.intersection(d)
        ids=d['ix']
        assert boundary(a)[ids].all()
        assert np.array_equal(a.first[ids],d['rawIndex'])
        assert len(np.unique(ids))==len(ids)
        assert np.isfinite(d['p']).all() and np.isfinite(d['n']).all()
        keys=list(d['names'])
    cols=[a.names.index(k) for k in keys]
    support=None
    if central:
        x,y,z=(a.p[ids]*1000.).T
        h=y-1000.*a.hy
        assert not np.any((np.abs(x)>=84.)&(h>=-12.))
        assert not np.any((np.abs(x)>=38.)&(h>=28.)&(z>=110.))
        support=dict(minimumXYZ=np.round(np.min(a.p[ids]*1000.,0),3).tolist(),
                     maximumXYZ=np.round(np.max(a.p[ids]*1000.,0),3).tolist(),
                     heightAboveHipMM=[round(float(h.min()),3),round(float(h.max()),3)],
                     separateFromLateralGate=True)
    added=a.names[len(existing):]
    assert len(added)%2==0
    assert len(added)<=(8 if who=='mr-color' else 12)
    assert set(added).issubset(controls(a)[0])
    sample=Reader(a,timeline)
    sel=np.unique(np.r_[np.arange(0,sample.steps[-1],359),[5505,24889,25413,26078]])
    m,c=read(a,sample,sel)
    weights=coefficients(a,m)
    gap=0. if not added else np.max(np.abs(weights[:,len(existing):]-c[:,len(existing):]))
    assert gap<.00002
    neutral=np.asarray(a.weights(a.bind()[0]))
    assert np.max(np.abs(neutral[cols]))<.0000001
    kinds=('POSITION','NORMAL')
    expected={kind:a.morphs(kind)[np.ix_(cols,ids)].copy() for kind in kinds}
    keep=np.ones(len(a.p),bool)
    keep[ids]=False
    outside_hash=digest(a.morphs(kind)[i,keep] for kind in kinds for i in cols)
    expected_names=list(a.names)
    del a
    gc.collect()
    b=ready(who,tag)
    assert expected_names==b.names
    assert state(b,outside)==old
    # Reading the inherited stack from NTFS puts Dense before Joined and Trim.
    # Explicit application to an already loaded actor puts the patch last.
    # Require bit identity outside its support and compare the two single-
    # precision addition orders inside the patch down to sub-micron scale.
    assert outside_hash==digest(b.morphs(kind)[i,keep] for kind in kinds for i in cols)
    replay={k:float(np.abs(b.morphs(k)[np.ix_(cols,ids)]-expected[k]).max()) for k in kinds}
    print('ordered replay variation',replay,flush=True)
    assert replay['POSITION']<2.e-8 and replay['NORMAL']<5.e-7
    payload=dict(base=base,trial=tag,originalShapes=len(existing),finalShapes=len(b.names),
            descriptorPairs=len(added)//2,driverError=float(gap),neutralPeak=float(np.max(abs(neutral[cols]))),
            changedVertices=int(len(ids)),independentControls=len(outside),**old,unchangedOutside=outside_hash,
            replayOrderMax=replay,
            orderedPatches=[file.name for file in files])
    if support:payload['support']=support
    print(payload,flush=True)
    (W/'metrics'/f'{tag}-{who}-proof.json').write_text(json.dumps(payload,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    p.add_argument('--reference')
    p.add_argument('--timeline',default='set100')
    p.add_argument('--central',action='store_true')
    o=p.parse_args()
    for who in o.who:proof(who,o.tag,o.reference,o.timeline,o.central)
