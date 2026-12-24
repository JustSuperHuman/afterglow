"""Consolidate individually audited pose corrections with a verified manifest.

Every new patch has to reference the same welded source vertices as this
actor. Keep all upstream sculpts in place. Order descriptor allocations
before deltas. Re-open the resulting stack and check its actual arrays.
"""
import argparse, hashlib, json, shutil
import numpy as np
from studio import W,PAIR
from bend_view import ready
from fit import apply_patch, pathof
from touch_up import start

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def run(who,source,dest,parts,expected=None):
    a,d=start(who,source,dest)
    base=(d/'base.txt').read_text().strip()
    files={p.name:digest(p) for p in sorted(d.glob('*.npz'))}
    receipt=dict(actor=who,source=source,base=base,baseDigest=digest(W/base/(who+'.glb')),existing=files.copy(),added={})
    assert not (W/dest/(who+'.glb')).exists()
    additions=[]
    for term in parts:
        hits=sorted(W.glob(term.replace('@',who)))
        assert hits and all(p.is_file() and p.suffix=='.npz' for p in hits),term
        additions.extend(hits)
    seen=set()
    for p in sorted(additions,key=lambda t:t.name):
        sha=digest(p)
        assert sha not in files.values() and p.name not in files,p
        grade=dict(sha256=sha,path=p.relative_to(W).as_posix())
        with np.load(p)as v:
            ix,keys=v['ix'],list(v['names'])
            assert len(set(keys))==len(keys) and len(set(ix))==len(ix)
            if 'descriptors' in v:
                records=json.loads(str(v['descriptors']))
                assert not len(ix) and [r['shape'] for r in records]==keys
                assert set(keys).isdisjoint(a.names)
                grade['supports']=len(records)
            else:
                assert len(ix) and len(keys)
                assert set(keys)<=set(a.names)
                assert ix.min()>=0 and ix.max()<len(a.p)
                assert np.array_equal(v['rawIndex'],a.first[ix])
            for f in ['p','n']:
                val=v[f]
                assert np.isfinite(val).all() and val.shape==(len(keys),len(ix),3)
                grade['max_'+f]=float(np.max(np.linalg.norm(val,axis=2),initial=0.))
            assert 'baseP' not in v,'Rest positions must already be frozen.'
            grade.update(count=len(ix),channels=len(keys),overlap=len(seen.intersection(ix)))
            seen.update(ix)
        out=d/p.name
        assert not out.exists()
        shutil.copyfile(p,out)
        assert digest(out)==sha
        apply_patch(a,out)
        files[p.name]=sha
        receipt['added'][p.name]=grade
        print(p.name,len(ix),'vertices',len(keys),'keys',grade['overlap'],'shared',sha[:14],flush=True)
    assert len(a.names)==len(set(a.names))==len(a.mesh['weights'])<=256
    if expected is not None:assert len(a.names)==expected,(len(a.names),expected)
    b=ready(who,dest)
    assert a.names==b.names and a.features==b.features
    assert a.mesh['extras']['targetNames']==a.names and b.mesh['extras']['targetNames']==a.names
    for k in ['P','N','J','W','f','first','welded']:
        assert np.array_equal(getattr(a,k),getattr(b,k)),k
    for k in ['POSITION','NORMAL']:
        delta=0.
        for j in range(0,len(a.names),10):
            v=a.morphs(k)[j:j+10]
            x=b.morphs(k)[j:j+10]
            delta=max(delta,float(np.max(abs(x-v))))
            assert np.isfinite(x).all()and np.isfinite(v).all()
        assert delta<1.5e-6,(k,delta)
        receipt['reopen_'+k]=delta
    receipt.update(count=len(files),channels=len(a.names))
    (d/'consolidated.json').write_text(json.dumps(receipt,indent=2))
    print('PASS',who,len(files),'patches',len(a.names),'curves',receipt['reopen_POSITION'],receipt['reopen_NORMAL'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who',choices=PAIR);p.add_argument('source');p.add_argument('dest')
    p.add_argument('parts',nargs='+')
    p.add_argument('--expected',type=int)
    run(**vars(p.parse_args()))

