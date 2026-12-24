"""Return a sculpt authored on the serialized mesh to the build stack.

A frozen rest adjustment may change the sorted welded row order. Primitive
order and raw corner identity must agree, as must each complete weld group.
Reject splits, joins and positional mismatch before writing any output.
"""
from studio import *
from bend_view import ready
import argparse
from hashlib import sha256

def run(who,baked,stack,dest,files):
    a=Model(who,baked)
    b=ready(who,stack)
    assert np.array_equal(a.offsets,b.offsets)
    assert len(a.p)==len(b.p)
    mapping=b.welded[a.first]
    assert len(np.unique(mapping))==len(b.p)
    assert np.array_equal(a.first,b.first[mapping])
    assert np.array_equal(b.welded,mapping[a.welded])
    assert np.array_equal(mapping[a.f],b.f)
    err=np.max(np.linalg.norm(a.p-b.p[mapping],axis=1))
    print(who,baked,stack,len(a.p),'peak rest error (m)',err,flush=True)
    assert err<.000002,err
    target=W/'work'/dest/who
    target.mkdir(exist_ok=True,parents=True)
    for term in files:
        src=sorted(W.glob(term.replace('@',who)))
        assert src,term
        for p in src:
            assert p.suffix=='.npz'
            d=dict(np.load(p))
            assert np.array_equal(d['rawIndex'],a.first[d['ix']])
            d['ix']=mapping[d['ix']]
            assert np.array_equal(d['rawIndex'],b.first[d['ix']])
            d['source_sha256']=sha256(p.read_bytes()).hexdigest()
            v=target/p.name
            if v.is_file():
                fresh=np.load(v)
                assert set(fresh)==set(d) and all(np.array_equal(fresh[k],d[k])for k in d)
            else:np.savez_compressed(v,**d)
            print(p.name,len(d['ix']),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['who','baked','stack','dest']:p.add_argument(key)
    p.add_argument('files',nargs='+')
    run(**vars(p.parse_args()))
