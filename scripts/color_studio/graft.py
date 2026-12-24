"""Combine local improvements authored on the same already sculpted mesh.

Compare against the complete working stack, including the rest sculpt, all
pose displacements and skin weights. Even a matching raw GLB is insufficient
if another author has edited the same region or its control response.
"""
from touch_up import start
from bend_view import ready
from fit import apply_patch
from studio import *
import argparse,hashlib,json,gc,shutil

def run(who,source,common,dest,terms):
    a,d=start(who,source,dest)
    b=ready(who,common)
    assert a.joints==b.joints and a.names==b.names
    assert np.array_equal(a.first,b.first) and np.array_equal(a.welded,b.welded)
    assert np.array_equal(a.f,b.f)
    report={}
    for term in terms:
        trial,pattern=term.split(':',1)
        paths=sorted((W/'work'/trial/who).glob(pattern+'.npz'))
        assert paths,term
        for path in paths:
            delta=dict(np.load(path))
            ix=delta['ix'];raw=delta['rawIndex']
            assert np.array_equal(a.first[ix],raw)
            channels=[a.names.index(n) for n in delta['names']]
            assert len(set(channels))==len(channels)
            assert all(np.array_equal(getattr(a,k)[raw],getattr(b,k)[raw]) for k in ['J','W','D'])
            assert np.array_equal(a.P[raw],b.P[raw]),path
            assert np.max(abs(a.N[raw]-b.N[raw]))<2e-6,path
            for key in ['POSITION','NORMAL']:
                for j in range(0,len(a.names),32):
                    difference=abs(a.morphs(key)[j:j+32,ix]-b.morphs(key)[j:j+32,ix]).max()
                    assert difference<2.e-7,(key,path,difference)
            target=d/path.name
            assert not target.exists()
            shutil.copyfile(path,target)
            digest=hashlib.sha256(target.read_bytes()).hexdigest()
            assert digest==hashlib.sha256(path.read_bytes()).hexdigest()
            apply_patch(a,target)
            report[path.name]=dict(trial=trial,sha256=digest,count=len(ix),channels=len(channels))
            print(target.name,len(ix),'sites',len(channels),'keys',digest[:16],flush=True)
    (d/'common.json').write_text(json.dumps(dict(source=source,common=common,changes=report),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who',choices=PAIR)
    for k in ['source','common','dest']:p.add_argument(k)
    p.add_argument('terms',nargs='+')
    run(**vars(p.parse_args()))

