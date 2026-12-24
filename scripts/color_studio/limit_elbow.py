"""Confine deep-flexion corrections to the humerus and forearm.
The elbow surface tests include the deltoid and armpit, which already
have independent pose responses. Keep those muscle controls independent.
"""
from touch_up import start
from studio import np, W
import argparse
def isolate(who,src,dest,mask,stop,full):
    a,d=start(who,src,dest)
    edits=sorted(d.glob(mask+'.npz'))
    assert edits and full>stop
    for patch in edits:
        terms=dict(np.load(patch))
        assert 'baseP' not in terms
        ix=terms['ix']
        assert np.array_equal(terms['rawIndex'],a.first[ix])
        x=abs(a.p[ix,0])*1000.
        t=((x-stop)/(full-stop)).clip(0.,1.)
        w=(t**3)*(10.-15.*t+6.*t*t)
        for key in ('p','n'):
            terms[key]*=w[None,:,None]
        np.savez(patch,**terms)
        print(patch.stem,int((w==0).sum()),int((w<1).sum()),len(ix))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ['who','src','dest','mask']:p.add_argument(arg)
    p.add_argument('stop',type=float);p.add_argument('full',type=float)
    isolate(**vars(p.parse_args()))

