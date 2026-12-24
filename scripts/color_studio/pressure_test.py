"""Build and verify the coupled knee driver descriptors against the sculpt data."""
import argparse
import json
import numpy as np
from studio import W,PAIR,SIDES,Model,knee_pressure
from cycle_eval import Reader
from batched_response import coefficients

def prepare(who,source='check181',tag='set178'):
    a=Model(who,source,weld=False)
    data=Reader(a,tag)
    root=W/'legAstraReachPressurePayload'
    expected=np.load(root/(who+'.npy'))
    desc=[dict(shape='Response'+s+'KneePressure',joint=s+'UpLeg',mode='kneePressure',axis=1,to=1) for s in SIDES]
    keys=[d['shape']for d in desc]
    def values(m):
        return np.stack([knee_pressure(a,m,d['joint']) for d in desc],-1)
    actual=np.concatenate([values(data.matrices(slice(i,i+1800))) for i in range(0,len(expected),1800)])
    assert np.allclose(actual,expected,atol=4e-7),np.max(abs(actual-expected))
    active=np.flatnonzero(expected.max(-1)>0)
    sub=np.unique(np.r_[active,np.arange(0,len(expected),701)])
    q=data.matrices(sub)
    for joint in ('Spine2','Hips','RightUpLeg'):
        v=values(a.canonical(q,joint))
        assert np.max(abs(v-actual[sub]))<1.5e-5,np.max(abs(v-actual[sub]))
    if set(keys)<=set(a.names):
        c=coefficients(a,q,11)
        assert np.max(abs(c[:,[a.names.index(k)for k in keys]]-actual[sub]))<3e-6
    print(who,'PASS',tag,'active',(expected>0.).sum(0),'err',abs(expected-actual).max(),flush=True)
    path=W/'work'/'pressure182'/who/'04-knee-pressure.npz'
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        assert json.loads(str(np.load(path)['descriptors']))==desc
    else:
        blank=np.zeros((len(keys),0,3),np.float32)
        np.savez(path,descriptors=json.dumps(desc),names=keys,ix=np.zeros(0,np.int32),p=blank,n=blank)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='check181')
    p.add_argument('--tag',default='set178')
    o=p.parse_args()
    for who in PAIR:prepare(who,**vars(o))
