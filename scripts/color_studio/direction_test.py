"""Test directional knee pressure in the bind frame and after a rigid transform."""
from studio import *
from cycle_eval import Reader
from motion import stress_bends,helper_rotations
from batched_response import coefficients
import argparse

def references(a,ref='legAstraReachOblique6'):
    weights=[]
    folds=None
    for s in SIDES:
        file=W/ref/a.who/('legAstraReach'+s+'Guarded.npz')
        z=np.load(file)
        if folds is not None:assert np.array_equal(folds,z['rows'])
        folds=z['rows']
        weights.append(z['weights'])
    m=helper_rotations(a,stress_bends(a,folds),a.profile)
    return m,np.column_stack(weights)

def prepare(a,bank,ref):
    desc=[dict(shape='Response'+s+'Knee'+d,joint=s+'UpLeg',mode='knee'+d,axis=1,to=1)
          for s in SIDES for d in ('Medial','Lateral')]
    labels=[row['shape']for row in desc]
    def values(m):
        return np.stack([knee_pressure(a,m,r['joint'],r['mode'])for r in desc],-1)
    m,measured=references(a,ref)
    for t in (m,a.canonical(m,'LeftUpLeg'),a.canonical(m,'RightLeg')):
        error=abs(values(t)-measured).max()
        assert error<2.e-5,error
    print(a.who,'oblique stress',len(m),'active',(measured>1.e-5).sum(0),'err',abs(values(m)-measured).max(),flush=True)
    if set(labels)<=set(a.names):
        c=coefficients(a,m,6)
        np.testing.assert_allclose(c[:,[a.names.index(k) for k in labels]],measured,atol=4.e-6)
    clock=Reader(a,bank)
    maxima=np.max([values(clock.matrices(slice(i,i+2552))).max(0) for i in range(0,len(clock.store),2552)],0)
    print(a.who,'real max',maxima,flush=True)
    assert maxima.max()<1.e-5,maxima
    path=W/'work'/'medial200'/a.who/'05-knee-direction.npz'
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert json.loads(str(np.load(path)['descriptors']))==desc
    else:
        blank=np.zeros((len(labels),0,3),np.float32)
        np.savez(path,descriptors=json.dumps(desc),names=labels,ix=np.zeros(0,np.int32),p=blank,n=blank)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='check197')
    p.add_argument('--ref',default='legAstraReachOblique6')
    p.add_argument('--bank',default='set181')
    o=p.parse_args()
    for w in PAIR:prepare(Model(w,o.source,weld=False),o.bank,o.ref)

