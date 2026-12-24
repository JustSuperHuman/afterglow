"""Direct-pose reproducibility, separate from the recorded clip retargeter."""
from studio import *
from direction_test import references
from motion import helper_rotations,hinges,stress_bends,synthetic
from batched_response import coefficients
from cycle_eval import Reader
import argparse

def stimuli(a):
    cases=[]
    m,_=references(a)
    cases.append(m)
    for s in SIDES:
        t=np.deg2rad(np.arange(149,159.1,.25))
        cases.append(synthetic(a,{s+'Leg':orient(np.array([1.,0.,0.]),t)}))
    cases.append(hinges(a,[3,22,52,72,91,115,136,148,153,155.5,156.25,157.6,158.]))
    r=Reader(a,'set181')
    cases.append(r.matrices([16244,47889,47891,54432,60752,60858,61050,61052,61705,62522]))
    return cases

def generate(a,o):
    cases=stimuli(a)
    poses=np.concatenate(cases)
    # Reproduce a direct FK edit. Motion-specific prediction and fingertip
    # travel are applied only when a motion-library receiver is enabled.
    v=helper_rotations(a,poses,{k:x for k,x in a.profile.items() if k not in ('LittleFinger','GripTravel')})
    coefs=coefficients(a,v,8).astype('f')
    assert np.isfinite(coefs).all()
    for name,x,w,labels in [(o.key+'raw',poses,None,[]),(o.key+'expected',v,coefs,a.names)]:
        path=W/'test'/name
        path.mkdir(exist_ok=True,parents=True)
        prefix=path/(a.who+'-cycles')
        assert not prefix.with_suffix('.bin').exists()
        cols=x.transpose(0,1,3,2).reshape(len(x),-1)
        if w is not None:cols=np.column_stack([cols,w])
        cols.astype('<f4').tofile(prefix.with_suffix('.bin'))
        prefix.with_suffix('.json').write_text(json.dumps(dict(joints=a.joints,shapes=labels,frames=[len(z)for z in cases])))
    print(a.who,len(poses),len(a.names),[(k,float(coefs[:,i].max()))for i,k in enumerate(a.names)if k.endswith(('KneePressure','KneeMedial','KneeLateral'))])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('key')
    o=p.parse_args()
    for w in PAIR:generate(Model(w,o.tag,weld=False),o)
