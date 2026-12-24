"""Generate animation stress cases for the Blender round trip and verify actual mesh output."""
from studio import *
from motion import hinges,helper_rotations
from scipy.spatial import cKDTree
import torch
def folder(tag,who):
    p=W/'test'/('edit_'+tag)/who
    p.mkdir(exist_ok=True,parents=True)
    return p

def generate(tag,who):
    a=Model(who,tag).load()
    dst=folder(tag,who)
    rows=list(dict.fromkeys([0,1,344,349,420,455,490,546,603,674,787,*range(3,a.n_dance,19),*range(a.n_dance,len(a.m),5)]))
    pure=helper_rotations(a,hinges(a,[30,60,90,120,145,152,158]),a.profile)
    m=np.concatenate([a.bind(),pure,a.m[rows]])
    poses=np.array([0,1,3,6,7,9,10,12,13,15,16,19,42,len(m)-2])
    if any(r.get('mode')=='hipAir' for r in a.features):
        # Two sides, full excursion, blends at the activation boundary.
        from cycle_eval import Reader
        target=np.load(W/'work'/'legAstraHipAir'/(who+'.npy'))
        take=np.unique([int(np.argmin(abs(col-v))) for col in target.T for v in (.17,.5,.84,1.)]+[60752,61052,62522])
        poses=np.r_[poses,len(m)+np.arange(len(take))]
        m=np.concatenate([m,Reader(a,'set163').matrices(take)])
    if any(r.get('mode')=='kneePressure' for r in a.features):
        # Exercise both limbs independently at the onset of contact, during
        # cushion compression, on a full hinge and in an airborne tuck.
        from motion import synthetic
        from cycle_eval import Reader
        angles=np.deg2rad(np.array([153.9,155.8,156.8,158.5]))
        test=[helper_rotations(a,synthetic(a,{side+'Leg':orient(np.array([1.,0.,0.]),angles)}),a.profile) for side in SIDES]
        test.append(Reader(a,'set181').matrices([61050,47889,47890,47893]))
        poses=np.r_[poses,len(m)+np.arange(sum(map(len,test)))]
        m=np.concatenate([m,*test])
    if any(r.get('mode')=='kneeMedial' for r in a.features):
        from direction_test import references
        test,Y=references(a)
        use=np.unique([int(np.argmin(abs(v-target)))for v in Y.T for target in (.14,.41,.73,1.)])
        poses=np.r_[poses,len(m)+np.arange(len(use))]
        m=np.concatenate([m,test[use]])
    coefs=np.stack([a.weights(t) for t in m])
    model=Skin(a,normals=False)
    v=[]
    for i in poses:
        q,_=model.evaluate(m[i:i+1],coefs[i:i+1],False)
        v.append(to_np(q[0])[:,[0,2,1]]*np.array([1,-1,1]))
    np.savez(dst/'reference.npz',names=a.joints,mat=m,w=coefs,shapes=a.names,frames=poses,
             p=(a.p[:,[0,2,1]]*np.array([1,-1,1])).astype('f'),v=np.array(v,'f'))
    print('generated',tag,who,len(m),len(v))
def check(tag,who):
    dst=folder(tag,who)
    ref=np.load(dst/'reference.npz')
    actual=np.load(dst/'output.npz')
    d,ix=cKDTree(ref['p']).query(actual['p'])
    assert d.max()<5.e-6,d.max()
    error=np.linalg.norm(actual['v']-ref['v'][:,ix],axis=2)*1000
    print('Mesh errors mm',np.percentile(error,[50,95,99.9,100]),'peaks',error.max(1))
    for a in np.argsort(-error.max(1))[:3]:
        i=error[a].argmax()
        print('pose',ref['frames'][a],'v',i,'bind',actual['p'][i].round(4),'actual',actual['v'][a,i].round(4),'pred',ref['v'][a,ix[i]].round(4))
    assert error.max()<.15

if __name__=='__main__':
    fn=generate if sys.argv[1]=='gen' else check
    for who in (sys.argv[3:] or PAIR):fn(sys.argv[2],who)
