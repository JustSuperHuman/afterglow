"""Reevaluate the same keyed choreography against a specific release model."""
from studio import *
from motion import original,helper_rotations
from scipy.spatial.transform import Rotation
from pathlib import Path
from cycle_eval import Reader
import argparse,shutil

def archived(a,m):
    # Reconstruct original helper bones from the unchanged main chains.
    m=helper_rotations(a,m.astype(float),original)
    for side in SIDES:
        for joint,helper in [('ForeArm','Elbow'),('Leg','Knee')]:
            j=a.idx[side+joint];i=a.parents[j]
            h=a.idx[f'CC_Base_{side[0]}_{helper}ShareBone']
            r=m[:,i,:3,:3]@rotvec(Rotation.from_matrix(relative(m,j,i)).as_rotvec()*.5)
            m[:,h,:3,:3]=r
            m[:,h,:3,3]=position(m[:,j],a.jp[h])-r@a.jp[h]
    return m

def make(a,o):
    path=W/'perform'/o.output/a.who
    path.mkdir(exist_ok=True,parents=True)
    src=W/'perform'/o.source/a.who
    for file in src.glob('*.glb'):
        if not (path/file.name).exists():shutil.copyfile(file,path/file.name)
    for file in sorted(src.glob('*.npz')):
        if o.only and file.stem not in o.only:continue
        dest=path/file.name
        assert not dest.exists()
        d=dict(np.load(file))
        assert d['names'].tolist()==a.joints
        if o.original:
            assert a.profile is None
            d['mat']=archived(a,d['mat'])
            d['w']=np.stack([a.weights(t) for t in d['mat']])
        else:
            d['w']=complete_weights(a,d['mat'],d['w'],d['shapes'])
            sample=[0,22,59,63,-1]
            check=np.stack([a.weights(t)for t in d['mat'][sample]])
            err=np.max(abs(check-d['w'][sample]))
            if err>.0008:
                raise ValueError((a.who,file.name,'inconsistent coefficients',err,a.names[np.max(abs(check-d['w'][sample]),0).argmax()]))
        d['shapes']=a.names
        assert np.isfinite(d['w']).all() and d['w'].shape==(len(d['mat']),len(a.names))
        np.savez(dest,**d)
        print(a.who,dest.name,d['w'].shape,flush=True)
    if o.center:
        # A 60 Hz challenge take shown at half speed. Both views reference
        # the same chest transform and frame numbers for the camera.
        src=Reader(a,'dense0')
        start=o.center[PAIR.index(a.who)]-60
        rows=np.arange(start,start+120)
        raw=src.matrices(rows)
        if o.original:m=raw
        else:m=Reader(a,o.library).matrices(rows)
        w=np.stack([a.weights(t)for t in m])
        dest=path/'cross.npz'
        assert not dest.exists()
        np.savez(dest,names=a.joints,mat=m,shapes=a.names,w=w,rows=rows,
            kit=np.array([],dtype='U'),gear=np.zeros((len(rows),0,4,4)),camera_reference=raw)
        print(a.who,dest.name,src.name(rows[0]),src.name(rows[-1]),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('output')
    p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    p.add_argument('--original',action='store_true');p.add_argument('--only',nargs='+')
    p.add_argument('--source',default='staged34')
    p.add_argument('--center',type=int,nargs=2);p.add_argument('--library')
    o=p.parse_args()
    for who in o.who:make(Model(who,o.tag,weld=False),o)
