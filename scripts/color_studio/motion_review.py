"""Screen the full cycle, including the seam, for discontinuities and slow drift."""
from studio import *
from setlist import programs
import argparse

def kinetic(q):
    return np.linalg.norm(q,axis=-1)

def dif(v):return np.roll(v,-1,axis=0)-v

def inspect(a,cap,slug):
    cache=np.load(W/'perform'/cap/a.who/(slug+'.npz'))
    m=cache['mat']
    pts=position(m,a.jp)
    names=[str(s)+t for s in SIDES for t in ['Shoulder','Arm','ForeArm','Hand','UpLeg','Leg','Foot','ToeBase']]+['Hips','Head','Neck','Spine2']
    ids=[a.idx[k]for k in names]
    d=pts[:,ids]*1e3
    R=m[:,ids,:3,:3]
    u=np.roll(R,-1,axis=0)@R.swapaxes(-1,-2)
    da=np.rad2deg(Rotation.from_matrix(u.reshape(-1,3,3)).as_rotvec()).reshape(u.shape[:-1])
    def report(v):
        hi=kinetic(v)
        frame,bone=np.unravel_index(hi.argmax(),hi.shape)
        return f'{hi[frame,bone]:.2f} {names[bone]}@{frame}'
    gear=cache['gear']
    out=[]
    if gear.shape[1]:
        v=gear[:,:,:3,3]*1000
        out.append('load acc %.2f'%kinetic(dif(dif(v))).max())
    qs=[]
    for side in SIDES:
        h,k,l=[segment for segment in [a.idx[side+t]for t in ('Arm','ForeArm','Hand')]]
        wrist=(pts[:,l]-pts[:,k])
        line=m[:,l,:3,:3]@a.axis(side+'ForeArm',side+'Hand')
        qs.append(np.rad2deg(np.arccos((norm(wrist)*line).sum(-1).clip(-1,1))))
    print(slug,cap,'speed',report(dif(d)),'acc',report(dif(dif(d))),'spin',report(da),
          'angacc',report(dif(da)),*out,'wrist',np.max(qs,axis=-1).round(1).tolist(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('sets',nargs='+')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--slugs',nargs='+')
    opt=p.parse_args()
    for who in ([opt.who] if opt.who else PAIR):
        a=Model(who,'master',weld=False)
        print(who,flush=True)
        for slug in opt.slugs or [e.slug for e in programs[who]]+['switch']:
            for cap in opt.sets:inspect(a,cap,slug)
        del a
