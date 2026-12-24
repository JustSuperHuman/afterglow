"""Cross sections measured in the normal plane of the animated limb."""
import sys,json
from studio import *
from weights import support
from motion import synthetic,helper_rotations

def stations(a,side,arm=True,dense=False):
    chain=side+('Arm' if arm else 'UpLeg')
    relevant=np.zeros(len(a.joints),bool)
    relevant[a.idx[chain]]=True
    for i,par in enumerate(a.parents):
        if par>=0 and relevant[par]:relevant[i]=True
    own=(relevant[a.J]*a.W).sum(-1)
    names=['Arm','ForeArm','Hand'] if arm else ['UpLeg','Leg','Foot']
    for part,(n,m) in enumerate(zip(names,names[1:])):
        i,j=a.idx[side+n],a.idx[side+m]
        delta=a.jp[j]-a.jp[i]
        l=np.linalg.norm(delta)
        d=delta/l
        rel=a.P-a.jp[i]
        x=(rel@d)/l
        r=np.linalg.norm(rel-x[:,None]*delta,axis=1)
        for center in ([.3,.4,.5,.6,.7,.78] if dense else [.3,.5,.7]):
            pts=np.flatnonzero((own>.85)&(np.abs(x-center)<=.027)&(r<.13))
            if len(pts)<30:continue
            yield part,center,i,j,l,a.welded[pts]

def measure(q,axis):
    u=norm(np.cross(axis,np.where(abs(axis[:,1:2])<.9,np.array([0,1,0.]),np.array([0,0,1.]))))
    v=np.cross(axis,u)
    projected=(q-q.mean(1,keepdims=True))@np.stack([u,v],2)
    t=np.linalg.eigvalsh(projected.transpose(0,2,1)@projected/len(q[0]))
    return np.sqrt(np.maximum(t[:,0]*t[:,1],0)),np.sqrt(t[:,0]/t[:,1].clip(1.e-12))

def test(a,side,arm=True):
    axis=np.array([0.,0.,1.])
    angle=min(k['elevation'] for k in a.arm[side.lower()])
    hang=synthetic(a,{side+'Arm':orient(axis,np.deg2rad([angle*(1 if side=='Left' else -1)]))})
    if a.profile:hang=helper_rotations(a,hang,a.profile)
    mats=np.concatenate([a.bind(),hang,a.m])
    coefs=np.concatenate([np.stack([a.weights(m) for m in mats[:2]]),a.coefs])
    p=position(mats,a.jp)
    start,mid,end=[a.idx[side+n] for n in (('Arm','ForeArm','Hand') if arm else ('UpLeg','Leg','Foot'))]
    ang=np.arccos(np.sum(norm(p[:,mid]-p[:,start])*norm(p[:,end]-p[:,mid]),axis=1).clip(-1,1))
    sections=list(stations(a,side,arm))
    ids,reverse=np.unique(np.concatenate([s[-1]for s in sections]),return_inverse=True)
    skin=Skin(a,ids,normals=False)
    q=np.concatenate([to_np(skin.evaluate(mats[k:k+96],coefs[k:k+96],False)[0]) for k in range(0,len(mats),96)])
    offset=0
    for part,center,i,j,l,index in sections:
        group=q[:,reverse[offset:offset+len(index)]]
        offset+=len(index)
        direction=norm(p[:,j]-p[:,i])
        area,ratio=measure(group,direction)
        if not part and center==.3 and (ratio[0]<.6 or area[1]<area[0]*.8):continue
        rest=min(area[:2]);roundness=min(.70,float(min(ratio[:2])))
        reach=1.15*np.sqrt(2*rest)/np.tan(np.maximum((np.pi-ang)/2,.05))+.04
        exclude=((1-center if not part else center)*l<reach)&(ang>np.deg2rad(45))
        val=np.where(exclude,1.,area/rest)
        shape=np.where(exclude,1.,ratio/roundness)
        i0=np.argmin(val[2:])
        j0=np.argmin(shape[2:])
        print(side[0],('U' if not part else 'L')+str(center),'volume',round(val[2+i0],3),a.labels[i0],
              'shape',round(shape[2+j0],3),a.labels[j0],flush=True)
if __name__=='__main__':
    from bend_view import ready
    for tag in sys.argv[1:]:
        for who in PAIR:
            a=ready(who,tag.removesuffix('-valid'))
            a.load(validation=tag.endswith('-valid'),extras=False).set_weights()
            for use in ([False,True] if tag.startswith('body_b') else [False]):
                print(who,tag,'support',use)
                if use:support(a)
                for side in SIDES:test(a,side)
            del a
