"""Linearized separation constraints and displacement Jacobians.
In addition to closest surface projections, enforce the calibrated upper
arm/torso clearance and limited movement of the elbow point.
"""
import time,argparse
from arm_field import *
from cycle_eval import Reader
from shoulder_path import calibrated,frames

def proximal(a,m):
    p=a.profile
    smooth,bound,goal,clavicle,cost,passes,gradient,damping,soft,project=p['ShoulderSettings'][0]
    pars=dict(smooth=smooth,bound=bound,rows=p['ShoulderField'],network=p['ShoulderDetail'])
    rows=[]
    for side,sign in zip(SIDES,[1.,-1.]):
        gap,_,s=calibrated(frames(a,side,m),pars,sign,gradient)
        rows.append(np.c_[np.maximum(gap-goal+1.4,0.),s])
    return np.stack(rows,1)
def skew(x):
    # Matrix taking a rotation vector to its first-order effect on x.
    t=np.zeros_like(x[...,0])
    a,b,c=x[...,0],x[...,1],x[...,2]
    return np.stack([t,c,-b,-c,t,a,b,-a,t],-1).reshape(*x.shape,3)
def point(P,A,E,axis,R,upper=False):
    w=skew(P-A)@(R*np.array([1.,-1.])[None,:,None,None])
    f=np.cross(axis,P-E)
    if upper:f*=0.
    return np.concatenate([w,f[...,None]],-1)
def left_jacobian(v):
    # Differential of exp(v) on SO(3) in the frame of the displaced arm.
    V=-skew(v)
    sq=np.sum(v*v,axis=-1)
    theta=np.sqrt(sq)
    q=np.maximum(1.e-8,sq)
    b=np.where(sq<1.e-6,1./6.-sq/120.,(1.-np.sinc(theta/np.pi))/q)
    a=.5*np.sinc(theta*(.5/np.pi))**2
    return np.eye(3)+a[...,None,None]*V+b[...,None,None]*(V@V)
def clamp_plane(a,m,samples,o,y=None):
    c=controls(a,m)
    x,g,A,E,H,T,axis,R=c
    move=[point(p,A,E,axis,R)for p in [E,H,T]]
    if y is not None:
        v=(R@y[:,:,:3,None])[...,0]*np.array([1.,-1.])[None,:,None]
        U=rotvec(v)
        E=A+(U@(E-A)[...,None])[...,0]
        axis=(U@axis[...,None])[...,0]
        R=left_jacobian(v)@R
    P,Q,N=np.split(samples[...,:9],3,axis=-1)
    r,field,opp,category,orig=[samples[...,i]for i in range(9,14)]
    v=P-Q
    towards=norm(v)
    # Balls on deeply intersecting pieces of skin can pass the tangent
    # plane. Recover an outward direction from the target surface normal.
    present=dot(N,N)>.51
    deep=step((-orig-3.)/20.)*np.where(opp==0,1.,np.where(opp==1,getattr(o,'mutual',0.),0.))*present
    z=dot(towards,N)
    w=deep*o.inward
    u=norm(towards+(N-towards)*w[...,None])
    gap=orig+deep*np.clip(dot(v,N)-size(v),-28.,0.)*o.inside
    gap=np.where(opp==2,gap+.6,gap)
    # Treat bilateral contacts as relative velocities.
    def project(Y,V,D,mu,F,n):
        J=np.cross(Y-V[:,:,None],u)@F
        J*=np.array(n)[None,:,None,None]
        Ecol=dot(np.cross(Y-D[:,:,None],u),mu[:,:,None])
        return np.concatenate([J,Ecol[...,None]],-1)
    local=project(P,A,E,axis,R,[1,-1])
    local[...,3]*=(field!=2)
    mirror=project(Q,A[:,::-1],E[:,::-1],axis[:,::-1],R[:,::-1],[-1,1])
    own=project(Q,A,E,axis,R,[1,-1])
    own[...,3]=0.
    local=local-(opp==2)[...,None]*own
    mirror[...,3]*=(category!=4)
    mirror*=-1.*(opp==1)[...,None]
    if y is not None:
        gap-=np.sum(local*y[:,:,None,:]+mirror*y[:,::-1,None,:],axis=-1)
    return dict(x=x,g=g,gap=gap,J=local,K=mirror,L=np.stack(move,2),near=proximal(a,m),
            cat=category,static=(opp==0),H=H,T=T)
def fetch(a,o):
    source=Reader(a,o.source)
    f=W/'work'/o.contacts/(a.who+'-contacts.npy')
    contacts=np.load(f,mmap_mode='r')
    assert len(contacts)==source.steps[-1]
    print(a.who,'items',len(contacts),flush=True)
    target=W/'work'/o.store
    target.mkdir(exist_ok=True,parents=True)
    t=time.monotonic()
    keys={}
    for i in range(0,len(contacts),1150):
        it=slice(i,i+1150);m=source.matrices(it)
        s=clamp_plane(a,m,contacts[it].astype(float),o)
        for k,v in s.items():
            if k not in keys:
                keys[k]=np.lib.format.open_memmap(target/(a.who+'-'+k+'.npy'),dtype='f',mode='w+',shape=(len(contacts),*v.shape[1:]))
            keys[k][it]=v
        if not i%11500:print('prepare',i,round(time.monotonic()-t,1),flush=True)
    near=keys['gap'].min(-1)
    print(a.who,'penetrating',int((near<0).sum()),'under 4',int((near<4.).sum()),'open fraction',round(float((keys['g']>.001).mean()),3),'missing',int(((near<4.)&(keys['g']<.8)).sum()),flush=True)
    for v in keys.values():v.flush()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('store');p.add_argument('--who',nargs='+',default=PAIR)
    p.add_argument('--source',default='motion59');p.add_argument('--contacts',default='press60')
    p.add_argument('--inward',type=float,default=.93);p.add_argument('--inside',type=float,default=.72)
    o=p.parse_args()
    for who in o.who:fetch(Model(who,'trial52',weld=False),o)
