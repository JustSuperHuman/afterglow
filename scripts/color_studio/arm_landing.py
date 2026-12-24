"""Relaxed, unloaded arm release, solved against the actors' own contours.
The skin is evaluated as shipped. Real clavicle, humerus, forearm, metacarpal
and finger rotations are the only pose degrees of freedom.
"""
from girdle_fit import *
from palm_profile import SideSurface
from hands import articulate,inputs
from studio import rotvec

def relaxed_hand(a,m,s,reach,ease=0.):
    v=inputs(a,m,s)
    v[:]=0.
    # Small natural stagger at neutral. Allow the fingers to extend a
    # little as the arm raises. Positive local y splays toward the rear.
    v[:,:4,0,1]=np.array([-.053,-.021,.012,.045])
    curl=np.radians([[9.,14.,8.],[12.,18.,10.],[15.,24.,13.],[18.,28.,16.]])*.5
    # The fingers close with the middle joint leading. With the palm near
    # the thigh, unload the distal joints gradually and keep a visible arc.
    shift=np.radians([[.5,1.4,-1.],[0.,0.,-2.],[-2.,-1.,-4.],[-4.,-3.,-6.]])*.5
    curl=curl[None]+shift[None]*np.broadcast_to(ease,len(m))[:,None,None]
    v[:,:4,:,2]=-np.sin(curl*(1.-.32*reach[:,None,None]))
    v[:,4,0]=[.054,.031,-.089]
    v[:,4,1]=[.022,.067,-.027]
    v[:,4,2]=[0.,.108,.018]
    articulate(a,m,s,v)

def hand_frame(sign,axis,ref):
    z=norm(ref-axis*(ref*axis).sum(1,keepdims=True))
    y=sign*norm(np.cross(z,axis))
    return np.stack([sign*axis,y,z],axis=-1)

def curve(x):
    t=np.clip(x,0.,1.)
    return t*t*t*(10.+t*(-15.+6.*t))

def phase(n):
    # A short pause at the bottom lets the contact be inspected from
    # different angles without slowing the moving portion of the clip.
    t=np.linspace(0.,1.,n)
    rise=curve((t-.075)/.386)
    drop=curve((t-.493)/.408)
    lift=(rise-drop).clip(0.,1.)
    lag=(curve((t-.107)/.394)-curve((t-.502)/.428)).clip(0.,1.)
    return lift,lag

def hanging(a,src,spread,slant,lift,lag,o):
    m=src.copy()
    n=len(m)
    adjusted=m[:,a.idx['Spine2'],:3,:3].copy()
    T=adjusted.swapaxes(1,2)
    Z=adjusted[:,:,2]
    fem=a.who==PAIR[1]
    for i,s in enumerate(SIDES):
        sign=1.-2*i
        O,A,B,C=[segment(a,src,s+k)for k in ('Shoulder','Arm','ForeArm','Hand')]
        ll=lambda x:np.linalg.norm(x,axis=1,keepdims=True)
        local=mv(T,A-O)
        radius=ll(A-O)[:,0]
        w=lift[i]
        q=lag[i]
        y=(o.level+13.*w+6.*w*w)*.001
        z=(o.across+o.sway*sign+12.*w)*.001
        new=np.stack((sign*np.sqrt(np.maximum(0.,radius**2-y*y-z*z)),y,z),1)
        root=O+mv(adjusted,new)
        update(a,m,s+'Shoulder',arc(norm(A-O),norm(root-O)),O)
        def aim(elev,pitch):
            b=np.radians(pitch)
            u=np.radians(elev)
            return mv(adjusted,np.stack([sign*np.sin(u),-np.cos(u)*np.cos(b),np.cos(u)*np.sin(b)],1))
        angle=spread[i]+o.sweep*w
        lean=o.pitch+(o.swing+sign*1.45)*w
        U=aim(angle,lean)
        elbow=root+U*ll(B-A)
        # Leave the elbow slightly unlocked. Lower arm position comes from
        # the silhouette of the thigh and forearm, independently of adduction.
        a2=slant[i]+(angle-spread[i])*.79+o.sweep*.19*q
        tilt=lean+o.bend+3.9*w+6.4*(w-q)
        V=aim(a2,tilt)
        wrist=elbow+V*ll(C-B)
        offset=np.radians((o.twist+.6*sign+(7.4+2.*sign)*w)*sign)
        first=rotate(U,offset)@hand_frame(sign,U,Z)
        lower=rotate(V,np.deg2rad(sign*(o.roll+2.*sign-8.5*q)))@hand_frame(sign,V,Z)
        update(a,m,s+'Arm',first@src[:,a.idx[s+'Arm'],:3,:3].swapaxes(1,2),root)
        update(a,m,s+'ForeArm',lower@src[:,a.idx[s+'ForeArm'],:3,:3].swapaxes(1,2),elbow)
        # Preserve the wrist length. Small ulnar/radial deviations only.
        hand=lower@rotvec(np.column_stack([np.zeros(n),np.radians(-sign*(o.deviation+1.8*q)),np.radians(sign*(o.wrist+2.5*q+getattr(o,'unload',0.)*(1.-.72*q)))]))
        turn=hand@src[:,a.idx[s+'Hand'],:3,:3].swapaxes(1,2)
        ix=subtree(a,s+'Hand')
        rotate_at(m,ix,turn,C)
        m[:,:,:3,3][:,ix]+=(wrist-C)[:,None]
        relaxed_hand(a,m,s,q,getattr(o,'ease',0.))
    m=helper_rotations(a,m,{k:v for k,v in a.profile.items()if k not in ('Thumb','Clearance')})
    return m,coefficients(a,m)
class Lower:
    def __init__(self,a,s):
        d=1. if s=='Left'else -1.
        self.hip=SideSurface(a,s)
        cond=(d*a.p[:,0]>a.elbow+.052)&(a.first<a.offsets[5])&(a.first>=a.offsets[1])
        idx=np.flatnonzero(cond)
        self.skin=Skin(a,idx,normals=False)
        self.pos=a.p[idx]*1000.
        self.hand=d*self.pos[:,0]>(a.hand-.015)*1000.
        self.thumb=d*self.pos[:,0]>(a.hand+.082)*1000.
    def read(self,M,C,stride=1):
        q=self.hip.geometry(M,C)
        arm=[]
        for j in range(0,len(M),8):
            sl=slice(j,j+8)
            arm.append(to_np(self.skin.evaluate(M[sl],C[sl],False)[0])[:,::stride]*1000.)
        return self.hip.measure(q,np.concatenate(arm))[...,0]
def calibrate(a,src,queries,lower,o):
    zero=np.zeros((2,1))
    up=zero+(2.2 if a.who==PAIR[1] else 9.25)
    fore=zero+(8. if a.who==PAIR[1] else 4.5)
    def data(u,f):
        M,C=hanging(a,src[:1],u,f,zero,zero,o)
        top=[k.read(M,C)[0] for k in queries]
        if getattr(o,'guard',False):
            table=[k.read(M,C)[0] for k in lower]
            low=[v[b.hand]for b,v in zip(lower,table)]
            # The flexor belly can be closest on the high side of the
            # pelvis. Protect it independently of the fingertips.
            top=[np.r_[u,v[~b.hand]+o.gap-1.14]for b,v,u in zip(lower,table,top)]
        else:low=[k.read(M,C)[0][k.hand] for k in lower]
        return np.array([v.min()for v in top])[:,None],np.array([v.min() for v in low])[:,None]
    # Solve in angular co-ordinates. Do not stretch the lower arm to reach
    # the thigh, shorten a clavicle, or bring the skin through the ribcage.
    for i in range(9):
        d,h=data(up,fore)
        print('step',i,'angles',np.round(np.c_[up,fore].ravel(),2),'up',d.ravel().round(2),'lower',h.ravel().round(2),flush=True)
        if max(abs(d-o.gap).flat)<.039 and max(abs(h-o.distance).flat)<.12:break
        d1,h1=data(up+.58,fore)
        d2,h2=data(up,fore+.56)
        rate=np.clip((d1-d)/.58,.69,6.3)
        r2=np.clip((h2-h)/.56,1.,8.79)
        adj=np.clip((o.gap-d)/rate,-2.4,2.25)
        roll=np.clip(((o.distance-h)-adj*(h1-h)/.58)/r2,-6.8,6.4)
        up+=adj
        fore+=roll
    return up,fore
def run(o):
    a=ready(o.who,o.tag)
    torch.set_num_threads(3);set_num_threads(6)
    base=W/'perform'/('formMr7' if o.who==PAIR[0] else 'stage120')/o.who
    slug='curl' if o.who==PAIR[0] else 'wide'
    data=dict(np.load(base/(slug+'.npz')))
    src=data['mat'].copy()
    n=len(src)
    up=[Gap(a,s)for s in SIDES]
    lower=[Lower(a,s)for s in SIDES]
    lift,lag=phase(n)
    # Reuse the stance and its smooth weight transfer from one complete
    # rep. The first and last frame are the same double-support pose.
    w=np.stack([lift,curve((lift-.012)/.988)*.21+.79*lift])
    u,f=calibrate(a,src,up,lower,o)
    lag2=np.stack([lag,lag])
    M,Wt=hanging(a,src,u,f,w,lag2,o)
    first=u.copy();second=f.copy()
    for k in range(o.correct):
        near=np.stack([x.read(M,Wt,1 if k else 3).min(1) for x in up])
        clear=np.stack([x.read(M,Wt,3 if k else 6).min(1) for x in lower])
        danger=np.minimum(near,clear)
        print('moving gap',k,danger.min(1).round(3),flush=True)
        if danger.min()>.73:break
        # Prevent a sudden pop as mass shifts from one hip to the other.
        # C2 interpolation around the cyclic source and independent sides.
        nudge=np.maximum(0.,(1.47-danger)/3.46)
        U=u-first+nudge
        u=first+np.stack([solve_smooth(flat*.34,flat,20,2.25) for flat in U])
        M,Wt=hanging(a,src,u,f,w,lag2,o)
    for j,s in enumerate(SIDES):
        values=a.analyze(M,s)
        k=up[j]
        b=lower[j]
        d=k.read(M,Wt)
        h=b.read(M,Wt)
        l=d.min(1)
        v=h.min(1)
        print(s,'flexion/forearm roll',np.round([np.percentile(values[key],[0,50,100])for key in ('elbow','fore-twist')],1),flush=True)
        print('upper arm min/frame',l.min().round(2),int(l.argmin()),'lower',v.min().round(2),int(v.argmin()),flush=True)
        print('touch areas',((d[0]<4.).sum(),(h[0]<5.).sum()),'closest',k.arm[d[0].argmin()].round(1),b.pos[h[0].argmin()].round(1),flush=True)
        for r in (0,7,15,23,52,96,110):
            sel=[d[r,(k.level>lo)&(k.level<=hi)].min()for lo,hi in [(0,.26),(.26,.42),(.42,.62),(.62,.83),(.83,1.4)]]
            print(r,np.round(sel,1),'forearm',round(h[r,~b.hand].min(),1),'palm',round(h[r,b.hand&~b.thumb].min(),1),'fingers',round(h[r,b.thumb].min(),1))
        hit=identify(a,'Shoulder',s,M,Wt,np.arange(n),depth=False)
        print('hits',s,len(hit),list(hit.items())[:2],flush=True)
    folder=W/'perform'/o.dest/a.who
    folder.mkdir(exist_ok=True,parents=True)
    data.update(mat=M,shapes=a.names,w=Wt,gear=np.broadcast_to(np.eye(4),(n,2,4,4)),kit=np.array([],dtype='<U12'))
    np.savez(folder/'release.npz',**data)
    np.savez(W/'metrics'/f'{a.who}-{o.dest}-release.npz',upper=u,forearm=f,lift=lift)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who');p.add_argument('tag');p.add_argument('dest')
    for k,v in [('level',-22.),('across',-29.),('sway',-1.),('sweep',39.),('pitch',-.85),('swing',8.),('bend',11.85),('roll',-8.),('twist',-6.),('deviation',-3.),('wrist',.2),('gap',.97),('distance',1.6),('ease',0.),('unload',0.)]:
        p.add_argument('--'+k,type=float,default=v)
    p.add_argument('--correct',type=int,default=3)
    p.add_argument('--guard',action='store_true')
    run(p.parse_args())
