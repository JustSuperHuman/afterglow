"""Resolve the radial muscle sling and the moving folds of the elbow.

All calculations use millimetres. The forearm extensor mass and brachioradialis
share a diagonal edge rather than a circular cut round the arm. The first term
is a spatial flow, so the two sides of a close crease travel in the same
direction as the elbow turns. The second is attached to material landmarks.
"""
from ulna import *
from section import project as localframe
from scipy.interpolate import PchipInterpolator

class Ridge:
    def __init__(self,a,o,side,sgn):
        patch=self.patch=Patch(a,'Elbow',side)
        self.names,self.cols=patch.names,patch.cols
        self.a,self.o,self.side,self.sgn=a,o,side,sgn
        self.part=side+'Radial'
        self.fem=who=a.who==PAIR[1]
        self.ix=patch.ix;self.f=patch.faces
        self.p=patch.p.astype(float)
        self.op=Membrane(self.p,self.f)
        self.skin=Skin(a,self.ix)
        self.bind=localframe(a,patch,a.bind())
        rel=self.p-a.head(side+'ForeArm')*1000.
        U,L,V=rel.T
        self.y=y=-U*sgn
        # Follow the rotation of the ridge towards the radius and thumb.
        t=[-232,-188,-135,-88,-42,-10,16,65,118,184,240]
        def interp(values):
            return PchipInterpolator(t,values)(y.clip(t[0],t[-1]))
        self.cx=cx=interp([7.,9.,10.,10.,11.,12.,12.,12.,11.,9.,10.] if who else
                    [7.,8.,11.,15.,16.,19.,22.,21.,20.,20.,19.])
        self.cz=cz=interp([6.,9.,12.,14.,17.,23.,24.,23.,21.,21.,18.] if who else
                    [-1.,-5.,-9.,-11.,-12.,-13.,-14.,-10.,-7.,-8.,-13.])
        self.x=x=-L-cx;self.z=z=-V-cz
        r=np.hypot(x,z).clip(8.)
        self.c=c=-x/r;self.s=s=-z/r
        def angle(k,t):
            a=np.deg2rad(k)
            return np.exp((np.cos(a)*c+np.sin(a)*s-1.)/np.deg2rad(t)**2)
        self.angle=angle
        # Separate the three extensor planes along oblique material lines.
        phi=interp([96,87,69,48,28,21,16,5,4,0,0])
        ridge=angle(phi,19.)*bell(y,-57,53)
        long=angle(phi-45.,19.)*bell(y,-86,54)
        short=angle(phi-78.,17.)*bell(y,-61,36.)
        cleft=angle(phi-23.,8.)*bell(y,-68,48.)
        furrow=angle(phi-66.,9.)*bell(y,-78,44.)
        pronator=angle(phi+51.,22.)*bell(y,-84,43.)
        fac=(.80 if who else 1.)
        self.planes=fac*o.trace*(2.4*ridge+1.62*long+.92*short-1.64*cleft-1.16*furrow+.92*pronator)
        # Lateral head of triceps, insertion above the olecranon, brachialis.
        crest=angle(-29.,21.)*bell(y,108,36)
        cap=angle(-73.+.09*y,26.)*bell(y,123,49)
        line=angle(-17.+.07*y,9.)*bell(y,103,44.)
        brach=angle(18.-.11*y,18.)*bell(y,78.,36.)
        line2=angle(45.-.11*y,10.)*bell(y,101.,37.)
        self.sling=fac*o.upper*(1.74*crest+2.27*cap+1.85*brach-1.57*line-1.28*line2)
        self.bundle=angle(76.,24.)*bell(y,132.,43.)
        self.lateral=angle(7.,24.)*bell(y,6.,31.)
        self.medial=angle(190.,30.)*bell(y,4.,29.)
        self.tip=angle(-89.,25.)*bell(y,-3.,19.)
        self.weight=band(y,-228.,-154.,129.,191.)
        # No change at the proximal contour or the biceps-to-trunk contact.
        self.wall=step((c+.6)/.96)*step((y-27.)/67.)
    def displacement(self,origin,T,theta,q):
        o=self.o
        d=theta[:,None]
        rel=(q-origin[:,None])@T
        X,Y,Z=rel.transpose(2,0,1)
        x,y,z=self.x,self.y,self.z
        fem=self.fem
        A=self.angle;w=self.weight
        flex=step((d-20.)/80.)
        bend=step((d-65.)/63.)
        deep=step((d-107.)/45.)
        ext=1.-step((d-17.)/70.)
        # Outward flow at the junction between upper and lower arm.
        # In a small neighbourhood of a closed fold the same velocity field
        # applies to the inner edge of the biceps and to the forearm.
        base=(14. if fem else -13.)
        u=X-(11. if fem else 18.)
        v=Y+(1. if fem else 5.)
        z0=Z-base
        v=v+.058*(z0+26.)
        along=bell(z0,-26.,30.)*bell(v,-2.,16.)
        end=bell(z0,-47.,19.)*bell(v,-1.,9.4)
        lower=bell(z0,-18.,22.)*bell(v,-18.,14.)
        safety=step((120.-abs(y))/52.)
        fx=bell(u,-32.,18.)*safety
        push=fx*((.56*flex+.44*bend)*along+.47*bend*end+.36*flex*lower)
        push*=1.-.43*deep
        answer=np.zeros_like(rel)
        answer[...,0]-=push*o.radial
        answer[...,2]-=fx*bell(z0,-11.,24.)*bell(v,-2.,16.)*flex*o.bridge
        # A deep bend brings the crease forward. Do not let the orbit of
        # a single landmark pull a notch into the outer elbow. Translate
        # neighbouring tissue together and bias the depth to the lateral side.
        drag=bell(u,-17.,34.)*bell(z0,-25.,42.)*bell(v,0.,23.)*safety
        answer[...,2]-=(.38*flex+.62*bend)*o.rollin*drag
        answer[...,2]-=o.grip*(.42+.58*bend)*self.angle(58.,31.)*bell(y,63.,30.)*step((self.c+.12)/.63)
        answer[...,0]-=o.ramp*bell(y,55.,33.)*self.angle(193.,32.)*ext
        # Make the humeral attachment clearer at the side. A shallow dimple
        # follows the extensor origin. Avoid a circumferential roller shape.
        c=self.c;s=self.s
        radius=self.planes*(.81+.32*flex)+self.sling*(1.-.16*flex)
        radius+=self.lateral*(1.38*bell(y,16,12.)-.94*bell(y,-3.,7.8)+.97*bell(y,-19.,10.))*o.lateral
        radius+=self.medial*(.68*bell(y,8.,11.)-1.64*bell(y,-11.,8.3))*o.medial*(.33+.67*ext)
        # Shape the compressed medial border near extension and ease its
        # abrupt step down to the forearm. Keep a bony landmark at y=7.
        radius-=self.medial*ext*o.softcap*bell(y,7.,25.)
        radius+=o.belly*self.bundle*step((d-6.)/91.)*(1.-step((d-103.)/39.))
        # Keep the load-sensitive inside crease and the core of the medial
        # epicondyle clear when the paired surfaces meet.
        radius*=1.-.95*step((s-.28)/.56)*step((d-70.)/55.)
        radius*=1.-step((y-26.)/62.)*step((-c+.11)/.57)
        answer[...,0]-=radius*c
        answer[...,2]-=radius*s
        # Bring the anterior surface forward in the direction of its own
        # shaft, even if most of the global arm motion is a shoulder roll.
        # This keeps the biceps belly and the proximal forearm distinct.
        half=np.deg2rad(d*.5)
        C,S=np.cos(half),np.sin(half)
        hull=step((s-.20)/.66)
        far=step((y-20.)/51.)
        close=step((-y-16.)/27.)
        active=step((d-15.)/91.)
        # Shortening and forward bulging are attenuated during compression.
        favor=.22+.78*active
        guard=1.-.88*step((d-o.protect)/21.)
        head=bell(y,99.+15.*active,49.)*bell(x,-6.,26.)*hull*far
        flexor=bell(y,65.,27.)*bell(x,-16.,19.)*hull*far
        bulk=o.bulk*(head+.29*flexor)*favor*guard
        ridge=o.sleeve*bell(y,-55.,39.)*self.angle(65.,35.)*close*favor*guard
        answer[...,1]+=S*(ridge-bulk)
        answer[...,2]-=C*(ridge+bulk)
        # The distal triceps tendon should remain visible, with its width
        # tapering into the olecranon. Redistribute the contour on the back.
        post=(1.09*bell(y,77.,37.)-.49*bell(y,20.,16.))*self.angle(-80.,34.)
        post*=step((y-3.)/38.)
        answer[...,1]+=S*post*o.posterior
        answer[...,2]+=C*post*o.posterior
        # Posterior tendon and the narrower subcutaneous border of ulna.
        xm=(x-3.5-.08*y)
        back=step((-s-.26)/.51)
        t=bell(y,-3.,12.)*bell(xm,0.,15.)+.38*bell(y,-4.,7.)*bell(xm,0.,8.)
        trough=bell(y,15.,8.5)*bell(xm,-1.,21.)
        groove=bell(abs(xm+2.),19.,7.)*bell(y,8.,21.)
        tri=bell(xm,0.,14.)*bell(y,47.,36.)
        crest=bell(xm,0.,10.)*bell(y,-39.,30.)
        answer[...,2]+=o.tip*(1.-.72*bend)*back*(2.64*t-1.20*trough-1.5*groove+1.06*tri+1.37*crest)
        # Slightly round the tip where a flexed frame exposes the point.
        a=self.op.smooth(rel,6.9)
        b=self.op.smooth(rel,14.3)
        own=(1.-step((s-.01)/.66))
        gain=own*(.61*bell(y,-3.,47.)+.22+.4*bell(y,85.,43.))
        support=(.62*own+.38*self.lateral)*bell(y,3.,56.)
        answer+=o.fair*((a-rel)-.196*(b-a))*gain[:,None]
        answer+=(bend*o.fairtip)[...,None]*(b-a)*(self.tip*1.16)[:,None]
        return (answer*w[:,None])@T.swapaxes(1,2)
    def smooth(self,q):
        return self.displacement(*self.bind,q[None])[0]
    def apply(self,M,q,ref):
        return self.displacement(*localframe(self.a,self.patch,M),q)
if __name__=='__main__':
    p=parser()
    p.set_defaults(geometry=.88,ridge=.00042,joint_poses=True,film=2.2,samples=66,motion='sidePath19',fair=.35)
    p.add_argument('--arm-takes',nargs='+',default=['drop19','seated6'])
    for k,v in [('bulk',0.),('sleeve',0.),('protect',126.),('posterior',0.),('rollin',0.),('grip',0.),('ramp',0.),('tip',1.37),('lateral',1.43),('medial',.81),('trace',1.12),('bridge',6.),('radial',9.4),('upper',1.1),('softcap',1.51),('fairtip',.70),('belly',1.4)]:p.add_argument('--'+k,type=float,default=v)
    with threadpool_limits(limits=1,user_api='blas'):project_group(p.parse_args(),Ridge)
