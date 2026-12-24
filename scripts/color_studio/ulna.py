"""Model the posterior elbow and its attachments in the moving hinge frame.
A cross-section through each bend tracks the olecranon, the triceps tendon,
medial and lateral epicondyles, and the slope of the proximal ulna. All
changes return to the existing rig as rest and angle-dependent offsets.
"""
from brachium import *
from section import project as moving_frame
from domain import Patch

class Ulna:
    def __init__(self,a,o,side,sgn):
        p=self.domain=Patch(a,'Elbow',side)
        self.part=side+'Ulna'
        self.side=side;self.sgn=sgn
        self.a,self.o=a,o
        self.fem=a.who==PAIR[1]
        self.ix=p.ix;self.names=p.names;self.cols=p.cols
        self.p=p.p.astype('d')
        self.f=p.faces
        self.op=Membrane(self.p,self.f)
        self.skin=Skin(a,self.ix)
        x,y,z=(self.p-a.head(side+'ForeArm')*1000.).T
        # Positive x toward the body, y toward the shoulder, z posterior.
        x,y,z=-y,-sgn*x,-z
        self.x,self.y,self.z=x,y,z
        self.zone=step((188.-abs(y))/64.)
        self.center=step((117.-abs(y))/64.)
        self.mid=x-(13.5 if self.fem else 19.0)
        plane=27. if self.fem else -14.
        self.back=step((z-plane+24.)/42.)
        self.sides=step((np.abs(self.mid)-19.)/18.)
        self.guard=step((z-plane+57.)/39.)
        self.block=np.maximum(self.back,.92*self.sides*self.guard)*self.zone
        self.weight=np.maximum(self.zone*self.guard,self.center*.46)
        self.restframe=moving_frame(a,p,a.bind())
        self.frames={}
    def displacement(self,origin,T,theta,q):
        x,y,z=self.x,self.y,self.z
        fem=self.fem;o=self.o
        deg=theta[:,None]
        flex=step((deg-14.)/112.)
        deep=step((deg-86.)/53.)
        rel=(q-origin[:,None])@T
        X,Y,Z=rel.transpose(2,0,1)
        # Separate the short-wavelength ripples from the bone planes. The
        # filter runs over the actual skin and cannot bridge an open fold.
        v=self.op.smooth(rel,o.scale)
        big=self.op.smooth(rel,2.25*o.scale)
        fair=(v-rel)-.365*(big-v)
        gain=self.block*(o.smooth+.20*flex)
        rough=bell(y,-15.,31.)*step((-self.mid-16.)/22.)*self.guard
        gain=np.minimum(1.18,gain+.47*rough)
        answer=fair*gain[...,None]
        # Use only the smooth posterior flank and remain outside the
        # compressed biceps/forearm seam. Centre the female elbow on its
        # hinge. Her neutral surface sits further behind the bind pivot.
        cx=(6.5+1.1*flex) if fem else (29.5-6.*flex)
        cy=-2.2-4.*flex
        center=(13. if fem else 19.)
        A=X-cx;B=Y-cy
        outer=self.back*self.zone
        coarse=np.zeros_like(X)
        if fem:
            # Move the envelope, not only its most protruding vertex.
            wide=bell(y,1.,73.)*self.zone
            travel=(o.align+o.fold*flex)*(wide*(.27+.73*step((z+12.)/53.)))
            # Less translation at full flexion on the already-squashed side.
            coarse-=travel*(1.-.75*step((27.-Z)/53.)*deep)
            contour=bell(y,-6.,47.)*outer
            ext=step((-self.mid-14.)/23.)
            answer[...,0]+=o.narrow*(center-X)*(.63+.37*ext)*contour/47.
        else:
            # Relieve the lost depth between the triceps and forearm. Do
            # not inflate the distal upper arm or displace the wrist.
            k=bell(y,-4.,32.)*self.back
            coarse+=o.lift*(.17*flex+.83*deep)*k*bell(A,0.,30.)
            # Average two isolated ridges at the edge of the flexed elbow.
            ridge=bell(y,-13.,25.)*self.sides*step((z+30.)/29.)
            answer+=(big-v)*(.31+o.ridgecoat*flex)[...,None]*ridge[:,None]
            coarse-=o.dip*ridge*flex*step((Z+7.)/39.)
        # Narrow tip, flat triangular attachment just above it. The crest
        # of the ulna exits at a small angle below the point of the elbow.
        width=13.2 if fem else 16.5
        tip=bell(A-.094*B,0.,width)*bell(B,0.,12.6)
        apex=bell(A,0.,8.4)*bell(B,-1.5,7.6)
        side=bell(abs(A-.05*B),21.8 if fem else 23.8,8.4)
        tendon=bell(A-.110*B,0.,16.)*bell(B,31.,22.)
        edge=side*bell(B,19.,19.)
        dip=bell(A,0.,21.)*bell(B,19.,8.5)
        ridge=bell(A+.107*B,0.,9.1)*bell(B,-37.,23.)
        fascia=bell(abs(A+.119*B),15.,6.7)*bell(B,-30.,18.)
        crest=tip*(3.45+3.75*flex)+apex*(.96+1.15*flex)+1.62*tendon-1.45*edge-1.55*dip
        crest+=ridge*(1.86+1.1*flex)-.89*fascia
        coarse+=o.point*crest*outer
        # The two palpable epicondyles sit at different levels, above the
        # olecranon at higher flexion. They have distinct neighbouring dips.
        polarity=(x-center)/np.sqrt(36.+(x-center)**2)
        a=bell(x,(58. if fem else 68.),17.)*bell(z,(28. if fem else -9.),23.)
        b=bell(x,(-31. if fem else -31.),16.)*bell(z,(18. if fem else -21.),27.)
        ce=bell(Y,5.+11.8*flex,15.6)
        mid=bell(Y,3.+9.4*flex,11.2)
        head=(a*(3.45+1.28*flex)*ce+b*(2.75+1.33*flex)*mid)
        notch=(a+b)*bell(Y,-16.,9.)*1.45
        hill=bell(Y,-27.,12.)*b*1.65
        elbow=self.center*step((Z+(21. if fem else 51.))/35.)
        extra=(head+hill-notch)*elbow*o.knob
        answer[...,0]+=extra*polarity
        coarse+=extra*.29
        # Conserve enough soft tissue just distal to the lateral condyle.
        # Long extensor and brachioradialis planes with an oblique interval.
        outer_head=bell(self.mid,-38.,12.)*bell(z,(34. if fem else -1.),23.)
        outer_belly=bell(self.mid,-44.,17.)*bell(z,(6. if fem else -34.),21.)
        interval=bell(self.mid,-40.,21.)*bell(z,(23. if fem else -16.),7.)
        strip=(2.5*outer_head*bell(y,-74.,36.)+3.25*outer_belly*bell(y,-87.,41.)
            -1.8*interval*bell(y,-75.,33.))*self.guard*self.zone
        answer[...,0]-=o.extensor*strip
        coarse+=o.extensor*outer_head*1.2*bell(y,-73.,26.)*self.zone
        answer[...,2]+=coarse
        return (answer@T.swapaxes(1,2))
    def smooth(self,q):
        return self.displacement(*self.restframe,q[None])[0]
    def apply(self,M,q,ref):
        return self.displacement(*moving_frame(self.a,self.domain,M),q)
if __name__=='__main__':
    p=parser()
    p.set_defaults(joint_poses=True,ridge=.00059,limit=28.,geometry=.69)
    for key,val in [('scale',6.75),('smooth',.86),('align',8.3),('fold',10.6),('lift',6.2),
        ('dip',1.5),('point',.93),('knob',1.),('ridgecoat',.55),('extensor',1.16),('narrow',2.)]:
        p.add_argument('--'+key,type=float,default=val)
    with threadpool_limits(limits=1,user_api='blas'):project_group(p.parse_args(),Ulna)

