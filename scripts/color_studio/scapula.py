"""Pose-dependent relief from the posterior deltoid to the flank."""
from axillary_touch import run as fit_blade
from thorax_fit import *

class Blade:
    part='Scapular'
    def __init__(self,a,opt):
        self.a=a;self.o=opt
        self.names=sum([control_names(a,'Shoulder',s) for s in SIDES],[])
        self.cols=[a.names.index(k) for k in self.names]
        t=1000.*(a.hh-a.p[:,1])
        u=np.abs(a.p[:,0]*1000+3.8)
        z=a.p[:,2]*1000.
        live=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(u<368.)&(t<411.)&(t>-96.)&(z<78.)
        ids=self.ix=np.flatnonzero(live)
        t,u,z=t[live],u[live],z[live]
        self.p=a.p[ids]*1000.
        self.sgn=np.sign(self.p[:,0]+3.8)
        self.t=t;self.u=u;self.z=z
        lut=np.full(len(live),-1)
        lut[ids]=np.arange(len(ids))
        self.f=lut[a.f[live[a.f].all(1)]]
        self.op=Membrane(self.p,self.f)
        # Work in material coordinates, so the muscle origins, taper and
        # tattoo move together under protraction, retraction and depression.
        pivot=band(u,33.,77.,220.,277.)*band(t,-61.,-8.,132.,190.)*step((-z-18.)/42.)
        edge=band(u,118.,163.,237.,309.)*band(t,-36.,23.,125.,173.)*step((-z+16.)/62.)
        lat=band(u,22.,81.,195.,238.)*band(t,64.,120.,245.,348.)*step((-z+7.)/65.)
        crest=band(u,35.,72.,130.,179.)*band(t,-48.,6.,100.,192.)*step((-z-34.)/43.)
        # Protect the cervical attachment, axillary interval and small
        # spinal groove. The change on the lower lat is a wide arc.
        self.fossa=np.maximum(pivot,crest)
        self.edge=edge
        self.lat=lat
        self.weight=np.maximum.reduce([pivot*.92,edge,lat*.67,crest*.71])
        self.skin=Skin(a,ids)
    def form(self,q,m=None):
        o=self.o;t=self.t;u=self.u;z=self.z
        # Retain the main sweeps of the muscle but remove the residual
        # diagonal pinch and the divot below the deltoid on retraction.
        p=self.op.smooth(q,o.fine)
        f=self.op.smooth(q,o.size)
        fine=(p-q)*self.weight[:,None]
        coarse=(f-p)*np.maximum(self.fossa*.82,self.edge)[:,None]
        diff=o.polish*(1.032*fine+o.broad*coarse)
        q1=q+diff
        diff+=o.rim*(self.op.smooth(q1,9.)-q1)*self.edge[:,None]
        trap=bell(u-65.+.215*(t-63.),0.,23.)*bell(t,73.,47.)
        infraspinatus=bell(t-54.+.16*(u-96.),0.,26.)*bell(u,118.,37.)
        border=bell(t-94.+.53*(u-132.),0.,21.)*bell(u,159.,39.)
        # The lower border of the posterior deltoid leads into a broad
        # curved insertion as the humerus elevates. Under load the shaft
        # shortens towards its inner origin and gains a little fullness.
        base=bell(t-103.+.29*(u-197.),0.,28.)*bell(u,198.,41.)
        fold=bell(t-82.+.31*(u-188.),0.,24.)*bell(u,171.,37.)
        strand=bell(u-127.+.42*(t-172.),0.,38.)*bell(t,185.,77.)
        outer=bell(u-162.+.196*(t-183.),0.,26.)*bell(t,188.,49.)
        mass=o.form*self.fossa*(3.8*trap+3.25*infraspinatus+1.6*border)
        hill=o.fold*self.edge*(1.4*base+3.41*fold)
        wing=o.wing*self.lat*(6.9*strand+2.8*outer)
        if m is None:
            high=reach=retract=risk=0.
        else:
            high,reach,retract,risk=[np.zeros((len(m),len(t)))for _ in range(4)]
            for side,sgn in zip(SIDES,(1.,-1.)):
                i,j=[self.a.idx[side+k] for k in ('Arm','ForeArm')]
                v=norm(position(m[:,j],self.a.jp[j])-position(m[:,i],self.a.jp[i]))
                idx=self.sgn==sgn
                high[:,idx]=step((v[:,1:2]-.035)/.81)
                reach[:,idx]=step((v[:,2:3]-.08)/.72)
                retract[:,idx]=step((-.01-v[:,2:3])/.52)
                risk[:,idx]=step((.186-sgn*v[:,:1])/.44)*step((.24-v[:,2:3])/.44)
        tone=(mass*(1.+.21*retract-.24*reach-.26*high)+
              hill*(1.+.29*retract-.31*high)+wing*(1.+.35*retract-.22*high))
        diff[...,2]-=tone
        diff[...,0]+=self.sgn*(.21*wing+.19*hill+o.glide*(reach-retract)*self.fossa*2.8)
        diff[...,1]+=o.glide*self.fossa*(1.7*high-.51*retract)
        if m is not None:
            # At high external rotation, leave the fold enough space for
            # the upper arm without shrinking the posterior torso.
            diff*=(1.-.77*risk*np.maximum(self.edge,step((u-104.)/54.)*.54))[...,None]
        return diff
    def smooth(self,q):
        return self.form(q)
    def apply(self,m,q,ref):
        diff=self.form(q,m)
        length=np.linalg.norm(diff,axis=-1,keepdims=True)
        diff*=np.minimum(1.,self.o.limit/length.clip(.001))
        return diff
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src');p.add_argument('dest')
    p.add_argument('--samples',type=int,default=88)
    p.add_argument('--bank',default='pathTrialJ')
    for k,v in [('film',3.59),('ridge',.00116),('fine',6.8),('size',15.2),('polish',.97),('broad',.56),('limit',8.3),('form',.91),('fold',.90),('wing',.95),('rim',.53),('glide',.94)]:
        p.add_argument('--'+k,type=float,default=v)
    with threadpool_limits(limits=1,user_api='blas'):fit_blade(p.parse_args(),Blade)
