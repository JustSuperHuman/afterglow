"""Balance arm thickness by cross section without inflating the inner fold.
The outside of the upper arm takes some of the load as the arm comes down.
A long proximal forearm taper retains the epicondyles and wrist landmarks.
"""
from brachium import *
class Line:
    def __init__(self,a,o,side,d):
        self.part=side+'ArmBalance'
        self.a=a;self.o=o;self.side=side
        self.names=sum([control_names(a,g,side)for g in ('Shoulder','Elbow')],[])
        self.cols=[a.names.index(n)for n in self.names]
        A,B,H=[a.head(side+b)for b in ('Arm','ForeArm','Hand')]
        self.fem=fem=a.who==PAIR[1]
        X,Y,Z=((a.p-A)*[d,1,1]*1000.).T
        ell=np.linalg.norm(A-B)*1e3
        reach=np.linalg.norm(H-B)*1e3
        X=np.where(X<ell,X*300./ell,300.+(X-ell)*270./reach)
        used=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(X>0.)&(X<544.)&(Y>-129.)&(Y<110.)
        self.ix=ids=np.flatnonzero(used)
        lut=np.full(len(a.p),-1);lut[ids]=np.arange(len(ids))
        self.p=a.p[ids]*1000.
        self.f=lut[a.f[used[a.f].all(1)]]
        self.skin=Skin(a,ids)
        self.op=Membrane(self.p,self.f)
        x,y,z=X[ids],Y[ids],Z[ids]
        c=np.array([32.,80.,125.,164.,204.,247.,291.,335.,383.,436.,520.])
        cy=PchipInterpolator(c,([-13.,-7.,-12.,-15.,-14.,-14.,-13.,-9.,-8.,-6.,-3.] if fem else
            [-19.,-21.,-15.,-19.,-20.,-19.,-22.,-14.,-15.,-10.,-4.]))(x.clip(c[0],c[-1]))
        cz=PchipInterpolator(c,([-13.,-18.,-21.,-24.,-26.,-28.,-23.,-18.,-14.,-10.,-3.] if fem else
            [22.,22.,16.,10.,8.,10.,14.,7.,11.,12.,9.]))(x.clip(c[0],c[-1]))
        y=y-cy;z=z-cz
        length=np.sqrt(y*y+z*z).clip(8.)
        v=y/length;u=z/length
        sidegate=step((v+.025)/.60)*band(x,32.,79.,218.,263.)
        slope=step((v-.07)/.72)*band(x,44.,80.,218.,272.)
        # The deltoid inserts along a diagonal, continued by the lateral
        # head of triceps and the brachialis at the lower outer arm.
        tri=bell(x,175.,39.)*bell(u,-.36,.36)
        bra=bell(x,213.,28.)*bell(u,.35,.28)
        bi=bell(x,160.,42.)*bell(u,.57,.31)
        plane=bell(x,168.,48.)*bell(u,.19,.115)
        dip=bell(x,124.+18.*u-31.*u**2,12.)*bell(u,.39,.45)
        self.out=sidegate*(1.97*tri+1.66*bra+1.96*bi-1.51*plane-1.29*dip)*o.detail
        self.out*=.81 if fem else 1.
        self.gain=slope*bell(x,159.,51.)*o.restore
        self.gain+=sidegate*o.edge*bell(x,130.,26.)*bell(u,.045,.42)
        self.crest=bell(u,-.32,.60)*bell(x,86.,51.)*sidegate
        self.face=(bell(u,.57,.31)-.56*bell(u,-.34,.4))*sidegate*bell(x,165.,43.)
        self.lateral=sidegate
        # The forearm is thicker radially, thinner as it approaches the
        # wrist. Keep the pronator interval and the long extensor plane.
        gate=band(x,317.,365.,421.,513.)
        fore=gate*bell(x,385.,66.)
        self.base=np.zeros((len(x),3),'d')
        self.base[:,1]=-fore*y*o.squeeze/58.
        self.base[:,2]=fore*(o.depth*z/51.+o.underside*step((-v-.51)/.45))
        groove=bell(x,408.,47.)*bell(u,-.07,.115)*step((v-.35)/.57)
        shell=bell(x,397.,44.)*(bell(u,.46,.28)+.67*bell(u,-.58,.26))*step((v+.16)/.83)
        self.base[:,1]+=gate*(1.27*shell-.92*groove)*o.fore
        self.base[:,2]+=gate*o.fore*(1.02*shell*u-.47*groove)
        self.waist=bell(x,295.,18.)*step((-v-.52)/.44)
        self.weight=np.maximum(sidegate,gate*.83)
        self.broad=broad=step((v+.1)/.51)*band(x,15.,65.,205.,247.)
        self.weight=np.maximum(self.weight,broad)
        self.u=u
        # The radial and anterior borders meet in flexion. A loaded upper
        # arm cannot keep the expanded silhouette of a relaxed elbow here.
        self.contact=step((u+.11)/.49)*step((258.-x)/53.)
        self.lip=step((x-269.)/97.)*step((u+.17)/.55)
        self.flatten=bell(x,380.,51.)*gate*step((u-.04)/.61)
        self.carve=bell(x,315.,26.)*bell(u,-.02,.47)*step((v-.27)/.63)
        self.expand=bell(x,192.,44.)*bell(u,-.19,.44)*sidegate
        self.weight=np.maximum(self.weight,self.carve if o.notch else 0.)
    def shape(self,low,active,flex):
        o=self.o
        s=self.base+np.zeros(np.shape(low)+(1,)) if np.ndim(low)>0 else self.base.copy()
        s[...,1]+=(self.out*(.70+.3*active)+self.gain*(o.openclose+(1.-o.openclose)*low)+self.crest*o.cap)
        s[...,2]+=self.face*o.project*(.65+.35*flex)
        s[...,1]+=self.expand*o.fill-self.carve*o.notch
        s[...,2]-=self.flatten*o.taper
        return s
    def refine(self,q):
        o=self.o
        z=self.op.smooth(q,o.scale)
        b=self.op.smooth(q,o.scale*2.15)
        return (z-q)*o.soft*self.weight[:,None]+(b-z)*o.cut*self.broad[:,None]
    def smooth(self,q):
        return self.shape(0.,0.,0.)+self.refine(q)
    def apply(self,M,q,ref):
        F=frames(self.a,self.side,M)
        k=F['D']
        f=norm(F['H']-F['E'])
        low=step((-k[:,1:2]-.51)/.45)
        flex=step((.86-(f*k).sum(-1,keepdims=True))/1.36)
        active=.65*flex+.35*low
        change=self.shape(low,active,flex)
        if self.o.guard:
            gate=step((-(f*k).sum(-1,keepdims=True)-.10)/.61)
            change*=1.-(gate*(self.contact+self.lip*.37)*self.o.guard)[...,None]
        R=to_np(maps(self.a,M,self.ix))
        return (R@change[...,None])[...,0]+self.refine(q)
if __name__=='__main__':
    p=parser()
    p.set_defaults(ridge=.0016,samples=74,geometry=.63,cap=-1.3)
    p.add_argument('--arm-takes',nargs='+',default=['drop2'])
    for k,v in [('restore',9.5),('edge',2.55),('detail',1.2),('fore',.82),('squeeze',6.3),
        ('depth',.57),('underside',-.65),('project',1.22),('scale',6.25),('soft',.57),
        ('cut',.37),('openclose',.28),('taper',0.),('guard',0.),('notch',0.),('fill',0.)]:
        p.add_argument('--'+k,type=float,default=v)
    with threadpool_limits(limits=1,user_api='blas'):project_group(p.parse_args(),Line)

