"""Dorsum of the wrist. Preserve the grip, finger roots and palmar contact.
Use an asymmetric material fit to keep the ulnar styloid visible without a
round step between the end of the forearm and the metacarpal bases.
"""
from brachium import *
from domain import Patch
class Carpus:
    def __init__(self,a,o,side,d):
        p=Patch(a,'Wrist',side)
        self.names=p.names+[n for n in control_names(a,'Elbow',side) if 'Response' in n]
        self.cols=[a.names.index(n) for n in self.names]
        self.ix=p.ix;self.p=p.p;self.f=p.faces;self.part=side+'Carpus'
        self.a=a;self.side=side;self.o=o
        self.skin=Skin(a,self.ix)
        self.op=Membrane(self.p,self.f)
        self.male=male=a.who==PAIR[0]
        x,y,z=((self.p-a.head(side+'Hand')*1e3)*[d,1.,1.]).T
        # Older sculpts were not mirror images. The relative dorsal height
        # of the right wrist had excessive curvature at the carpal bones.
        cap=(.83 if male else (3.8 if d>0 else 7.94))
        f=step((y+.4)/17.)
        t=band(x,-108.,-75.,11.,42.)
        self.bulge=bell(x,-12.6,20.6)*bell(z,-6.2 if not male else 2.,27.)
        self.adjust=-(cap*o.fit)*self.bulge
        # A softly flared end to the radius. Separate the extensor ridges
        # which run into the index and middle metacarpals on the back.
        a1=bell(z,-24. if not male else -20.,6.3)*bell(x,-9.,8.6)
        a2=bell(z,17. if not male else 23.,9.5)*bell(x,-6.,13.)
        k=z-(.092*x+(-5.4 if not male else 4.5))
        long=bell(x,-16.,39.)*(.74*bell(k,-9.,4.6)+.69*bell(k,3.,4.1)+.55*bell(k,15.,4.6))
        gap=bell(x,-24.,36.)*(.41*bell(k,-3.,3.4)+.38*bell(k,10.,3.9))
        mix=(1. if male else .83)*o.tendons
        self.target=np.zeros_like(self.p)
        self.target[:,1]=(self.adjust+mix*(1.61*a1+.57*a2+long-gap))*f*t
        self.target[:,2]=mix*(-.81*a1+.56*a2)*t*f
        self.weight=t*step((y+10.)/19.)
        self.flex=band(x,-63.,-27.,17.,39.)*step((y+7.)/16.)
    def plane(self,q,rest=None):
        p=self.op.smooth(q,self.o.fine)
        u=self.op.smooth(q,self.o.size)
        smooth=(p-q)-.12*(u-p)
        return smooth*(self.o.fair*self.weight[:,None])
    def smooth(self,q):return self.target+self.plane(q)
    def apply(self,M,q,ref):
        F=self.a.analyze(M,self.side)
        v=step((abs(F['fore-twist'])-35.)/51.)[:,None]
        w=step((abs(F['hand-swing'])-6.)/49.)[:,None]
        R=to_np(maps(self.a,M,self.ix))
        pale=(R@self.target[...,None])[...,0]
        qp=q+pale
        after=self.op.smooth(qp,self.o.fine)
        ripple=(after-qp)*((self.o.condition*v+.16*w)*self.flex)[...,None]
        return pale+self.plane(q)+ripple
if __name__=='__main__':
    p=parser()
    p.set_defaults(geometry=.89,ridge=.00061,film=2.2,samples=52,motion='sidePath19',fair=.65,fine=6.4,size=12.)
    p.add_argument('--arm-takes',nargs='+',default=['drop19','seated6'])
    for k,v in [('fit',1.),('tendons',1.),('condition',.55)]:p.add_argument('--'+k,type=float,default=v)
    with threadpool_limits(limits=1,user_api='blas'):project_group(p.parse_args(),Carpus)

