"""Remove high frequency corrugation over the sliding scapula.
Protect the neck, lower armhole, crest of the shoulder and spine.
"""
from brachium import *
class ShoulderBlade:
    def __init__(self,a,o,side,d):
        self.a=a;self.o=o;self.side=side;self.sgn=d
        self.part=side+'Blade'
        self.names=control_names(a,'Shoulder',side)
        self.cols=[a.names.index(n) for n in self.names]
        hh=a.hh
        u,t,z=a.p.T
        x=u*1000.*d
        y=(hh-t)*1000.
        z=z*1e3
        fem=self.fem=a.who==PAIR[1]
        live=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(x>20.)&(x<342.)&(y<193.)&(y>-139.)&(z<55.)
        self.ix=ids=np.flatnonzero(live)
        self.p=a.p[ids]*1e3;self.skin=Skin(a,ids)
        lut=np.full(len(a.p),-1)
        lut[ids]=np.arange(len(ids))
        self.f=lut[a.f[live[a.f].all(1)]]
        self.op=Membrane(self.p,self.f)
        x,y,z=x[ids],y[ids],z[ids]
        if not fem:x=x-13.;z=z+23.
        # The posterior armpit is deep. Keep its narrow fold anchored.
        upper=band(x+.15*y,81.,120.,180.,230.)*band(y,-44.,-4.,69.,131.)
        lower=band(x,67.,101.,141.,196.)*band(y,26.,53.,87.,149.)
        ward=step((-z-25.)/30.)
        self.weight=np.maximum(upper,lower*.66)*ward
        self.streak=band(x,110.,133.,161.,188.)*band(y,-31.,16.,62.,95.)*ward
        self.pivot=(bell(y+.26*(x-150.),37.,21.)*bell(x,139.,26.)-.69*bell(y+.47*(x-167.),62.,13.)*bell(x,163.,31.))*self.weight
        self.edge=(bell(y+.13*(x-160.),2.,26.)*bell(x,183.,31.))*self.weight
    def rehab(self,q):
        o=self.o
        a=self.op.smooth(q,o.fine)
        b=self.op.smooth(q,o.size)
        small=a-q
        large=b-a
        # Retain broad contour by subtracting part of the coarser response.
        first=small-.236*large
        wide=small+o.broad*large
        c=q+(first*(o.fair*self.weight[:,None])+wide*(o.level*self.streak[:,None]))
        v=self.op.smooth(c,o.fine*.9)
        tip=((v-c)*(o.repeat*(self.streak+.31*self.weight))[:,None])
        return c-q+tip
    def smooth(self,q):
        change=self.rehab(q)
        change[...,2]-=self.pivot*self.o.crest+self.edge*self.o.pad
        return change
    def apply(self,M,q,ref):
        o=self.o
        reach=frames(self.a,self.side,M)['D']
        high=step((reach[:,1:2]+.1)/.91)
        fwd=step((reach[:,2:3]-.08)/.76)
        d=self.rehab(q)
        d[...,2]-=self.pivot*(1.-.61*fwd-.26*high)*o.crest+self.edge*(1.-.57*high)*o.pad
        return d
if __name__=='__main__':
    p=parser()
    p.set_defaults(ridge=.00055,fine=6.1,size=12.1,geometry=.82,samples=69,film=2.5,motion='sidePath19',fair=.87,broad=.045)
    p.add_argument('--arm-takes',nargs='+',default=['drop19','seated6'])
    for k,v in [('level',.38),('repeat',.67),('crest',.83),('pad',1.31)]:p.add_argument('--'+k,type=float,default=v)
    with threadpool_limits(limits=1,user_api='blas'):project_group(p.parse_args(),ShoulderBlade)

