"""Test elbow plane alignment around the humeral shaft.

Change the orientation of the arm around its own axis. Both the joint
centres and all hand and finger transforms remain fixed.
"""
from studio import *
from bend_view import ready
from body_check import classify,Surface,record
from cycle_eval import Reader
from motion import helper_rotations
from batched_response import coefficients
import argparse,torch,time
from threadpoolctl import threadpool_limits
from numba import set_num_threads

def info(a,m,s):
    joint=a.idx[s+'Arm'];fore=a.idx[s+'ForeArm']
    x=a.axis(s+'ForeArm',s+'Hand')
    face=np.array([0.,0.,1.])
    R=relative(m,fore,joint);d=R@x
    return np.column_stack([np.arccos((d@x).clip(-1,1)),
            np.arctan2(d@np.cross(x,face),d@face),split_twist(R,x),
            split_twist(relative(m,joint,a.idx[s+'Shoulder']),x)])
def rotate(a,m,s,angle):
    j=a.idx[s+'Arm']
    i=np.flatnonzero(abs(angle)>1.e-8)
    if not len(i):return
    x=a.axis(s+'Arm',s+'ForeArm')
    A=m[i,j,:3,:3]
    Q=A@orient(x,angle[i])
    m[i,j,:3,3]+=(A-Q)@a.jp[j]
    m[i,j,:3,:3]=Q
def refresh(a,m):
    return helper_rotations(a,m,{k:v for k,v in a.profile.items()if k!='Thumb'},copy=False)

class Zone:
    def __init__(self,a,s):
        x,y,z=a.p.T
        sign=1. if s=='Left'else -1.
        mask=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(sign*x>-.146)&(y>a.hy+.04)&(sign*x<abs(a.head(s+'Hand')[0])+.071)
        ids=self.ids=np.flatnonzero(mask)
        lut=np.full(len(mask),-1);lut[ids]=np.arange(len(ids))
        f=lut[a.f[mask[a.f].all(1)]]
        self.a=a
        self.surf=Surface(a.p[ids],f)
        self.use=Skin(a,ids,normals=False)
        self.P=a.p[ids]*1.e3
        self.F=f
        side=self.P[f,0].mean(1)*sign
        arm=abs(a.head(s+'Arm')[0])*1000.
        elbow=abs(a.head(s+'ForeArm')[0])*1000.
        self.where=[(side>arm-55)&(side<arm+100),abs(side-elbow)<113]
        self.t0=self.P[f[:,1]]-self.P[f[:,0]]
        self.t1=self.P[f[:,2]]-self.P[f[:,0]]
        self.n0=norm(np.cross(self.t0,self.t1))
        self.length=np.linalg.norm(self.t0,axis=-1).clip(1.e-6)
        self.name=s
        names,ix=classify(a,ids);self.labels=names[ix]
        self.g=(self.P[:,0]*sign>elbow-138.)
        self.lower=(self.P[:,0]*sign>elbow)
        self.upper=(self.P[:,0]*sign>arm+128.)&(self.P[:,0]*sign<elbow)
    def count(self,m,details=False):
        a=self.a;s=self.surf
        w=coefficients(a,m,2)
        stats=np.zeros((len(m),9),float)
        for j in range(0,len(m),12):
            q,n=self.use.evaluate(m[j:j+12],w[j:j+12],False)
            q=to_np(q)
            h,d=record(q,s.edges,s.f,s.nodes,4800)
            for i in np.flatnonzero(h):
                if h[i]>4800:l,r=s.pairs(q[i])
                else:
                    e,t=d[i,:h[i]].T
                    l,r=s.edges[e],s.f[t]
                dist=np.linalg.norm(self.P[l].mean(1)-self.P[r].mean(1),axis=1)
                k=self.g[l[:,0]]|self.g[r[:,0]]
                stats[i+j,:5]=len(l),k.sum(),(k&(dist>60.)).sum(),(~k).sum(),dist.max()
            if details:
                f=self.F
                length=np.linalg.norm(q[:,f[:,0]]-q[:,f[:,1]],axis=2)*1000./self.length
                for t,group in enumerate(self.where):
                    z=length[:,group]
                    stats[j:j+len(q),5+2*t:7+2*t]=np.c_[z.min(1),z.max(1)]
        return stats

def sweep(a,o):
    s=o.side
    bank=Reader(a,o.bank)
    m=bank.matrices(o.rows)
    angles=np.deg2rad(o.deg)
    y=m.repeat(len(angles),axis=0)
    sig=1. if s=='Left'else -1.
    rotate(a,y,s,sig*np.tile(angles,len(m)))
    y=refresh(a,y)
    ids=[a.idx[s+k]for k in ('Arm','ForeArm','Hand')]
    delta=np.linalg.norm(position(y[:,ids],a.jp[ids])-position(m.repeat(len(angles),axis=0)[:,ids],a.jp[ids]),axis=-1)
    print(a.who,'joint shift (mm)',delta.max()*1000.,'angles',o.deg,flush=True)
    g=Zone(a,s)
    stats=g.count(y,True).reshape(len(m),len(angles),-1)
    pose=np.rad2deg(info(a,m,s))
    for i,r in enumerate(o.rows):
        u=stats[i]
        print(r,'orig',np.rint(pose[i]).astype(int),'el',u[:,1].astype(int).tolist(),'shoulder',u[:,3].astype(int).tolist(),'strain',u[:,6].round(2),u[:,8].round(2),flush=True)
    np.savez(W/'metrics'/(a.who+'-'+o.id+'.npz'),stats=stats,angles=angles,rows=o.rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id')
    p.add_argument('--bank',default='set163');p.add_argument('--tag',default='figure177')
    p.add_argument('--side',default='Left',choices=SIDES)
    p.add_argument('--rows',type=int,nargs='+',default=[47887,47889,47890,47891,47892,47893,47894,47896,53618])
    p.add_argument('--deg',type=float,nargs='+',default=[0.,-8.,-16.,-23.,-31.,-39.,-48.,-56.,-65.,-75.,-86.])
    p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    o=p.parse_args()
    torch.set_num_threads(2);set_num_threads(3)
    with threadpool_limits(1,user_api='blas'):
        for who in o.who:sweep(ready(who,o.tag),o)
