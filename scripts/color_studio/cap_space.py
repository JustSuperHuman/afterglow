"""Clavicle and humerus travel during a deep arm sweep.
Evaluate deformation, shoulder fold and end-point error in the same pose.
Local axes are in the chest frame, reflected before generating the rotation.
"""
from studio import *
from bend_view import ready
from motion_replay import Reader
from arm_assess import restore
from arm_field import subtree
from batched_response import coefficients
from posture import around
from shoulder_path import multiply
from scipy.stats import qmc
from clearance import Surface,record
from threadpoolctl import threadpool_limits
from numba import set_num_threads
import torch,time,argparse

def steer(a,m,side,q):
    s=1. if side=='Left'else -1.
    R=m[:,a.idx['Spine2'],:3,:3]*np.array([s,1.,1.])
    def p(key):
        j=a.idx[side+key]
        return position(m[:,j],a.jp[j])
    O,A,E=p('Shoulder'),p('Arm'),p('ForeArm')
    sign=s*R
    shoulder=np.column_stack([np.zeros(len(m)),-q[:,0],q[:,1]])
    S=rotvec(multiply(sign,shoulder))
    U=rotvec(multiply(sign,q[:,2:5]))
    V=U@orient(norm(E-A),s*q[:,5])
    delta=multiply(S,A-O)-(A-O)
    rows=np.arange(len(m))
    out=m.copy()
    around(m,out,rows,np.array([a.idx[side+'Shoulder']]),S,O,np.zeros_like(A))
    around(m,out,rows,np.array([a.idx[side+'Arm']]),V,A,delta)
    around(m,out,rows,np.asarray(subtree(a,side+'ForeArm')),U,A,delta)
    return out

def travel(a,m,side,q):
    out=restore(a,m,steer(a,m,side,q),False)
    z=np.array([a.idx[side+n] for n in ['Arm','ForeArm','Hand']])
    d=position(out[:,z],a.jp[z])-position(m[:,z],a.jp[z])
    return out,np.linalg.norm(d,axis=2)*1000.

class Sleeve:
    def __init__(self,a,side):
        self.a=a;self.side=side
        x,y,z=a.p.T
        u=x*(1. if side=='Left'else -1.)
        keep=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(u>.048)&(u<.444)&(y>a.hh-.244)&(y<a.hh+.127)
        k=np.flatnonzero(keep)
        rel=np.full(len(a.p),-1);rel[k]=np.arange(len(k))
        self.k=k
        self.skin=Skin(a,k)
        self.P=a.p[k]*1.e3
        f=rel[a.f[keep[a.f].all(1)]]
        self.wall=Surface(self.P,f)
        A,B,C=self.P[f].transpose(1,0,2)
        r=np.linalg.norm(np.cross(B-A,C-A),axis=1)
        ok=(r>1.74)&(abs(A[:,0])<381.)
        self.tri=torch.as_tensor(f[ok].astype('int64'),device=DEFAULT_DEVICE).T
        self.area=tensor(r[ok])
        e=rel[a.edges[keep[a.edges].all(1)]]
        length=np.linalg.norm(self.P[e[:,0]]-self.P[e[:,1]],axis=-1)
        sel=(length>1.2)&(length<40)
        self.edge=torch.as_tensor(e[sel].astype('int64'),device=DEFAULT_DEVICE).T
        self.length=tensor(length[sel])
    def assess(self,m,W0=None,batch=48):
        w=coefficients(self.a,m,4)if W0 is None else W0
        i,j,k=self.tri;x,y=self.edge
        vals=[]
        for b in range(0,len(m),batch):
            m1=m[b:b+batch];w1=w[b:b+batch]
            q,n=self.skin.evaluate(m1,w1)
            q=q*1000.
            cr=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
            dot=(cr*unit(n[:,i]+n[:,j]+n[:,k])).sum(-1)
            ar=dot/self.area
            length=torch.linalg.norm(q[:,x]-q[:,y],dim=2)/self.length
            met=torch.stack([(ar<0.).sum(1),ar.amin(1),(ar<.1).sum(1),
                   torch.clamp(.14-ar,min=0.).square().sum(1),(length<.35).sum(1),
                   torch.clamp(.37-length,min=0.).square().sum(1),(length>2.).sum(1),length.amax(1)],1)
            hits,pairs=record(to_np(q),self.wall.edges,self.wall.f,self.wall.nodes,3400)
            ii,jj=np.where(np.arange(3400)<hits[:,None])
            span=np.zeros(len(q))
            if len(ii):
                E,F=pairs[ii,jj].T
                delta=self.P[self.wall.edges[E]].mean(1)-self.P[self.wall.f[F]].mean(1)
                np.maximum.at(span,ii,np.linalg.norm(delta,axis=1))
            vals.append(np.c_[hits,span,to_np(met)])
        return np.concatenate(vals)

def candidates(rank):
    idx=np.r_[np.eye(6),-np.eye(6)]
    scale=np.array([13,9,10,14,10,24])
    pattern=np.vstack([np.zeros(6),idx*.25,idx*.6,idx,idx*1.45])
    samples=qmc.Sobol(6,seed=36421).random_base2(rank)*2-1.
    return np.deg2rad(np.vstack([pattern,samples])*scale)

def study(a,side,rows,bank,o):
    if not rows:return
    zone=Sleeve(a,side)
    settings=candidates(o.rank)
    mags=np.rad2deg(settings)
    data=[];tic=time.monotonic()
    for row in rows:
        m=bank.matrices([row])
        out,d=travel(a,np.repeat(m,len(settings),axis=0),side,settings)
        tests=zone.assess(out)
        hit,span,bad,low,tiny,thin,short,shrink,long,hi=tests.T
        drift=((d/[32.,76.,116.])**2).sum(1)+((mags/[16.,11.,13.,15.,13.,26.])**2).sum(1)
        cost=hit*.21+span*.028+bad*.09+tiny*.037+thin*3.2+short*.018+shrink*1.3+long*.02+drift
        print(a.who,side,row,'raw',tests[0].round(3),'sec',round(time.monotonic()-tic,2),flush=True)
        for use in [np.arange(len(mags))<49,np.arange(len(mags))>0]:
            k=np.argmin(cost+1.e8*(~use))
            print('  pick',row,k,'deg',mags[k].round(2),'mm',d[k].round(1),'quality',tests[k].round(2),flush=True)
        data.append(np.column_stack([cost,d,tests]))
    np.savez(W/'metrics'/(a.who+'-'+o.dest+'-'+side+'.npz'),choices=settings,ids=rows,data=np.stack(data))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dest')
    p.add_argument('--tag',default='figure177');p.add_argument('--bank',default='set181')
    p.add_argument('--who',choices=PAIR,default='ms-color')
    p.add_argument('--left',nargs='*',type=int,default=[13143,13247,17853,34180,31125,47084,47726])
    p.add_argument('--right',nargs='*',type=int,default=[16244,2347,10184,2314,47516])
    p.add_argument('--rank',type=int,default=7)
    o=p.parse_args()
    torch.set_num_threads(2);set_num_threads(6)
    with threadpool_limits(1,user_api='blas'):
        a=ready(o.who,o.tag);r=Reader(a,o.bank)
        study(a,'Left',o.left,r,o)
        study(a,'Right',o.right,r,o)

