"""Exact clearance at each fingertip, palm and finger root.
All co-ordinates measuring the body are in millimeters.
"""
from armhang import *
from grasp import sets
from hands import inputs,articulate,joint_ids
from line_of_pull import chain,attach,segment
from scipy.spatial.transform import Rotation
from scipy import sparse
from scipy.interpolate import CubicSpline
from threadpoolctl import threadpool_limits
import json

class SideSurface:
    def __init__(self,a,side,thigh=True):
        d=1 if side=='Left' else -1
        x,y,z=a.p.T
        # Include both the front and rear of the pelvis for oblique palms.
        take=(d*x>-.165)&(abs(x)<.321)&(y>a.hy-(.54 if thigh else .3))&(y<a.hy+.39)
        take&=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
        self.wi=np.where(take)[0]
        lut=np.full(len(x),-1)
        lut[self.wi]=np.arange(len(self.wi))
        f=lut[a.f[take[a.f].all(1)]]
        self.surf=Surface(a.p[self.wi],f)
        self.body=Skin(a,self.wi,normals=False)
        i,digit=sets(a,side)
        self.hi=i
        self.palm=Skin(a,i,normals=False)
        self.digit=digit
        self.bones=joint_ids(a,side)
        r=a.first[i]
        J=a.J[r][np.arange(len(r)),a.W[r].argmax(1)]
        self.phalanx=np.select([np.isin(J,self.bones[:,0]),np.isin(J,self.bones[:,1]),np.isin(J,self.bones[:,2])],[1,2,3],0)
        self.side=side
        self.grps=[np.where(self.digit==j)[0] for j in range(6)]
        self.digits=[np.where((self.digit==j)&(self.phalanx>=2))[0] for j in range(5)]
        self.digits+=self.grps[-1:]
        self.regions=[np.where((self.digit==j)&(self.phalanx==k))[0]for j in range(5)for k in range(1,4)]+self.grps[-1:]
    def measure(self,q,v):
        return evaluate(np.ascontiguousarray(q),self.surf.f,self.surf.nodes,np.ascontiguousarray(v))
    def geometry(self,m,w,hand=False):
        body=self.palm if hand else self.body
        return np.concatenate([to_np(body.evaluate(m[j:j+12],w[j:j+12],False)[0])*1000. for j in range(0,len(m),12)])
    def report(self,a,m,w,label,samples=()):
        q=self.geometry(m,w)
        p=self.geometry(m,w,True)
        D=self.measure(q,p)[...,0]
        G=np.stack([D[:,g].min(1) for g in self.grps],1)
        U=np.stack([D[:,g].min(1) for g in self.regions],1)
        K=(D<3).sum(1)
        print(a.who,label,self.side,'contact fraction, count',np.round(np.mean(G<3.,axis=0),2),np.percentile(K,[0,50,100]).astype(int))
        print('finger roots + tips by region (index, middle, ring, pinky, thumb, palm)',np.percentile(U,[0,50,100],axis=0).round(1),flush=True)
        if samples:
            for j in samples:
                print(j,'closest',np.round(G[j],2),'fingers',np.round(U[j,2:-1:3],1))
                print('  vector',np.round(inputs(a,m[[j]],self.side)[0,:4,:,2],3).T)
        return dict(gap=G,sub=U,count=K)
def run(o):
    torch.set_num_threads(3);set_num_threads(5)
    for who,tag,cap in o.sets:
        a=ready(who,tag)
        d=W/'perform'/cap/who
        report={}
        for s in SIDES:
            reader=SideSurface(a,s)
            for slug in o.slugs:
                DATA=dict(np.load(d/(slug+'.npz')))
                rows=np.arange(0,len(DATA['mat']),o.step)
                m=DATA['mat'][rows]
                w=coefficients(a,m)
                report[slug+s]=reader.report(a,m,w,slug,[0,len(rows)//2] if o.detail else [])
            del reader
        np.savez(W/'metrics'/('grasp-'+who+'-'+tag+'-'+cap+'.npz'),**{k+'-'+u:v for k,z in report.items()for u,v in z.items()})
        del a
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--sets',nargs=3,action='append',required=True)
    p.add_argument('--slugs',nargs='+',default=['lunge','switch'])
    p.add_argument('--step',type=int,default=4)
    p.add_argument('--detail',action='store_true')
    with threadpool_limits(limits=1,user_api='blas'):run(p.parse_args())

