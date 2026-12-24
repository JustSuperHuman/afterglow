"""Measure the extra pelvic rotation and lumbar excursion needed in a very
deep tuck. Evaluate the original rig on each candidate. Foot anchor
positions stay where the choreography put them.
"""
from studio import *
from bend_view import ready
from body_check import classify, Surface, record
from cycle_eval import Reader
from swivel import swivel, read_net
from posture import chain
import stride_space, trunk_field, step_arc
from motion import helper_rotations
from batched_response import coefficients
from numba import set_num_threads
import time, torch, argparse

def aligned(a,m,foot):
    return stride_space.fit(a,swivel(a,m,read_net(a,'swivel50')),foot)
def targets(a,m,net):
    feat,g=trunk_field.inputs(a,m)
    return trunk_field.predict(feat,g,net)
def orientate(a,m,angles,net,foot):
    y=chain(a,m,trunk_field.expand(angles,net['release']))
    if foot.get('cross'):y=step_arc.cross(a,y,foot['cross'])
    if foot.get('swing'):
        from step_reach import apply
        y=apply(a,y,foot['swing'])
    return helper_rotations(a,y,{k:v for k,v in a.profile.items()if k!='Thumb'},copy=False)
class Folds:
    def __init__(self,a):
        x,y,z=a.p.T
        mask=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(y>a.knee-.089)&(abs(x)<.246)
        mask&=((y<a.hh-.188)|(abs(x)<.180))
        self.ids=ids=np.flatnonzero(mask)
        lut=np.full(len(mask),-1);lut[ids]=np.arange(len(ids))
        f=lut[a.f[mask[a.f].all(1)]]
        self.a=a
        self.surf=Surface(a.p[ids],f)
        self.use=Skin(a,ids,normals=False)
        self.P=a.p[ids]*1.e3
        names,ix=classify(a,ids);label=names[ix]
        self.field=np.array([name[1:]if name[0] in 'LR' else name for name in label])
        self.low=np.isin(self.field,['hip','thigh','knee','shin'])
    def count(self,y,span=75.,output=False):
        a=self.a;s=self.surf
        w=coefficients(a,y,0)
        stats=np.zeros((len(y),5),int)
        rows=[];pairs=[]
        for j in range(0,len(y),24):
            q=to_np(self.use.evaluate(y[j:j+24],w[j:j+24],False)[0])
            h,d=record(q,s.edges,s.f,s.nodes,11000)
            for i in np.flatnonzero(h):
                if h[i]>11000:l,r=s.pairs(q[i])
                else:
                    e,t=d[i,:h[i]].T
                    l,r=s.edges[e],s.f[t]
                ok=self.low[l[:,0]]|self.low[r[:,0]]
                l,r=l[ok],r[ok]
                if not len(l):continue
                dist=np.linalg.norm(self.P[l].mean(1)-self.P[r].mean(1),axis=1)
                high=dist>span
                stats[i+j]=len(l),high.sum(),(dist>190.).sum(),dist.max(),(dist>310.).sum()
                if output:
                    rows.append(np.full(len(l),i+j));pairs.append(self.ids[np.c_[l,r]])
        return (stats,rows,pairs)if output else stats

def sweep(o):
    groups=np.array(o.rows)
    a=ready(o.who,o.tag)
    src=Reader(a,o.source)
    if o.who=='mr-color'and not o.fine:groups=np.array([2850,2912,18900,24884,24894,24900,65476])
    foot=stride_space.read(a,o.foot)
    net=trunk_field.read(a,o.trunk)
    m=aligned(a,src.matrices(groups),foot)
    orig=targets(a,m,net)
    part=Folds(a)
    directions=np.asarray([[1.,1.,1.,1.],[0.,1.,1.,1.],[1.,0.,0.,0.],
          [1.,.75,.57,.34],[.48,.88,.97,1.],[1.,1.04,.91,.74],[1.,.42,.22,.16]])
    d=np.zeros((1,4))
    axis=np.arange(2.,25.,3.)
    if o.fine:
        directions=np.array([[1.,.4,.20,.09],[1.,0.,0.,0.],[0.,1.,1.,1.],[.3,.8,1.,1.],[-.38,.83,1.,1.]])
        axis=np.array([-4.,-2.,-1.,-.5,.5,1.,2.,3.,5.,7.])
    d=np.vstack([d,(directions[:,None,:]*axis[None,:,None]).reshape(-1,4)])
    x=np.repeat(m,len(d),0)
    q=(orig[:,None]-d[None]).reshape(-1,4)
    y=orientate(a,x,q,net,foot)
    p=position(y,a.jp)
    stats=part.count(y).reshape(len(m),len(d),-1)
    ids=[a.idx[t]for t in ['Head','LeftHand','RightHand','LeftArm','RightArm']]
    focus=p[:,ids].reshape(len(m),len(d),-1,3)
    delta=np.linalg.norm(focus-focus[:,0:1],axis=-1)*1.e3
    print('direction vectors',directions.tolist(),'ticks degrees',axis,flush=True)
    for j,r in enumerate(groups):
        print(r,'base',orig[j].round(1),'hits',stats[j,0],flush=True)
        for t in range(len(directions)):
            ids=np.arange(1+t*len(axis),1+(t+1)*len(axis))
            good=stats[j,ids]
            cost=good[:,1]+.25*good[:,0]+np.arange(len(axis))*.28
            best=ids[np.argmin(cost)]
            print(' ',t,'hits',' '.join(str(z)for z in good[:,1]),'all',good[:,0].min(),'best',d[best].round(1),'head and hands',np.rint(delta[j,best,:3]).astype(int),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who',choices=PAIR)
    p.add_argument('--rows',nargs='+',type=int,default=[2850,2914,18901,24823,24890,24898,25416,62113])
    p.add_argument('--source',default='dense0');p.add_argument('--tag',default='raised152')
    p.add_argument('--foot',default='line144');p.add_argument('--trunk',default='field57')
    p.add_argument('--fine',action='store_true')
    set_num_threads(3);torch.set_num_threads(3)
    sweep(p.parse_args())
