"""Refine thumb opposition on the actual fingertip and index surfaces.
Only motion-capture conditioning changes. Authored finger poses remain independent.
"""
from hands import inputs,features,articulate,adjusted,joint_ids
from batched_response import coefficients
from pose_bank import bank
from bend_view import ready
from studio import *
from closest import Surface,evaluate,set_num_threads
from scipy.spatial import cKDTree
import torch,numpy as np,argparse,time

def training(a):
    m,w,l=bank(a,'palm2')
    rows=np.r_[tuple(np.flatnonzero([s.startswith(k)for s in l])for k in ('test/holdout/','secondary/capture/'))]
    raw=np.concatenate([a.load_capture(k)[0]for k in [True,False]])
    assert len(raw)==len(rows)
    return m[rows].astype(float),w[rows],raw,rows

def geometry(a,side):
    digits=joint_ids(a,side)
    raw=a.first
    dominant=a.J[raw][np.arange(len(raw)),a.W[raw].argmax(1)]
    rel=1000.*(a.p-a.head(side+'Hand'))*[1 if side=='Left'else -1,1,1]
    index=np.isin(dominant,digits[0])
    thumb=np.isin(dominant,digits[4])&(rel[:,0]>89.)
    tip=np.flatnonzero(thumb)
    ix=np.flatnonzero(index)
    lut=np.full(len(raw),-1);lut[ix]=np.arange(len(ix))
    f=lut[a.f]
    f=f[(f>=0).all(1)]
    surface=Surface(a.p[ix],f)
    return tip,ix,surface

def surface_points(a,ids,M,w,step=24):
    skin=Skin(a,ids,normals=False)
    values=[]
    for i in range(0,len(M),step):
        j=slice(i,i+step)
        values.append(1000.*to_np(skin.evaluate(M[j],w[j],False)[0]))
    return np.concatenate(values)

class Track:
    def __init__(self,a,side,tag,M,w,raw,rows):
        self.a=a;self.side=side
        self.tip,ix,self.mesh=geometry(a,side)
        B=np.array(a.profile['Thumb'])
        motion=inputs(a,raw,side)
        self.all=features(motion)
        current=inputs(a,M,side)
        assert np.max(np.abs(self.all@B-current[:,4].reshape(-1,9)))<.00008
        table=json.loads((W/'metrics'/f'{a.who}-{tag}-{side}-palms.json').read_text())
        critical=np.flatnonzero(np.isin(rows,[int(v)for v,d in table.items()if 'Index-Thumb' in d['groups']]))
        # Nearby grips in pose space serve as a guard against new contacts.
        J=current[:,[0,4]].reshape(len(rows),-1)
        near=cKDTree(J).query(J[critical],k=16)[1].ravel()
        cand=np.unique(np.r_[critical,near])
        unique=np.unique(J[cand].round(4),axis=0,return_index=True)[1]
        use=np.unique(np.r_[critical,cand[unique]])
        self.M=a.canonical(M[use],side+'Hand')
        self.inputs=current[use];self.X=self.all[use];self.rows=rows[use]
        self.index=surface_points(a,ix,self.M,w[use])
        print(a.who,side,'samples',len(use),'active',len(critical),'vertices',len(self.tip),len(ix),flush=True)
    def lift(self,u,which,ids):
        rotation=self.inputs[which].copy()
        rotation[:,4]=u.reshape(-1,3,3)
        m=articulate(self.a,self.M[which].copy(),self.side,rotation)
        return surface_points(self.a,ids,m,coefficients(self.a,m))
    def inspect(self,B,near=2.,limit=7):
        u=self.X@B
        v=self.lift(u,np.arange(len(u)),self.tip)
        d=evaluate(self.index,self.mesh.f,self.mesh.nodes,v)
        dist=d[:,:,0]
        # The cut at the base of the index is open. Only measure on its
        # finger surface and ignore distant signed distances at that rim.
        dist[dist< -12]=100.
        ix=np.where(np.min(dist,1)<near)[0]
        minimum=np.min(dist,1)
        print(self.side,round(minimum.min(),3),'negative',int((minimum<.01).sum()),'near',len(ix),
              self.rows[np.argsort(minimum)[:3]],flush=True)
        if not len(ix):return None
        use=[];pts=[]
        for idx in ix:
            sorted_ids=np.argsort(dist[idx]);chosen=[]
            for k in sorted_ids:
                if dist[idx,k]>near:break
                if chosen and np.linalg.norm(v[idx,k]-v[idx,chosen],axis=1).min()<3.3:continue
                chosen.append(k)
                if len(chosen)>=limit:break
            use.extend([idx]*len(chosen));pts.extend(chosen)
        use=np.array(use);pts=np.array(pts)
        irow,k=np.unique(use,return_inverse=True)
        cols,j=np.unique(pts,return_inverse=True)
        delta=np.eye(9)*.00024
        g=np.empty((len(use),9))
        for r in range(9):
            vert=self.lift(u[irow]+delta[r],irow,self.tip[cols])[k,j]
            g[:,r]=np.sum((vert-v[use,pts])*d[use,pts,1:],1)/delta[r,r]
        A=(self.X[use,:,None]*g[:,None,:]).reshape(len(use),-1)
        return A,dist[use,pts].copy()

def solution(tracks,prior,opt):
    X=np.concatenate([s.all for s in tracks])
    cov=(X.T@X)/len(X)+np.eye(X.shape[1])*opt.ridge
    H=np.kron(cov,np.diag([1.,1.,1.,.94,.94,.94,.96,.96,.96]))
    inv=np.linalg.inv(H)
    B=prior.copy()
    for i in range(opt.iters+1):
        active=[x for x in (s.inspect(B,limit=1 if i<2 else 4)for s in tracks) if x is not None]
        if not active:break
        A,d=(np.concatenate(x)for x in zip(*active))
        if i==opt.iters or d.min()>=opt.margin*.91:break
        b=opt.margin-d+A@(B-prior).ravel()
        # Hildreth dual coordinate descent. Re-solve from the neutral
        # motion rule each time to prevent accumulated artist-pose drift.
        L=inv@A.T
        relax=max(12.,2600.*.20**i)
        scale=(A*L.T).sum(1).clip(1.e-6)+relax
        Q=L/scale
        x=np.zeros(A.shape[1]);z=np.zeros(len(A))
        for k in range(400):
            last=x.copy()
            for t in range(len(A)):
                step=max(-z[t],b[t]-A[t]@x-relax*z[t]/scale[t])
                if step:x+=step*Q[:,t];z[t]+=step
            if np.linalg.norm(x-last)<.000001:break
        err=b-A@x
        goal=prior+x.reshape(prior.shape)
        shift=X@(goal-prior)
        ang=np.linalg.norm(shift.reshape(-1,3,3),axis=-1)*114.59
        print('iterations',k,'error',round(err.max(),3),'degrees',np.round(np.percentile(ang,[50,95,100]),3),'coeff',round(abs(x).max(),4),flush=True)
        if ang.max()>35 or abs(x).max()>.60:raise ValueError('outside range')
        B+=np.minimum(1.,.030/max(.001,np.max(np.abs(X@(goal-B)))))*(goal-B)
    return B

def run(opt):
    set_num_threads(5);torch.set_num_threads(3)
    out=W/'work'/opt.label
    out.mkdir(exist_ok=True,parents=True)
    for who in opt.who:
        a=ready(who,opt.tag)
        data=training(a)
        tracks=[Track(a,s,opt.tag,*data)for s in SIDES]
        B=solution(tracks,np.array(a.profile['Thumb']),opt)
        np.save(out/(who+'-thumb.npy'),B)
        del tracks,data,a

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('label')
    p.add_argument('--ridge',type=float,default=.0032)
    p.add_argument('--margin',type=float,default=.48)
    p.add_argument('--iters',type=int,default=6)
    p.add_argument('--who',nargs='+',default=PAIR)
    run(p.parse_args())
