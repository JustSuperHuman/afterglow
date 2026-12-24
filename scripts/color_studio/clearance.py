"""Constrained return toward a clean shape over the smallest possible patches.

Given a penetrating segment and face, choose a strict separating plane on
the previously clean skin, then solve all the resulting inequalities together.
Each field is a continuous material-space blend, independent of motion.
"""
from studio import *
sys.path.insert(0,str(W/'tools'))
import clarabel
from scipy import sparse
from scipy.spatial import cKDTree
from pose_bank import bank
from surface_test import region
from barrier import record
from collision import Surface,set_num_threads
from domain import Patch
from touch_up import start
import torch,argparse,time

def tests(a,p,m,w,ids,ref=None):
    use=Skin(a,ids,normals=False)
    q=np.empty((len(m),len(ids),3),'f')
    for j in range(0,len(m),48):
        ix=slice(j,j+48)
        q[ix]=to_np(use.evaluate(m[ix],w[ix],False)[0])*1000.
    del use
    return q

def scan(q,surf,rows):
    strikes=[];counts=[];iv=[]
    for i in range(0,len(rows),96):
        run=rows[i:i+96]
        hits,indices=record(q[run],surf.edges,surf.f,surf.nodes,1700)
        sel,v=np.where(np.arange(1700)<hits[:,None])
        if not len(sel):continue
        e,f=indices[sel,v].T
        strikes.append(run[sel])
        iv.append(np.c_[surf.edges[e],surf.f[f]])
        counts.extend(hits[hits>0])
    if not len(strikes):return np.empty(0,int),np.empty((0,5),int)
    return np.concatenate(strikes),np.concatenate(iv).astype(int)

def separating(q,ids,row):
    # Axes of separation for a line segment and triangle, including
    # coplanar pairs. Choose the greatest signed gap in the clean pose.
    pts=q[row[:,None],ids].astype(float)
    a,b,x,y,z=pts.transpose(1,0,2)
    tri=np.stack([y-x,z-y,x-z],axis=1)
    normal=np.cross(y-x,z-x)[:,None]
    axis=np.cross(tri,(b-a)[:,None])
    edge=np.cross(normal,tri)
    vertex=(pts[:,:2,None]-pts[:,None,2:]).reshape(len(pts),6,3)
    options=norm(np.concatenate((normal,axis,edge,vertex),axis=1))
    proj=pts@options.transpose(0,2,1)
    plus=proj[:,2:].min(1)-proj[:,:2].max(1)
    minus=proj[:,:2].min(1)-proj[:,2:].max(1)
    gap=np.maximum(plus,minus)
    k=np.argmax(gap,axis=1);l=np.arange(len(k))
    sign=np.where(plus[l,k]>=minus[l,k],1.,-1.)
    return options[l,k]*sign[:,None],gap[l,k]

class Limits:
    def __init__(self,actor,ids,surf,scale):
        n=len(ids)
        l,r=surf.edges.T
        d=np.linalg.norm(actor.p[ids[l]]-actor.p[ids[r]],axis=1)*1000.
        val=1./d.clip(.8,14.)
        G=sparse.csr_matrix((val,(l,r)),shape=(n,n));G=G+G.T
        sums=G.sum(1).A1
        B=sparse.diags(sums)-G
        A=sparse.diags(1./sums.clip(1.e-6))@B
        # The cost favours broad, shallow transitions around the few points
        # needing protection. Planar detail is untouched outside the patches.
        self.H=sparse.triu(sparse.eye(n)+scale*(16.*B+234.*A.T@A)).tocsc()
        self.N=n
        self.entries=[]
        self.load=np.zeros(n)
    def constrain(self,q,goal,ids,row,keep):
        axis,gap=separating(goal,ids,row)
        ok=gap>.00031
        if not ok.all():print('pairs without clean separation',int((~ok).sum()),flush=True)
        if not ok.any():return 0
        ids,row,axis,gap=ids[ok],row[ok],axis[ok],gap[ok]
        pts=q[row[:,None],ids]
        v=(pts*axis[:,None,:]).sum(2)
        e=((goal[row[:,None],ids]-pts)*axis[:,None,:]).sum(2)
        c=np.minimum(gap*keep,1.08)
        I=np.array([0,0,0,1,1,1]);J=np.array([2,3,4,2,3,4])
        ix=ids[:,I].reshape(-1);jx=ids[:,J].reshape(-1)
        bound=(c[:,None]+v[:,I]-v[:,J]).reshape(-1)
        a,b=-e[:,I].reshape(-1),e[:,J].reshape(-1)
        # If all four corners satisfy a constraint, it cannot be violated
        # by any convex combination in the unit box.
        valid=(np.minimum(0,a)+np.minimum(0,b)<bound)
        A=sparse.csr_matrix((np.c_[a[valid],b[valid]].reshape(-1),
            (np.repeat(np.arange(valid.sum()),2),np.c_[ix[valid],jx[valid]].reshape(-1))),
            shape=(int(valid.sum()),self.N))
        assert ((A@np.ones(self.N))-bound[valid]).min()>-.0005
        self.entries.append((A,bound[valid]))
        return int(valid.sum())
    def solve(self):
        A=sparse.vstack([*(d[0]for d in self.entries),sparse.eye(self.N),-sparse.eye(self.N)],format='csc')
        b=np.concatenate([*(d[1]for d in self.entries),np.zeros(self.N),-np.ones(self.N)])
        cones=[clarabel.NonnegativeConeT(len(b))]
        opt=clarabel.DefaultSettings()
        opt.verbose=False;opt.max_iter=96
        opt.tol_gap_abs=1.e-6;opt.tol_gap_rel=1.e-6;opt.tol_feas=1.e-6
        solver=clarabel.DefaultSolver(self.H,self.load,-A,-b,cones,opt)
        result=solver.solve()
        x=np.array(result.x)
        if not np.isfinite(x).all() or (b-A@x).max()>.003:
            raise ArithmeticError((result.status,(b-A@x).max()))
        x=np.clip(x,0.,1.)
        return np.where(x<.0001,0.,x).astype('f')
def describe(label,rows,labels):
    count={}
    for r in np.unique(rows):
        key=labels[r].rsplit('/',1)[0]
        count[key]=count.get(key,0)+1
    print(label,len(np.unique(rows)),len(rows),count,flush=True)

def optimize(a,b,folder,group,side,m,w,labels,opt):
    p=Patch(a,group,side)
    ids,f=region(a,group,1 if side=='Left'else -1)
    assert np.isin(ids,p.ix).all()
    surf=Surface(a.p[ids],f)
    t=time.monotonic()
    print(a.who,p.id,'poses',len(m),'vertices',len(ids),flush=True)
    original=tests(a,p,m,w,ids)
    test=np.arange(len(m))
    rows,iv=scan(original,surf,test)
    describe('current',rows,labels)
    if not len(rows):return
    safe=tests(b,p,m,w,ids)
    candidates=test if opt.complete else np.where(a.analyze(m,side)[group.lower()]>44.)[0]
    refhits,_=scan(safe,surf,np.unique(np.r_[rows,candidates]))
    describe('prior',refhits,labels)
    valid=np.setdiff1d(test,refhits)
    # A member that already intersected in the reference needs the soft
    # tissue solver. It should not dictate a rollback toward a second defect.
    selection=np.isin(rows,valid)
    hit,iv=rows[selection],iv[selection]
    if not len(hit):return
    mat=Limits(a,ids,surf,opt.scale)
    x=np.zeros(len(ids),'f')
    near=np.unique(hit)
    # Reserve full rescans for envelope changes. Between those, test the
    # small set of active frames to add any neighbouring constraints.
    profile=original.copy()
    for k in range(opt.rounds):
        if not len(hit):break
        add=mat.constrain(original,safe,iv,hit,opt.keep)
        if not add:break
        x=mat.solve()
        print('step',k,'limits',add,'affected',int((x>.01).sum()),'above half',int((x>.5).sum()),'peak',round(float(x.max()),3),'s',round(time.monotonic()-t,1),flush=True)
        profile[near]=original[near]+(safe[near]-original[near])*x[None,:,None]
        hit,iv=scan(profile,surf,near)
        if not len(hit):
            for i in range(0,len(m),80):
                sl=slice(i,i+80)
                profile[sl]=original[sl]+x[None,:,None]*(safe[sl]-original[sl])
            hit,iv=scan(profile,surf,np.intersect1d(candidates,valid))
            near=np.unique(np.r_[near,hit])
            describe('expanded',hit,labels)
        if k%4==3:describe('pending',hit,labels)
    if not np.any(x):return
    print('residual',len(hit),'sites',round(float(x.sum())),flush=True)
    data=dict(ix=ids,rawIndex=a.first[ids],names=p.names)
    for key,kind in [('p','POSITION'),('n','NORMAL')]:
        idx=np.ix_(p.cols,ids)
        data[key]=(b.morphs(kind)[idx]-a.morphs(kind)[idx])*x[None,:,None]
    data['baseP']=((b.p[ids]-a.p[ids])*x[:,None]).astype('f')
    data['baseN']=((b.N[a.first[ids]]-a.N[a.first[ids]])*x[:,None]).astype('f')
    np.savez(folder/(opt.dest+'-'+p.id+'.npz'),**data)
    np.save(folder/(p.id+'-return.npy'),x)

def run(opt):
    set_num_threads(12);torch.set_num_threads(4)
    for who in ([opt.who]if opt.who else PAIR):
        a,folder=start(who,opt.src,opt.dest)
        from bend_view import ready
        b=ready(who,opt.anchor)
        assert np.array_equal(a.first,b.first) and np.array_equal(a.F,b.F)
        m,w,labels=bank(a,opt.movie)
        for group in opt.groups:
            for side in ([opt.side]if opt.side else SIDES):
                optimize(a,b,folder,group,side,m,w,labels,opt)
        del a,b
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('dest')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--side',choices=SIDES)
    p.add_argument('--groups',nargs='+',default=['Elbow','Knee'])
    p.add_argument('--movie',default='tempo2')
    p.add_argument('--anchor',default='master')
    p.add_argument('--complete',action='store_true')
    p.add_argument('--scale',type=float,default=1.45)
    p.add_argument('--keep',type=float,default=.65)
    p.add_argument('--rounds',type=int,default=18)
    run(p.parse_args())
