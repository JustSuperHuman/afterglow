"""Distribute stretched skin and cloth over adjacent loops at fixed curvature.

Motion of points along the surface is cheaper than motion through it. Optimize
the rig's signed controls, never a collection of unrelated frame offsets.
This pass operates on the source topology, before packing the GLBs.
"""
from elastic import *
from fit import Solver,Linear,dot,indices,apply_patch
from tailor import reduce_patch
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

def frames(p,w,labels,movie,opt):
    X=w[:,p.cols]
    work=np.flatnonzero([s.startswith(movie+'/')for s in labels])
    anchors=work[::60]
    rows=work[::4]
    select=diverse(X[rows],opt.samples)
    free=diverse(X,opt.free)
    return np.unique(np.r_[anchors,rows[select],free])

def danger(a,p,rows):
    body=Skin(a,p.ix,normals=False)
    l,r=indices(p.edges.T)
    i,j,k=indices(p.faces.T)
    pos=tensor(p.p)
    base=torch.linalg.cross(pos[j]-pos[i],pos[k]-pos[i]).norm(dim=-1)
    d=tensor(p.rest)
    bad=torch.zeros(len(l),device=DEFAULT_DEVICE,dtype=torch.bool)
    fold=torch.zeros(len(i),device=DEFAULT_DEVICE,dtype=torch.bool)
    for h in range(0,len(rows),14):
        sel=rows[h:h+14]
        q=body.evaluate(a.m[sel],a.coefs[sel],False)[0]*1000.
        length=(q[:,l]-q[:,r]).norm(dim=-1)
        ar=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i]).norm(dim=-1)
        bad=bad | (((length>1.685*d)|(length<.428*d)).any(0)&(d>1.14))
        fold=fold | ((ar<.204*base).any(0)&(base>1.58))
    return np.unique(np.r_[p.edges[to_np(bad)].ravel(),p.faces[to_np(fold)].ravel()])

def trim(a,p,sel,strength):
    sites=danger(a,p,sel)
    sites=sites[p.mask[sites]>.135]
    if not len(sites):return False
    i,j=p.edges.T
    D=sparse.csr_matrix((p.rest,(i,j)),shape=(p.n,p.n))
    r={'Pelvis':66.,'Knee':59.,'Elbow':49.,'Shoulder':59.,'Ankle':24.,'Digits':13.}.get(p.group,38.)*strength
    near=dijkstra(D+D.T,indices=sites,min_only=True,limit=r+1.)
    p.mask*=step((r-near)/(r*.67))
    reduce_patch(p,p.mask>.00001)
    print(a.who,p.id,'sites',len(sites),'patch',p.n,'selection',len(sel),flush=True)
    return True

def normals(q,i,j,k):
    cross=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
    acc=torch.zeros_like(q)
    for u in i,j,k:acc.index_add_(1,u,cross)
    return unit(acc),cross

class Stretch(Solver):
    def __init__(self,a,p,sel,opt,labels):
        super().__init__(a,p,sel)
        self.opt=opt
        self.setup_precondition()
        self.mask=tensor(p.mask[None,:,None])
        self.wt=tensor([1. if labels[j].startswith(opt.movie+'/') else opt.ambient for j in sel])[:,None]
        self.axis,cross=normals(self.q0,self.i,self.j,self.h)
        self.sm=unit(self.axis[:,self.i]+self.axis[:,self.j]+self.axis[:,self.h])
        self.area=cross.norm(dim=-1)
        self.base=unit(cross)
        self.local=(self.q0[:,self.l]-self.q0[:,self.r]).norm(dim=-1)*self.recip
        self.flat=(self.area/self.face_area)
        self.met=opt.scale
        if p.group=='Wrist':self.met*=1.4
        if p.group=='Digits':self.met*=2.8
        self.C=self.F.T@self.F+torch.eye(self.k,device=DEFAULT_DEVICE)*.44
        self.E=tensor(a.coefs[:,p.cols])
        self.C=(self.E.T@self.E)/len(self.E)
        # Locally deficient material/UV area needs an escape route. Do not
        # smooth broad, naturally compressed soft tissue to a flat disk.
        self.act=tensor(p.mask)
        self.chord=(self.act[self.l]+self.act[self.r])*.5*self.lenwt
        self.volume=self.fwt*((self.act[self.i]+self.act[self.j]+self.act[self.h])/3.)
        vulnerable=((self.local<.43)|(self.local>1.66)).float()
        self.act_edge=(.47+.53*vulnerable)*self.chord[None,:]
    def energy(self,q,d):
        vec=q[:,self.l]-q[:,self.r]
        ratio=vec.norm(dim=-1)*self.recip
        low=(.512-ratio).relu()
        high=(ratio-self.opt.high).relu()
        penalty=high.square()+1.28*low.square()
        # Strong barrier only for outlier strains.
        penalty+=4.*(ratio-1.86).relu().square()+6.*(.34-ratio).relu().square()
        penalty+=.033*(ratio-self.local).square()
        p={'length':((penalty*self.act_edge)*self.wt).sum()}
        i,j,k=self.i,self.j,self.h
        cross=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
        A=cross.norm(dim=-1).clamp_min(.0001)
        cs=dot(cross,self.base)/A
        proj=dot(cross,self.sm)/self.face_area
        raw=A/self.face_area
        # Follow the original tangent plane while keeping the local area
        # away from zero and allowing a compressed crease to unfold.
        ar=1.54*(.26-proj).relu().square()+.19*(raw-2.19).relu().square()
        ar+=.032*(1.-cs)+.55*(.832-cs).relu().square()
        p['area']=((ar*self.volume)*self.wt).sum()
        moved=q-self.q0
        disp=moved.square().sum(-1)
        dN=dot(moved,self.axis)
        pos=.00091*disp+.0109*dN.square()+.022*(dN.abs()-.85).relu().square()+.009*(disp-16.).relu()
        p['anatomy']=self.met*(pos*self.wt).sum()
        lap=self.laplacian(moved)
        p['flow']=self.met*.035*(lap.square().sum(-1)*self.wt).sum()
        slopes=(moved[:,self.l]-moved[:,self.r]).square().sum(-1)*self.recip
        p['smooth']=self.met*.0023*(slopes*self.wt).sum()
        p['basis']=.0019*d.square().sum()+.0046*(d.flatten(1)*(self.C@d.flatten(1))).sum()
        return p
    def fit(self):
        def cost():
            d=self.delta()
            q=self.predict(d)
            return self.energy(q,d)
        optim=torch.optim.LBFGS([self.params],lr=1.,max_iter=self.opt.iters,line_search_fn='strong_wolfe',history_size=11,tolerance_change=2.e-5)
        def stepper():
            optim.zero_grad(set_to_none=True)
            val=sum(cost().values())
            val.backward()
            return val
        def show(label):
            vals=cost()
            print(label,{k:round(float(v),3)for k,v in vals.items()},flush=True)
        with torch.no_grad():show('start')
        optim.step(stepper)
        with torch.no_grad():
            show('end')
            d=self.delta()
            dx=self.predict(d)-self.q0
            assert torch.isfinite(dx).all()
            print('travel',float(dx.norm(dim=-1).max()),'normal',float(dot(dx,self.axis).abs().max()),flush=True)
            return to_np(d)

def run(opt):
    torch.set_num_threads(4);set_num_threads(8)
    for who in ([opt.who] if opt.who else PAIR):
        a,folder=start(who,opt.src,opt.dest)
        a.m,a.coefs,labels=bank(a,opt.movie)
        t=time.monotonic()
        for group in opt.groups:
            for side in ([''] if group=='Pelvis'else opt.sides):
                p=Patch(a,group,side)
                sel=frames(p,a.coefs,labels,opt.movie,opt)
                if not trim(a,p,sel,opt.radius):continue
                s=Stretch(a,p,sel,opt,labels)
                d=s.fit()
                del s
                sel=np.unique(np.r_[sel,diverse(a.coefs[:,p.cols],93)])
                dn=normal(a,p.ix,p.faces,a.m[sel],a.coefs[sel],a.coefs[sel][:,p.cols],d)
                file=folder/(opt.dest+'-'+p.id+'.npz')
                np.savez(file,ix=p.ix,rawIndex=a.first[p.ix],names=p.names,p=d*.001,n=dn)
                apply_patch(a,file)
                torch.cuda.empty_cache()
                print('elapsed',round(time.monotonic()-t,3),flush=True)
        del a
if __name__=='__main__':
    ag=argparse.ArgumentParser()
    ag.add_argument('src')
    ag.add_argument('dest')
    ag.add_argument('--groups',nargs='+',default=['Elbow','Knee','Shoulder','Pelvis','Ankle'])
    ag.add_argument('--movie',default='palm2')
    ag.add_argument('--sides',nargs='+',default=SIDES)
    ag.add_argument('--who',choices=PAIR)
    ag.add_argument('--scale',type=float,default=1.)
    ag.add_argument('--radius',type=float,default=1.)
    ag.add_argument('--high',type=float,default=1.516)
    ag.add_argument('--ambient',type=float,default=.26)
    ag.add_argument('--samples',type=int,default=24)
    ag.add_argument('--free',type=int,default=22)
    ag.add_argument('--iters',type=int,default=64)
    run(ag.parse_args())
