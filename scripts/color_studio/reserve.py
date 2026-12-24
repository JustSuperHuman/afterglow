"""Give severe side-bends their own reserve of space using the earlier clean shape.

Use the orientation of the pre-sculpt skin to resolve self-intersecting
edge/face pairs, even when both current triangles point the wrong way.
"""
from touch_up import *
from studio import Skin,unit,to_np,tensor
from fit import indices,dot
from barrier import record
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

class ReferencePlanes:
    def __init__(self,s,p):
        use=(p.mask>.04)
        self.surf=Surface(p.p,p.faces[use[p.faces].all(1)],p.edges[use[p.edges].all(1)])
        self.length=len(p.ix)
        self.index=None
        self.strength=1.2
    @torch.no_grad()
    def find(self,s,q):
        sur=self.surf
        hits,pairs=record(to_np(q.contiguous()),sur.edges,sur.f,sur.nodes,2400)
        row,c=np.where(np.arange(2400)[None,:]<hits[:,None])
        print('  reference',np.count_nonzero(hits),'frames',int(hits.sum()),'cuts',flush=True)
        if not len(row):return 0
        e,f=pairs[row,c].T
        faces=np.c_[sur.edges[e],sur.f[f]]
        ix=indices(faces+self.length*row[:,None])
        A,B,I,J,K=q.reshape(-1,3)[ix].unbind(1)
        M=torch.stack([B-A,I-J,I-K],-1)
        solution,info=torch.linalg.solve_ex(M,(I-A)[...,None])
        t,u,v=solution[...,0].unbind(-1)
        w=torch.stack([t-1.,-t,1.-u-v,u,v],1)
        safe=s.safe.reshape(-1,3)[ix]
        delta=(w[...,None]*safe).sum(1)
        norm_mm=delta.norm(dim=-1)
        keep=(info==0)&torch.isfinite(delta).all(1)&(norm_mm>.004)&(w.abs().amax(1)<1.01)
        margin=(norm_mm*.63).clamp(.06,1.78).minimum(norm_mm*.93)
        entries=ix[keep],w[keep],unit(delta)[keep],margin[keep]
        if self.index is not None:entries=tuple(torch.cat([a,b])for a,b in zip(self.index,entries))
        self.index=entries
        return int(keep.sum())

    def loss(self,q):
        ix,w,d,margin=self.index
        dist=dot((q.reshape(-1,3)[ix]*w[...,None]).sum(1),d)
        return self.strength*(margin-dist).relu().square().sum()

class Reserve(Touch):
    def __init__(self,a,b,p,sel,opt):
        super().__init__(a,p,sel,opt)
        with torch.no_grad():
            self.safe=Skin(b,p.ix,normals=False).evaluate(self.frame,a.coefs[sel],False)[0]*1000
            self.barrier=ReferencePlanes(self,p)
            surf=self.barrier.surf
            hits,pairs=record(to_np(self.q0),surf.edges,surf.f,surf.nodes,2400)
            rows,c=np.where(np.arange(2400)[None,:]<hits[:,None])
            self.focus=None
            if len(rows):
                ix,ct=pairs[rows,c].T
                ids=np.unique(np.c_[surf.edges[ix],surf.f[ct]])
                l,r=p.edges.T
                A=csr_matrix((p.rest,(l,r)),shape=(len(p.ix),len(p.ix)))
                depth=dijkstra(A+A.T,indices=ids,min_only=True,limit=45.)
                self.focus=tensor(step((40.-depth)/34.))[None]
                self.risk=tensor(np.where(hits>0,1.,.059))[:,None]
                self.dlap=self.laplacian(self.safe-self.q0)
                print('near',len(ids),'sites',round(float(self.focus.sum())),flush=True)
        self.opt=opt
    def energy(self,q,change):
        base=super().energy(q,change)
        if self.focus is None:return base
        p=self.parts
        w=self.focus*self.risk
        diff=(q-self.safe).square().sum(-1)
        p['reserve']=self.opt.anchor*(w*diff).sum()
        curve=self.laplacian(q-self.q0)-self.dlap
        p['fair']=.23*(curve.square().sum(-1)*w).sum()
        p['shape']=.0037*change[self.signed].square().sum()
        return sum(p.values())
    def fit(self,iters,rounds):
        self.setup_precondition()
        self.energy(self.q0,self.delta())
        self.report(self.q0,'start')
        def closure():
            opt.zero_grad(set_to_none=True)
            d=self.delta()
            loss=self.energy(self.predict(d),d)
            loss.backward()
            return loss
        for k in range(rounds):
            if not self.barrier.find(self,self.predict(self.delta()).detach()):break
            self.barrier.strength=min(5.,1.65+.33*k)
            opt=torch.optim.LBFGS([self.params],lr=1.,max_iter=iters if not k else max(35,iters//2),history_size=15,line_search_fn='strong_wolfe')
            opt.step(closure)
        with torch.no_grad():
            d=self.delta()
            assert torch.isfinite(d).all()
            q=self.predict(d)
            self.report(q,'end')
            print('max change mm',round(float((q-self.q0).norm(dim=-1).max()),2),flush=True)
            return d,q

def run(opt):
    set_num_threads(11)
    for who in ([opt.who]if opt.who else PAIR):
        a,folder=start(who,opt.src,opt.dest)
        if who==PAIR[1]:
            del a
            continue
        cuts=enrich(a,opt.src)
        _,m,w=motions(a,[opt.movie])
        j=cuts[-1]
        a.m=np.concatenate([a.m[:j],m,a.m[j:]])
        a.coefs=np.concatenate([a.coefs[:j],w,a.coefs[j:]])
        cuts=(*cuts[:2],j+len(m))
        b=Model(who,'master')
        assert len(b.p)==len(a.p)
        init=time.monotonic()
        for side in ([opt.side]if opt.side else SIDES):
            p=Patch(a,'Elbow',side)
            sel=cases(a,p,cuts)
            if not len(sel):continue
            # Extra stabilizers near strong curls. Keep the medial folds.
            extra=np.arange(cuts[1],cuts[2],15)
            sel=np.unique(np.r_[sel,extra])
            p.mask*=step((176.-abs(abs(p.p[:,0])-a.elbow*1000))/19.)
            model=Reserve(a,b,p,sel,opt)
            tmp=folder/'extra';tmp.mkdir(exist_ok=True)
            file=model.save(tmp,opt.iters,opt.rounds)
            apply_patch(a,file)
            shutil.copyfile(file,folder/(opt.dest+'-'+file.name))
            del model
            torch.cuda.empty_cache()
            print(p.id,'elapsed',round(time.monotonic()-init,1),flush=True)
        del a,b
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('dest')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--side',choices=SIDES)
    p.add_argument('--movie',default='tempo2')
    p.add_argument('--anchor',type=float,default=.024)
    p.add_argument('--iters',type=int,default=103)
    p.add_argument('--rounds',type=int,default=13)
    p.add_argument('--stiffness',type=float,default=1.23)
    p.add_argument('--margin',type=float,default=1.40)
    run(p.parse_args())
