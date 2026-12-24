"""Protect compressed material and separate every crossing touched by the fan map."""
from legAstraReachFanFit import *
from clearance import separating,clarabel
from scipy.optimize import minimize
torch.set_num_threads(2)
set_num_threads(2)


def intersect(p,Q):
    mesh=p.surface
    cnt,pairs=record(Q.astype('f'),mesh.edges,mesh.f,mesh.nodes,1400)
    assert np.max(cnt)<1400
    r,j=np.nonzero(np.arange(1400)<cnt[:,None])
    e,t=pairs[r,j].T
    return r,np.column_stack([mesh.edges[e],mesh.f[t]])


def axes(p,ids,iv,opt):
    # Use clean nearby clock samples as the initial separating direction
    # for any pair that already crossed in the supplied source.
    if not len(ids):return np.empty((0,3)),np.empty(0)
    which=np.arange(len(ids))
    axis,gap=separating(p.q,iv,ids)
    window=(p.rows[ids]>=62521)&(p.rows[ids]<=62524)
    hit=(gap<.0001)|(window&(opt.safe>0))
    if hit.any():
        j=which[hit]
        origin=p.rows[ids[j]]
        assert np.all((origin>=62521)&(origin<=62524)),np.unique(origin)
        gap[j]=-1.
        for offset in range(6):
            k=j[gap[j]<.04]
            if not len(k):break
            row=p.rows[ids[k]]
            safe=np.where(row<=62522,62520-offset,62525+offset)
            if opt.safe==2:safe[:]=62520-offset
            if opt.safe==3:safe[:]=62525+offset
            if opt.safe==4:safe[:]=62519-offset
            if safe.min()<62517 or safe.max()>62527:break
            ref=np.searchsorted(p.rows,safe)
            found=p.rows[ref]==safe
            assert found.all()
            orient,d=separating(p.q,iv[k],ref)
            # Express that orientation in the current pelvis frame.
            def basis(i):
                a,b,c,w=p.cams[i].transpose(1,0,2)
                e=norm(np.cross(w,b))
                return np.stack([e,w,norm(np.cross(e,w))],-1)
            V=basis(ids[k])@basis(ref).transpose(0,2,1)
            axis[k]=np.einsum('rij,rj->ri',V,orient)
            gap[k]=d
    return axis,np.minimum(.7*gap.clip(.004),opt.clear)


def diag(v,w):
    return np.einsum('...i,...i->...',v,w)


class Filter:
    def __init__(self,p,opt,prior):
        self.p=p
        self.o=opt
        self.families={}
        self.used=set()
        mask=p.mask
        self.v=prior.copy()*opt.start
        self.active=mask>.004
        self.columns=np.flatnonzero(self.active)
        self.row=np.full(len(mask),-1)
        self.row[self.active]=np.arange(self.active.sum())
        L=sparse.eye(len(mask))-p.step
        L=L[:,self.active].astype(float)
        A=sparse.eye(self.active.sum())+opt.bend*L.T@L
        pin=(mask[self.active]**-1.7)-1.
        B=A+sparse.diags(.07*pin)
        self.H=sparse.kron(B,sparse.eye(3)).tocsc()
        self.b=-(A@prior[0,self.active]).ravel()
        r,iv=intersect(p,p.q[p.use])
        self.add_contacts(p.use[r],iv)
        print('source crossed pairs',len(r),'target norm',round(float(norm1(prior).max()),3),flush=True)

    def constraint(self,name,ids,verts,local,goal):
        if not len(ids):return
        p=self.p
        n=len(verts)
        slot=np.broadcast_to(np.arange(n)[:,None,None],local.shape)
        vi=self.row[verts]
        col=3*vi[:,:,None]+np.arange(3)[None,None,:]
        good=col>=0
        factors=np.einsum('nvi,nvij->nvj',local,p.R[ids[:,None],verts])*p.D[ids,0,None,None]
        A=sparse.csr_matrix((factors[good],(slot[good],col[good])),shape=(n,len(self.b)))
        mask=np.asarray(abs(A).sum(1)).ravel()>.00001
        if not mask.all() and (goal[~mask]>.0002).any():print('unsatisfied fixed',name,np.max(goal[~mask]))
        self.families.setdefault(name,[]).append((A[mask],goal[mask]))

    def add_contacts(self,ids,iv):
        new=[]
        for j,(i,row)in enumerate(zip(ids,iv)):
            key=(int(i),*row.tolist())
            if key not in self.used:
                new.append(j)
                self.used.add(key)
        ids=ids[new]
        iv=iv[new]
        if not len(ids):return
        p=self.p
        dirs,margin=axes(p,ids,iv,self.o)
        I=[0,0,0,1,1,1]
        J=[2,3,4,2,3,4]
        verts=np.stack([iv[:,I],iv[:,J]],axis=2)
        point=p.q[ids[:,None],iv]
        gap=diag(point[:,J]-point[:,I],dirs[:,None])
        required=margin[:,None]-gap
        n=np.broadcast_to(dirs[:,None,None,:],(*verts.shape,3))*np.array([-1.,1.])[None,None,:,None]
        mask=required>-2.*self.o.bound
        self.constraint('contact',np.broadcast_to(ids[:,None],mask.shape)[mask],
                        verts[mask],n[mask],required[mask])
        print('contact planes',len(new),'need',np.percentile(required.max(1),[0,50,90,99,100]).round(3),flush=True)

    def collect(self,Q,N):
        p=self.p
        o=self.o
        ids=p.use
        if self.iteration<=o.persist:self.families.pop('area',None)
        self.families.pop('slope',None)
        if o.slope>0. and self.iteration>=2:self.reduce_crease(Q)
        I,J=p.edges.T
        old=p.q[ids,I[:,None]].transpose(1,0,2)-p.q[ids,J[:,None]].transpose(1,0,2)
        now=Q[:,I]-Q[:,J]
        source=norm1(old)/p.length[None]
        new=norm1(now)/p.length[None]
        near=np.maximum(p.mask[I],p.mask[J])[None]
        allowed=np.minimum(o.edge,source+.060*near)
        a,b=np.nonzero((new<allowed-.002)&(near>.015))
        if len(b):
            active=np.unique(np.column_stack([a,b]),axis=0)
            I0,J0=active.T
            keys=[('edge',int(i),int(j))for i,j in active]
            sel=np.array([key not in self.used for key in keys])
            self.used.update(keys)
            a,b=I0[sel],J0[sel]
            axis=norm(old[a,b])
            n=np.stack([axis,-axis],axis=1)
            amount=allowed[a,b]*p.length[b]-diag(old[a,b],axis)
            self.constraint('edge',ids[a],p.edges[b],n,amount)
        count=len(a)
        add=0
        for j in range(0,len(ids),19):
            sl=slice(j,j+19)
            ix=ids[sl]
            tris=p.faces
            A,B,C=Q[sl][:,tris].transpose(2,0,1,3)
            cr=np.cross(B-A,C-A)
            f=norm(N[sl][:,tris].sum(2))
            area=norm1(cr)
            cos=diag(cr,f)/area.clip(.00001)
            mag=area/p.area[None]
            rat=mag*cos
            mask=np.max(p.mask[tris],axis=1)[None]>.02
            a,b=np.nonzero(mask&((rat<o.area-.002)|(cos<o.cos-.005)))
            if not len(a):continue
            row=ix[a]
            inds=tris[b]
            normal=f[a,b]
            bias=np.maximum(o.area-rat[a,b],(o.cos-cos[a,b])*mag[a,b])
            slope=np.where((rat[a,b]<o.area)[:,None],normal,
                     normal-o.cos*norm(cr[a,b]))
            X,Y,Z=Q[sl][a[:,None],inds].transpose(1,0,2)
            G=np.stack([np.cross(Y-Z,slope),np.cross(Z-X,slope),np.cross(X-Y,slope)],axis=1)
            base=p.q[row[:,None],inds]
            offset=Q[sl][a[:,None],inds]-base
            amount=bias*p.area[b]+diag(G,offset).sum(1)
            mag=norm1(G).max(1).clip(.1)
            self.constraint('area',row,inds,G/mag[:,None,None],amount/mag)
            add+=len(b)
        r,iv=intersect(p,Q)
        self.add_contacts(ids[r],iv)
        print('violations',count,add,'crossings',len(r),flush=True)
        assert len(r)<8000,'abandon unstable trajectory'

    def reduce_crease(self,Q):
        p=self.p
        o=self.o
        use=np.flatnonzero(p.D[p.use,0]>.51)
        use=np.union1d(use[::4],np.flatnonzero(np.isin(p.use,p.where)&(p.D[p.use,0]>.5)))
        ids=p.use[use]
        influence=p.weight**.5
        h=p.hinge
        target0=angle(face_normals(p.q[ids],p.faces)[:,h])
        local=(p.D[ids,0,None]*influence[None,:])
        target=np.deg2rad(np.maximum(o.cap,target0*(1.-.57*local)))
        n=face_normals(Q[use],p.faces)
        cosine=diag(n[:,h[:,0]],n[:,h[:,1]])
        pick=(cosine<np.cos(target))&(local>.25)
        ii,jj=np.where(pick)
        if not len(ii):return
        row=ids[ii]
        ff=p.faces[h[jj]]
        pts=Q[use[ii,None,None],ff]
        x,y,z=pts.transpose(2,0,1,3)
        cr=np.cross(y-x,z-x)
        area=norm1(cr).clip(.00001)
        normals=cr/area[:,:,None]
        c=cosine[ii,jj]
        signal=(normals[:,::-1]-normals*c[:,None,None])/area[:,:,None]
        G=np.stack([np.cross(y-z,signal),np.cross(z-x,signal),np.cross(x-y,signal)],2)
        change=pts-p.q[row[:,None,None],ff]
        shift=diag(G,change).sum((1,2))
        dist=np.maximum(.49,norm1(G).max((1,2)))
        required=(np.cos(target[ii,jj])-c+shift)/dist
        self.constraint('slope',row,ff.reshape(-1,6),G.reshape(-1,6,3)/dist[:,None,None],required)

    def solve(self):
        entries=[d for rows in self.families.values()for d in rows]
        if not entries:return self.v
        A=sparse.vstack([k[0]for k in entries],format='csc')
        b=np.concatenate([k[1]for k in entries]).astype(float)
        if not len(b):return self.v
        # A shared quadratic penalty per row permits the smallest possible
        # residual if two tangent planes conflict. Inspect every residual.
        penalties=dict(edge=self.o.force,area=self.o.force*self.o.signed,contact=self.o.force*self.o.pressure,slope=self.o.slope)
        diag=np.concatenate([np.full(len(v),penalties[name])for name,parts in self.families.items()for _,v in parts])
        if self.o.fast:
            start=time.monotonic()
            x0=self.v[0,self.active].ravel()
            def obj(x):
                v=self.H@x
                excess=np.maximum(b-A@x,0.)
                z=excess*diag
                return ((.5*v+self.b)@x+.5*excess@z,v+self.b-A.T@z)
            result=minimize(obj,x0,method='L-BFGS-B',jac=True,
                    options=dict(maxcor=9,maxiter=self.o.iter,ftol=1.e-10,gtol=1.e-7))
            x=x0+self.o.damp*(result.x-x0)
            print('qp',A.shape,result.nit,'sec',round(time.monotonic()-start,2),
                  'excess',np.percentile((b-A@x).clip(0.),[50,95,99,100]).round(4),
                  'peak',round(float(norm1(x.reshape(-1,3)).max()),2),flush=True)
            assert np.isfinite(x).all()and np.abs(x).max()<35.
            self.v.fill(0.)
            self.v[0,self.active]=x.reshape(-1,3)
            return self.v
        H=sparse.block_diag([self.H,sparse.diags(diag)],format='csc')
        c=np.r_[self.b,np.zeros(len(b))]
        Aaug=sparse.hstack([A,sparse.eye(len(b))],format='csc')
        con=[clarabel.NonnegativeConeT(len(b))]
        settings=clarabel.DefaultSettings()
        settings.max_threads=2
        settings.max_iter=62
        settings.verbose=False
        settings.tol_gap_abs=1.e-6
        settings.tol_gap_rel=1.e-6
        settings.tol_feas=1.e-7
        start=time.monotonic()
        answer=clarabel.DefaultSolver(H,c,-Aaug,-b,con,settings).solve()
        x=np.asarray(answer.x)[:len(self.b)]
        print('qp',A.shape,answer.status,'sec',round(time.monotonic()-start,2),
              'excess',np.percentile((b-A@x).clip(0.),[50,95,99,100]).round(5),flush=True)
        assert np.isfinite(x).all()
        self.v.fill(0.)
        self.v[0,self.active]=x.reshape(-1,3)
        return self.v


def constrained(p,opt):
    base=correct(p,opt)
    if opt.zone:
        x,y,z=p.local.T
        base*=np.maximum(1.-smooth((z-110.)/42.),smooth((x-102.)/43.))[None,:,None]
    obj=Filter(p,opt,base)
    v=obj.v.copy()
    n=shadow(p,v,opt)
    for k in range(opt.rounds):
        obj.iteration=k
        print('round',k,flush=True)
        ids=p.use
        q=p.q[ids].astype(float)+pose(p,v,ids)
        N=norm(p.n[ids]+pose(p,n,ids))
        obj.collect(q,N)
        v=obj.solve().copy()
        n=shadow(p,v,opt)
        if k%2==0:
            r=hits(p,p.q[ids]+pose(p,v,ids))
            print('cuts remaining',int(r.sum()),'rows',p.rows[ids[r>0]][:15],flush=True)
    return v,n


def run(opt):
    for who in opt.who:
        for side in opt.sides:
            p=load(who,side,opt)
            blank=np.zeros((p.D.shape[1],len(p.ix),3))
            score(p,blank,blank,opt,'source')
            v,n=constrained(p,opt)
            result=score(p,v,n,opt,'trial')
            save=path(opt.out,p.who)/f'legAstraReachFan{p.side}.npz'
            np.savez_compressed(save,ix=p.ix,raw=p.raw,v=v,n=n,rows=p.rows[p.use],D=p.D[p.use],source=p.baseline,trial=result)
            if opt.pics:
                panel(p,[('Source',blank,blank),('Ideal',blank,blank),('Constrained',v,n),
                    ('Authored',v,n)],opt)
            del p
            gc.collect()


def options():
    par=parameters()
    par.add_argument('--bend',type=float,default=14.)
    par.add_argument('--force',type=float,default=4000.)
    par.add_argument('--clear',type=float,default=.096)
    par.add_argument('--edge',type=float,default=.362)
    par.add_argument('--area',type=float,default=.152)
    par.add_argument('--cos',type=float,default=.646)
    par.add_argument('--rounds',type=int,default=5)
    par.add_argument('--fast',action='store_true')
    par.add_argument('--start',type=float,default=.42)
    par.add_argument('--damp',type=float,default=.73)
    par.add_argument('--pressure',type=float,default=.96)
    par.add_argument('--iter',type=int,default=140)
    par.add_argument('--safe',type=int,default=1)
    par.add_argument('--zone',action='store_true')
    par.add_argument('--persist',type=int,default=3)
    par.add_argument('--signed',type=float,default=.8)
    par.add_argument('--slope',type=float,default=0.)
    par.add_argument('--cap',type=float,default=25.)
    par.set_defaults(cache='FanExpanded',out='FanQP')
    return par


if __name__=='__main__':run(options().parse_args())
