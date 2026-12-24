"""Multiscale pose-space fit of deformation, soft tissue contact and surface normals."""
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import torch
from scipy import sparse
from domain import Patch
from studio import DEFAULT_DEVICE, W, PAIR, SIDES, tensor, to_np, unit, Model, norm, quat, mul3, dual_skin, position
from rig import prepare,write

warnings.filterwarnings("ignore",message="Sparse CSR tensor support is in beta state.*")
torch.set_num_threads(4)

def soft(x):
    t=x.clamp(0,1)
    return t*t*(3-2*t)

def bell(v,s):return torch.exp(-((v/s)**2))

def dot(a,b):return (a*b).sum(-1)

def indices(a):return torch.as_tensor(np.ascontiguousarray(a,dtype=np.int64),device=DEFAULT_DEVICE)

def sparse_tensor(mat):
    v=mat.tocsr()
    v.sort_indices()
    return torch.sparse_csr_tensor(torch.tensor(v.indptr,device=DEFAULT_DEVICE,dtype=torch.int32),
             torch.tensor(v.indices,device=DEFAULT_DEVICE,dtype=torch.int32),tensor(v.data),size=v.shape,device=DEFAULT_DEVICE,check_invariants=True)

class Multiply(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,m,mt):
        ctx.mt=mt
        return torch.sparse.mm(m,x)
    @staticmethod
    def backward(ctx,grad):
        return torch.sparse.mm(ctx.mt,grad.contiguous()),None,None

class Linear:
    def __init__(self,op):
        self.m=sparse_tensor(op)
        self.mt=sparse_tensor(op.T)
    def __call__(self,x):
        return Multiply.apply(x,self.m,self.mt)


class Solver:
    def __init__(self,a,patch,sel):
        self.a=a;self.patch=patch;self.sel=sel
        group=patch.group
        self.group=group
        self.side=patch.side
        self.n=n=len(patch.p)
        self.k=len(patch.cols)
        self.p=tensor(patch.p)
        self.mask=tensor(patch.mask[None,:,None])
        if group=='Pelvis':
            sign=tensor([1 if 'Left' in n else -1 for n in patch.names])
            self.mask=self.mask*soft((128+self.p[None,:,0]*sign[:,None])/115)[...,None]
        self.l,self.r=indices(patch.edges.T)
        self.rest=tensor(patch.rest)
        self.lenwt=soft((self.rest-.24)/1.85)
        self.recip=1/self.rest.clamp_min(.25)
        self.i,self.j,self.h=indices(patch.faces.T)
        i,j,h=self.i,self.j,self.h
        p=self.p
        cross=torch.linalg.cross(p[j]-p[i],p[h]-p[i])
        self.face_area=cross.norm(dim=-1).clamp_min(1.e-3)
        len2=((p[j]-p[i])**2+(p[h]-p[i])**2+(p[j]-p[h])**2).sum(-1)
        self.fwt=soft((self.face_area-1)/4)*(self.face_area*6/len2.clamp_min(.1)).clamp(0,1)
        self.F=tensor(a.coefs[sel][:,patch.cols])
        self.A=tensor(a.coefs[sel])
        self.bind_normal=tensor(patch.ref)
        self.frame=a.canonical(a.m[sel],patch.bones[1])
        ix=patch.vertices
        idx=indices(a.J[ix]); weights=tensor(a.W[ix]);d=tensor(a.D[ix])
        aff=dual_skin(tensor(self.frame[:,:,:3]),tensor(quat(self.frame[:,:,:3,:3])),idx,weights,d)
        self.rot=aff[...,:3].contiguous()
        self.shift=aff[...,3]*1000
        self.bones=tensor(position(self.frame,a.jp)*1000)
        self.baseB=unit(mul3(self.rot,self.bind_normal))
        self.baseN=unit(self.baseB[:,i]+self.baseB[:,j]+self.baseB[:,h])
        self.edge_weights=patch.smooth_operator()
        self.lap=Linear(sparse.eye(n)-self.edge_weights)
        self.lap0=mul3(self.rot,self.laplacian(p[None]))
        self.x0=self.combined('POSITION')*1000+p
        self.q0=mul3(self.rot,self.x0)+self.shift
        self.goal=self.q0
        self.hinge=None
        self.local_weight=self.mask[0,:,0]*0.+1.
        if group in ('Knee','Elbow'):
            self.set_hinge()
        self.anchors={'Shoulder':.0017,'Elbow':.00088,'Knee':.00095,'Hip':.00046,
                      'Wrist':.0025,'Ankle':.00195,'Waist':.00092,'Digits':.0058,'Toes':.0041,'Pelvis':.00059}
        self.goalscale=self.anchors[group]
        self.parts={}
        self.barrier=None
        self.weighted_deltas=None
        self.signed=indices([i for i,k in enumerate(patch.names) if k.startswith('Response')])
        from sections import Fullness
        self.sections=Fullness(self) if group in ('Elbow','Knee','Shoulder','Pelvis','Wrist','Ankle') else None

    def combined(self,kind):
        data=tensor(self.a.morphs(kind)[:,self.patch.ix])
        return (self.A@data.reshape(len(data),-1)).view(len(self.sel),self.n,3)

    def laplacian(self,v):
        return self.lap(v.transpose(0,1).reshape(self.n,-1)).view(self.n,-1,3).transpose(0,1)

    def set_hinge(self):
        knee=self.group=='Knee'
        _,start,mid,end=(self.a.idx[k] for k in self.patch.bones)
        A,B,C=(self.bones[:,k:k+1] for k in (start,mid,end))
        a,b=unit(A-B),unit(C-B)
        inward=unit(a+b)
        sep=unit(a-b)
        hinge=unit(torch.linalg.cross(sep,inward))
        angle=torch.acos((-dot(a,b)).clamp(-1,1))*180/np.pi
        actual=(self.p-tensor(self.a.jp[mid]*1000))@tensor(norm(self.a.jp[start]-self.a.jp[mid]))
        # Positive axial distance on the proximal side. Both contact surfaces may slide.
        d=actual[None]
        guide=self.q0
        if self.k:
            # The previous compensating sculpt pushed the two muscle bellies
            # apart by up to 85 mm. Recover the contact on the adjusted limb.
            keys=self.a.morphs('POSITION')[self.patch.cols][:,self.patch.ix]
            offset=(self.F@tensor(keys*1000).reshape(self.k,-1)).reshape(len(self.sel),self.n,3)
            guide=self.q0 - mul3(self.rot,offset)*(.64 if not knee else .75)
        q=guide-B
        r=dot(q,inward)
        side=dot(q,hinge)
        # The patella or the olecranon rides the extensor side. A shallow groove
        # separates it from the adjacent condyles. Both taper into the existing sculpt.
        load=soft((angle-10)/(76 if knee else 80))
        bellcurve=bell(d-(6 if knee else 0),39 if knee else 26)*bell(side,33 if knee else 22)
        bone=bellcurve*soft((-r-6)/24)*load
        contour=bone*(7.5 if knee else 4.7)
        # Counter the compressed soft tissue by swelling the sides of the muscle
        # belly. Keep both ends anchored, especially around the patellar tendon.
        span=bell(d-(117 if knee else 129),76 if knee else 65)
        outward=unit(q-a*dot(q,a)[...,None])
        target=span*soft((d-18)/46)*load*(3.8 if knee else 7.4)
        target*=.52+.48*soft((dot(outward,inward)+.4)/1.25)
        lateral=hinge*torch.tanh(side[...,None]/21)
        width=bell(d+(13 if knee else 0),110 if knee else 86)*soft((r+14)/36)*soft((side.abs()-11)/25)*load
        self.goal=guide-contour[...,None]*inward+target[...,None]*outward+lateral*width[...,None]*4.65
        self.bony=bone
        self.goalN=unit(self.baseB-inward*bone[...,None]*.7)
        pressure=soft((angle-27)/48)*soft((r+8)/24)*soft((d.abs())/5)
        pressure*=self.mask[:,:,0]*soft(((315 if knee else 249)-d.abs())/29)
        limit=torch.tanh(d.abs()/8)*(1.38+1.35*bell(d,44)
                     +(.98 if self.a.who=='mr-color' else .35)*soft((angle-94)/40)*bell(d,190))
        # The two muscle bellies have different profiles. Their meeting
        # surface bows towards the lower limb near peak biceps / hamstrings.
        crest=bell(r-(139 if knee else 114),69 if knee else 53)*bell(side,76 if knee else 53)
        notch=bell(r-(68 if knee else 57),27 if knee else 24)
        contact=(notch*(1.6 if knee else 2.2)-crest*(4.5 if knee else 5.6))*load
        self.hinge=(B,sep,d.sign(),limit,pressure,contact)
            
    def setup_precondition(self):
        # Whiten simultaneous drivers and use two smooth cages plus a vertex residual.
        gram=self.F.T@self.F
        val,vec=torch.linalg.eigh(gram)
        self.whiten=(vec*torch.rsqrt(val.clamp_min(0)+.48)[None,:])@vec.T
        short=self.group in ('Wrist','Ankle','Toes')
        a=self.patch.cage(5 if self.group=='Digits' else 12 if short else 18)
        b=self.patch.cage(15 if self.group=='Digits' else 35 if short else 51)
        matrix=sparse.hstack([sparse.eye(self.n),a*1.55,b*2.9])
        self.mapping=Linear(matrix)
        self.params=torch.zeros((matrix.shape[1],self.k*3),device=DEFAULT_DEVICE,requires_grad=True)
    
    def delta(self):
        shaped=self.mapping(self.params).reshape(self.n,self.k,3).transpose(0,1).contiguous()
        return (self.whiten@shaped.view(self.k,-1)).view(self.k,self.n,3)*self.mask

    def predict(self,change):
        dx=(self.F@change.view(self.k,-1)).view(len(self.sel),self.n,3)
        return self.q0+mul3(self.rot,dx)

    def energy(self,q,change):
        # Errors in normals are measured against the moving tangent plane. Treat
        # degenerate triangles and UV slivers separately from healthy skin.
        ratio=(q[:,self.l]-q[:,self.r]).norm(dim=-1)*self.recip
        stretch=(ratio-1.21).relu().square() + 1.4*(ratio-1.68).relu().square()
        squash=(.77-ratio).relu().square()+1.2*(.42-ratio).relu().square()
        parts={'metric':((stretch+.81*squash+.022*(ratio-1).square())*self.lenwt).sum()}
        b=q[:,self.i]
        cross=torch.linalg.cross(q[:,self.j]-b,q[:,self.h]-b)
        area=cross.norm(dim=-1)/self.face_area
        signed=dot(cross,self.baseN)/self.face_area
        compress=.24*(.58-area).relu().square()
        flip=.94*(.32-signed).relu().square()
        parts['fold']=((flip+compress)*self.fwt).sum()
        parts['smooth']=(self.laplacian(q)-self.lap0).square().sum()*(.45 if self.hinge is not None else .135)
        diff=q-self.goal
        anchor=diff.square().sum(-1)
        if self.hinge is not None:
            B,sep,d,limit,wt,contact=self.hinge
            gap=(dot(q-B,sep)-contact)*d
            parts['contact']=((limit-gap).relu().square()*wt).sum()*.52
            anchor+=dot(diff,self.goalN).square()*(.5+6.6*self.bony)
        parts['shape']=(anchor*self.local_weight).sum()*self.goalscale
        parts['prior']=.00024*change.square().sum()
        if self.group=='Digits':
            parts['prior']=.006*change.square().sum()
        if self.group in ('Shoulder','Pelvis','Toes','Waist','Wrist','Ankle'):
            parts['prior']=parts['prior']+.0029*change[self.signed].square().sum()
        if self.hinge is not None:
            parts['prior']=parts['prior']+.006*change[self.signed].square().sum()
        if self.barrier is not None and self.barrier.index is not None:
            parts['separate']=self.barrier.loss(q)
        if self.sections is not None:parts['section']=self.sections.loss(q)
        self.parts=parts
        return sum(parts.values())

    @torch.no_grad()
    def report(self,q,stage):
        ratio=(q[:,self.l]-q[:,self.r]).norm(dim=-1)*self.recip
        valid=(self.rest>1.5)&(self.mask[0,self.l,0]>.50)
        ratio=ratio[:,valid]
        parts={k:round(float(v),1) for k,v in self.parts.items()}
        print(self.a.who,self.patch.id,stage,'n',self.n,'poses',len(q),'peak %.2f'%float(ratio.max()),
              'over',int((ratio>2).sum()),'pinch',int((ratio<.35).sum()),parts,flush=True)

    def fit(self,iters=92,rounds=0):
        self.setup_precondition()
        opt=torch.optim.LBFGS([self.params],lr=1.,max_iter=iters,history_size=14, line_search_fn='strong_wolfe',
                              tolerance_grad=1.e-6,tolerance_change=1.e-8)
        self.energy(self.q0,self.delta())
        self.report(self.q0,'initial')
        def closure():
            opt.zero_grad(set_to_none=True)
            d=self.delta()
            q=self.predict(d)
            loss=self.energy(q,d)
            loss.backward()
            return loss
        opt.step(closure)
        if rounds:
            from barrier import Barrier
            self.barrier=Barrier(self)
            for k in range(rounds):
                if not self.barrier.find(self,self.predict(self.delta()).detach()):break
                opt=torch.optim.LBFGS([self.params],lr=1.,max_iter=72,history_size=12,
                                      line_search_fn='strong_wolfe',tolerance_change=1.e-7)
                opt.step(closure)
        with torch.no_grad():
            result=self.delta()
            if not torch.isfinite(result).all():raise ValueError('Invalid solution')
            q=self.predict(result)
            self.report(q,'fitted')
            print('change mm',to_np(result.norm(dim=-1).amax(1)).round(1),flush=True)
            return result,q
            
    def fit_normals(self,q):
        # Recompute the posed geometric normals, preserving the original custom
        # shading in neutral. Solve in the bind frame after inverting local skin maps.
        i,j,k=self.i,self.j,self.h
        cross=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
        acc=torch.zeros_like(q)
        for v in (i,j,k):acc.index_add_(1,v,cross)
        goal=unit(acc)
        bind=tensor(self.patch.ref)
        init=self.combined('NORMAL')+bind
        F=self.F
        ft=torch.linalg.solve(F.T@F+torch.eye(self.k,device=DEFAULT_DEVICE)*.22,F.T)
        # Inverse solve with damping near singular linear skinning.
        At=self.rot.transpose(-1,-2)
        A=At@self.rot+torch.eye(3,device=DEFAULT_DEVICE)*.009
        inv=torch.linalg.inv(A)@At
        desired=unit(mul3(inv,goal))
        dn=(ft@(desired-init).reshape(len(q),-1)).view(self.k,self.n,3)
        return dn*self.mask

    def save(self,path,iters,rounds=0):
        result,q=self.fit(iters,rounds)
        normal=self.fit_normals(q)
        dst=path/(self.patch.id+'.npz')
        np.savez(dst,ix=self.patch.ix,names=self.patch.names,p=to_np(result)*.001,n=to_np(normal))
        return dst


def apply_patch(a,dst):
    d=np.load(dst)
    if 'rawIndex' in d:assert np.array_equal(a.first[d['ix']],d['rawIndex']),dst
    if 'descriptors' in d:
        import json
        rows=[r for r in json.loads(str(d['descriptors'])) if r['shape'] not in a.names]
        if rows:
            for kind in ('POSITION','NORMAL'):
                a.deltas[kind]=np.pad(a.morphs(kind),((0,len(rows)),(0,0),(0,0)))
            a.features.extend(rows)
            a.names.extend([r['shape'] for r in rows])
            a.mesh['weights'].extend([0.]*len(rows))
            a.extras['afterglow_pose_response']=json.dumps(a.features,separators=(',',':'))
    idx=[a.names.index(n) for n in d['names']]
    selection=np.ix_(idx,d['ix'])
    a.morphs('POSITION')[selection]+=d['p']
    a.morphs('NORMAL')[selection]+=d['n']
    if 'baseP' in d:
        # An authored rest sculpt is expressed once per welded vertex. Apply
        # the identical residual at every copy across UV and material seams.
        lut=np.full(len(a.p),-1)
        lut[d['ix']]=np.arange(len(d['ix']))
        index=lut[a.welded]
        keep=index>=0
        a.P[keep]+=d['baseP'][index[keep]]
        a.N[keep]=norm(a.N[keep]+d['baseN'][index[keep]])
        a.p=a.P[a.first]
        a.length=np.linalg.norm(a.p[a.edges[:,0]]-a.p[a.edges[:,1]],axis=1)

def pathof(tag,a):
    return W/'work'/tag/a.who

def fit_one(who,tag,groups,sel=None,iters=94,limit=50,export=False,contacts=0,reuse=None):
    t=time.monotonic()
    a=prepare(who)
    for source in (reuse or []):
        for file in sorted(pathof(source,a).glob('*.npz')):apply_patch(a,file)
    folder=pathof(tag,a)
    folder.mkdir(exist_ok=True,parents=True)
    for group in groups:
        for side in (('',) if group in ('Waist','Pelvis') else (sel or SIDES)):
            patch=Patch(a,group,side)
            chosen=patch.selection(a,limit=limit)
            solver=Solver(a,patch,chosen)
            dst=solver.save(folder,iters,contacts)
            apply_patch(a,dst)
            print('seconds',round(time.monotonic()-t,1),'peak GB',round(torch.cuda.max_memory_allocated()/1.e9,2),flush=True)
            del solver
            torch.cuda.empty_cache()
    if export:write(a,tag)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--side',choices=SIDES)
    p.add_argument('--groups',nargs='+',default=['Elbow','Knee','Waist','Shoulder','Pelvis','Wrist','Digits','Ankle','Toes'])
    p.add_argument('--steps',type=int,default=94)
    p.add_argument('--poses',type=int,default=50)
    p.add_argument('--export',action='store_true')
    p.add_argument('--contacts',type=int,default=0)
    p.add_argument('--reuse',nargs='+')
    args=p.parse_args()
    for who in ((args.who,) if args.who else PAIR):
        fit_one(who,args.tag,args.groups,((args.side,) if args.side else None),args.steps,args.poses,args.export,args.contacts,args.reuse)
