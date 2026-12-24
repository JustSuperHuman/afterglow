"""Fit contacts outside the principal hinges, preserving the new sculpt on the limbs."""
from studio import *
from fit import Solver,apply_patch,pathof,indices,Linear,soft,bell,dot
from barrier import Barrier
from scipy.sparse.csgraph import dijkstra
from scipy.sparse import csr_matrix
from touch_up import start
from domain import Patch
from motion import helper_rotations
from collision import Surface,set_num_threads
from setlist import programs
from hands import independent
from rig import write
import time,argparse,shutil,torch

def distribution(a,opt):
    raw,labels=a.load_capture(False)
    poses=[];clips=[]
    broad=helper_rotations(a,raw[::4],a.profile)
    poses.append(broad)
    clips+=['free']*len(broad)
    if 'Digits' in opt.groups:
        m=independent(a);poses.append(m);clips+=['single']*len(m)
    for slug in [t.slug for t in programs[a.who]]+['switch']:
        with np.load(W/'perform'/opt.movie/a.who/(slug+'.npz')) as z:
            m=z['mat'][::2]
            poses.append(m);clips+=[slug]*len(m)
    a.m=np.concatenate(poses)
    a.set_weights()
    a.clips=np.array(clips)

def library(a,p,limit):
    F=a.coefs[:,p.cols].astype('f')
    m=a.canonical(a.m,p.bones[0])
    R=m[:,[a.idx[j]for j in p.bones[1:]],:3,:3].reshape(len(m),-1)
    X=np.c_[F,R*.34]
    free=a.clips=='free'
    single=a.clips=='single'
    movie=~free&~single
    pick=[]
    # Separate quotas for diverse poses and the exact repetition samples.
    for mask,n in [(movie,int(.66*limit)),(free,int(.34*limit))]:
        rows=np.flatnonzero(mask)
        if not len(rows):continue
        x=X[rows]
        keys=[]
        if mask is movie:
            for slug in np.unique(a.clips[rows]):
                loc=np.where(a.clips[rows]==slug)[0]
                keys+=loc[[0,len(loc)//2]].tolist()
        else:
            keys+=[int(np.argmax(np.linalg.norm(x,axis=1)))]
        ds=np.full(len(x),1.e9)
        for j in range(n):
            if j==len(keys):
                if ds.max()<.0000005:break
                keys.append(int(ds.argmax()))
            ds=np.minimum(ds,np.square(x-x[keys[j]]).sum(1))
        pick+=rows[keys].tolist()
    pick+=np.flatnonzero(single).tolist()
    return np.array(pick)

def reduce_patch(p,selection):
    ix=selection.copy()
    for _ in range(3):ix[np.unique(p.edges[ix[p.edges].any(1)])]=True
    remap=np.full(p.n,-1)
    remap[ix]=np.arange(ix.sum())
    p.faces=remap[p.faces[ix[p.faces].all(1)]]
    l=ix[p.edges].all(1)
    p.rest=p.rest[l]
    p.edges=remap[p.edges[l]]
    for key in ['p','ix','mask','vertices','ref']:
        setattr(p,key,getattr(p,key)[ix])
    p.n=len(p.ix)

def tight_patch(a,p,sel):
    # Adapt the active area to short wrinkles. Use the same skin map and
    # all originals for validation even when only a few vertices are moved.
    observed=sel[a.clips[sel]!='free']
    surf=Surface(p.p,p.faces)
    body=Skin(a,p.ix,normals=False)
    ids=[]
    for j in range(0,len(observed),16):
        rows=observed[j:j+16]
        q=body.evaluate(a.m[rows],a.coefs[rows],False)[0]
        for v in to_np(q):
            e,f=surf.pairs(v)
            u=np.c_[e,f]
            u=u[p.mask[u].max(1)>.09]
            if len(u):ids.extend(u.ravel())
    if not ids:return False
    r={'Digits':15.2,'Toes':21.5,'Shoulder':68.}.get(p.group,33.)
    l,b=p.edges.T
    D=csr_matrix((p.rest,(l,b)),shape=(p.n,p.n))
    d=dijkstra(D+D.T,indices=np.unique(ids),min_only=True,limit=r+1.)
    p.mask*=step((r-d)/(r*.79))
    reduce_patch(p,p.mask>.0001)
    print(p.id,'sites',len(np.unique(ids)),'region',p.n,flush=True)
    return True

def guides(a,p,sel):
    q=p.p
    x,y,z=q.T
    if p.group=='Pelvis':
        # Blend high-frequency cloth wrinkles up to the waistband.
        waist=y-a.hy*1000
        front=step((z+37.)/107.)
        near=step((186.-abs(waist+26.))/57.)
        return near*(.51*front+.35)
    if p.group=='Shoulder':
        return .72+np.zeros(len(x))
    if p.group=='Ankle':
        # Emphasize the skin over the flexor tendons, heel remains planted.
        inside=a.head(p.bones[2])*1000
        d=z-inside[2]
        return step((y-22.)/40.)*step((179.-y)/62.)*(.42+.58*step((d+18.)/51.))
    return np.ones(len(x))*.83
class Seam(Solver):
    def __init__(self,a,p,sel,opt):
        super().__init__(a,p,sel)
        self.sections=None
        self.opt=opt
        self.detail=p.group in ('Digits','Toes')
        self.fold=p.group=='Pelvis'
        self.socket=p.group=='Shoulder'
        self.ankle=p.group=='Ankle'
        self.code=(.41 if self.detail else .21 if self.fold else .33)
        self.motion=tensor(np.where(a.clips[sel]=='free',.23,1.))[:,None]
        self.hold=self.baseB
        self.ref_lap=self.laplacian(self.q0)
        l=self.ref_lap
        guide=tensor(guides(a,p,sel))[None,:,None]
        self.guide=guide
        # Tangential component of the original Laplacian carries the varying
        # mesh density. Preserve it, but blend the local curvature.
        def normal(x):
            return dot(x,self.baseB)[...,None]*self.baseB
        strength=.32 if self.detail else .30 if self.fold else .47 if self.socket else .57
        self.target_lap=l+guide*((self.lap0-l)*strength-normal(l)*(.28 if self.ankle else .10))
        self.stretch=((self.q0[:,self.l]-self.q0[:,self.r]).norm(dim=-1)*self.recip).clamp(.42,1.77)
        self.stiffness=(.0079 if self.detail else .00113 if self.fold else .00216 if self.socket else .0036)*opt.stiffness
        self.goal=self.q0
        self.barrier=Barrier(self)
        self.barrier.margin={'Pelvis':2.75,'Shoulder':1.74,'Digits':.46,'Toes':.71,'Ankle':1.}.get(p.group,1.2)*opt.margin
        self.amp=.89 if self.detail else .57
        if self.ankle:
            # Fair the ledge above the talus over several loops, while
            # retaining the ligament relief and the origin of the Achilles.
            blurred=self.q0.clone()
            for _ in range(11):blurred-=.74*self.laplacian(blurred)
            leg,foot=[a.idx[k]for k in p.bones[1:3]]
            flex=tensor(relative(a.m[sel],foot,leg)[:,1,2])
            roll=soft((-flex-.067)/.42).view(-1,1,1)
            # Estimate dorsiflexion from the actual matrices rather than
            # assuming the source recording's positive direction.
            active=(a.clips[sel]=='squat')
            if active.any() and np.mean(to_np(flex)[active])>0:roll=soft((flex-.067)/.42).view(-1,1,1)
            change=blurred-self.q0
            self.goal=self.q0+change*guide*roll*.96
            self.target_lap=self.target_lap*(1.-guide*roll*.43)+self.laplacian(self.goal)*guide*roll*.43

    def energy(self,q,change):
        length=(q[:,self.l]-q[:,self.r]).norm(dim=-1)*self.recip
        parts={}
        metric=.33*(length-1.61).relu().square()+.62*(.53-length).relu().square()+.053*(length-self.stretch).square()
        parts['metric']=(metric*self.lenwt*self.motion).sum()
        origin=q[:,self.i]
        faces=torch.linalg.cross(q[:,self.j]-origin,q[:,self.h]-origin)
        area=faces.norm(dim=-1)/self.face_area
        sign=dot(faces,self.baseN)/self.face_area
        inversion=.66*(.36-area).relu().square()+(.40 if self.fold else .96)*(.19-sign).relu().square()
        parts['fold']=(inversion*self.fwt*self.motion).sum()
        diff=q-self.goal
        parts['anchor']=self.stiffness*(diff.square().sum()+2.25*dot(diff,self.hold).square().sum())
        parts['curve']=self.code*(((self.laplacian(q)-self.target_lap).square().sum(-1))*self.motion).sum()
        parts['prior']=(.024 if self.detail else .0014 if self.fold else .0045)*change.square().sum()
        parts['limit']=(change.norm(dim=-1)-(2.6 if self.detail else 17. if self.fold else 8.)).relu().square().sum()*.161
        if self.barrier.index is not None:parts['contact']=self.barrier.loss(q)
        self.parts=parts
        return sum(parts.values())

    def fit(self,iters,rounds):
        self.setup_precondition()
        self.energy(self.q0,self.delta());self.report(self.q0,'start')
        def closure():
            solver.zero_grad(set_to_none=True)
            d=self.delta()
            loss=self.energy(self.predict(d),d)
            loss.backward()
            return loss
        initial=time.monotonic()
        for r in range(rounds):
            before=self.predict(self.delta()).detach()
            cx=self.barrier.find(self,before)
            if not cx and r>0:break
            self.barrier.strength=min(3.7,self.amp+.27*r)
            solver=torch.optim.LBFGS([self.params],max_iter=iters if not r else max(32,iters//2),history_size=14,
                    line_search_fn='strong_wolfe',tolerance_change=1.e-7)
            solver.step(closure)
        with torch.no_grad():
            delta=self.delta();assert torch.isfinite(delta).all()
            q=self.predict(delta)
            self.energy(q,delta);self.report(q,'end')
            print('move mm',np.percentile(to_np((q-self.q0).norm(dim=-1)),[90,99,99.9,100]).round(3),
                  'elapsed',round(time.monotonic()-initial,1),flush=True)
            return delta,q

    @torch.no_grad()
    def fit_normals(self,q):
        # Fit the change of geometric normals instead of baking a different
        # averaged normal on the stationary skin surrounding the edit.
        tr=self.rot.transpose(-1,-2)
        inverse=torch.linalg.inv(tr@self.rot+torch.eye(3,device='cuda')*.007)@tr
        def normal(v):
            a=v[:,self.i]
            f=torch.linalg.cross(v[:,self.j]-a,v[:,self.h]-a)
            n=torch.zeros_like(v)
            for j in (self.i,self.j,self.h):n.index_add_(1,j,f)
            return unit(mul3(inverse,unit(n)))
        d=normal(q)-normal(self.q0)
        left=self.F.T*self.motion.T
        reg=torch.linalg.solve(left@self.F+torch.eye(self.k,device='cuda')*.16,left)
        return (reg@d.reshape(len(q),-1)).view(self.k,self.n,3)

def run(opt):
    set_num_threads(11)
    for who in ([opt.who]if opt.who else PAIR):
        a,dest=start(who,opt.src,opt.dest)
        folder=dest/'extra';folder.mkdir(exist_ok=True)
        distribution(a,opt)
        for g in opt.groups:
            for side in ([''] if g in ['Pelvis','Waist']else [opt.side] if opt.side else SIDES):
                if g=='Shoulder' and side=='Left' and opt.light:continue
                if g=='Toes' and (side=='Left' or who==PAIR[1]) and opt.light:continue
                p=Patch(a,g,side)
                sel=library(a,p,opt.limit)
                if g in ('Toes','Digits') or g=='Shoulder' and opt.detail:
                    if not tight_patch(a,p,sel):
                        print(who,p.id,'no dynamic contacts',flush=True);continue
                if g=='Ankle':
                    p.mask*=step((p.p[:,1]-27.)/27.)
                if g=='Shoulder':
                    p.mask*=step((a.elbow*1000-125.-np.abs(p.p[:,0]))/56.)
                model=Seam(a,p,sel,opt)
                dst=model.save(folder,opt.iters,opt.rounds)
                apply_patch(a,dst)
                shutil.copyfile(dst,dest/(opt.dest+'-'+dst.name))
                del model
                torch.cuda.empty_cache()
        if opt.export:write(a,opt.dest)
        del a

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('dest')
    p.add_argument('--movie',default='tempo2')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--side',choices=SIDES)
    p.add_argument('--groups',nargs='+',default=['Digits','Toes','Ankle','Shoulder','Pelvis'])
    p.add_argument('--limit',type=int,default=119)
    p.add_argument('--rounds',type=int,default=9)
    p.add_argument('--iters',type=int,default=95)
    p.add_argument('--stiffness',type=float,default=1.)
    p.add_argument('--margin',type=float,default=1.)
    p.add_argument('--detail',action='store_true')
    p.add_argument('--light',action='store_true')
    p.add_argument('--export',action='store_true')
    run(p.parse_args())
