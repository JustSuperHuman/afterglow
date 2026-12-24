"""Fit a finite skin-to-skin gap, curved along both directions of the fold.

The profiles are sampled on real triangles. Contact is unilateral outside
the load region. Neither the runtime nor an animator needs this solver.
"""
from touch import *
from bend_view import ready
from fold_space import project,pairs
import shutil

def bell_np(v,w):
    return np.exp(-np.square(v/w))

class Apposition(Touch):
    def __init__(self,a,p,sel,opts,cuts):
        super().__init__(a,p,sel,opts)
        self.pairing=None
        self.opts=opts
        self.male=a.who==PAIR[0]
        self.elbow=p.group=='Elbow'
        b,T,angle=project(a,p,self.frame)
        self.coords=(b.astype('f'),T.astype('f'),angle.astype('f'))
        self.onscreen=(sel>=cuts[1])&(sel<cuts[2])
        self.pure=(sel>=cuts[2])
        self.pair_weights=(.20+.80*(self.onscreen|self.pure).astype(float))
        self.refresh(self.q0)

    @torch.no_grad()
    def refresh(self,q):
        b,T,degree=self.coords
        raw=(to_np(q)-b[:,None])@T
        row,x,z,gap,top,ids,wt,d=pairs(raw,self.patch,to_np(self.long[0]),5.,5.)
        angle=degree[row]
        if self.elbow:
            mid=18. if self.male else 10.
            radial=abs(x-mid)
            peak=step((angle-67.)/46.)*(1.-.45*step((angle-145.)/10.))
            around=step((z-31.)/22.)*step((139.-z)/40.)*step((47.-radial)/18.)
            goal=1.94+2.75*step((radial-17.)/29.)+3.5*step((z-94.)/42.)+3.46*step((57.-z)/24.)
            if not self.male:
                peak*=step((angle-99.)/32.)
                around*=step((94.-z)/42.)
                goal+=.76
        else:
            radial=abs(x+(7. if self.male else 0.))
            peak=step((angle-66.)/51.)
            around=step((z-(18. if self.male else 43.))/32.)*step((170.-z)/40.)*step((55.-radial)/28.)
            goal=2.07+2.1*step((radial-21.)/31.)+2.84*step((z-118.)/44.)
        # Taper out near the lip and between triangles made from the same
        # little patch of skin on either side of the crease.
        span=np.minimum(d[:,0],-d[:,1])
        goal=np.maximum(goal,gap-10.)
        quality=step((span-8.)/15.)*step((30.-gap)/11.)*step((169.-np.max(abs(d),axis=-1))/34.)
        attraction=self.opts.force*peak*around*quality*self.pair_weights[row]
        protect=step((span-9.)/13.)*step((angle-43.)/29.)*step((170.-np.max(abs(d),axis=-1))/22.)*step((8.-gap)/3.)
        valid=(attraction>.0001)|(protect>.0001)
        if not valid.any():
            self.pairing=None
            return
        self.pairing=(
            indices((ids[valid]+row[valid,None,None]*self.n).reshape(-1,6)),
            tensor((wt[valid]*np.array([1.,-1.])[None,:,None]).reshape(-1,6)),
            tensor(T[row[valid],:,1]),
            tensor(goal[valid]),tensor(attraction[valid]),tensor(protect[valid]))
        check=(attraction>.08)&(self.onscreen[row])
        if check.any():
            print('Opposed points',int(valid.sum()),'strong',int(check.sum()),
                  'gap',np.percentile(gap[check],[0,10,50,90,100]).round(2).tolist(),flush=True)

    def energy(self,q,change):
        total=super().energy(q,change)
        if self.pairing is not None:
            idx,w,axis,gap,attract,protect=self.pairing
            distance=(dot(q.reshape(-1,3)[idx],axis[:,None,:])*w).sum(-1)
            pair_loss=(.057*attract*(distance-gap).relu().square()+.34*protect*(1.82-distance).relu().square()).sum()
            pair_loss+=.013*change[self.signed].square().sum()+.18*(change.norm(dim=-1)-6.5).relu().square().sum()
            pair_loss+=.027*((q-self.q0).norm(dim=-1)-6.5).relu().square().sum()
            self.parts['space']=pair_loss
            total+=pair_loss
        return total

    def fit(self,iters,rounds):
        self.setup_precondition()
        self.barrier=Barrier(self)
        self.barrier.margin=self.opts.margin
        self.energy(self.q0,self.delta())
        self.report(self.q0,'start')
        def closure():
            opt.zero_grad(set_to_none=True)
            delta=self.delta()
            total=self.energy(self.predict(delta),delta)
            total.backward()
            return total
        for k in range(rounds):
            q=self.predict(self.delta()).detach()
            hits=self.barrier.find(self,q)
            if k>=2 and not hits:break
            if k==1:self.refresh(q)
            self.barrier.strength=min(2.2,.68+.23*k)
            opt=torch.optim.LBFGS([self.params],max_iter=iters if k<1 else max(36,iters//2),
                                 history_size=15,line_search_fn='strong_wolfe',tolerance_change=1.e-7)
            opt.step(closure)
        with torch.no_grad():
            delta=self.delta()
            assert torch.isfinite(delta).all()
            q=self.predict(delta)
            self.refresh(q)
            self.energy(q,delta)
            self.report(q,'final')
            print('movement mm',np.percentile(to_np((q-self.q0).norm(dim=-1)),[90,99,99.9,100]).round(2),flush=True)
            return delta,q

def select(a,p,cuts):
    start,vid,sweep=cuts
    hard=cases(a,p,cuts)
    # Work the complete curve, not just frames where contact already occurred.
    angles=a.analyze(a.m[vid:sweep],p.side)[p.group.lower()]
    movie=np.flatnonzero(angles>44.)[::8]+vid
    pure=np.arange(sweep+21,len(a.m),4)
    if not len(hard):
        rng=np.random.default_rng(355)
        active=np.flatnonzero(np.max(abs(a.coefs[:vid,p.cols]),axis=1)>.28)
        hard=rng.choice(active,min(len(active),164),replace=False)
    return np.unique(np.r_[np.asarray(hard,dtype=int),movie,pure])

def run(opts):
    set_num_threads(12)
    a=ready(opts.who,opts.src)
    folder=pathof(opts.dest,a)
    src=pathof(opts.src,a)
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'solver').mkdir(exist_ok=True)
    if (W/opts.src/(a.who+'.glb')).is_file():
        (folder/'base.txt').write_text(opts.src)
    else:
        shutil.copyfile(src/'base.txt',folder/'base.txt')
        for file in src.glob('*.npz'):
            if file.stem!='grips' and not (folder/file.name).exists():shutil.copyfile(file,folder/file.name)
    cuts=enrich(a,opts.src)
    if opts.movie:
        end=cuts[-1]
        _,mx,wx=motions(a,[opts.movie])
        pick=np.arange(0,len(mx),3)
        a.m=np.concatenate([a.m[:end],mx[pick],a.m[end:]])
        a.coefs=np.concatenate([a.coefs[:end],wx[pick],a.coefs[end:]])
        cuts=(*cuts[:2],end+len(pick))
    start=time.monotonic()
    for group in opts.groups:
        for side in ([opts.side]if opts.side else SIDES):
            p=Patch(a,group,side)
            sel=select(a,p,cuts)
            reach=177 if group=='Elbow' else 236
            center=abs(a.elbow if group=='Elbow' else a.knee)*1000
            d=abs(abs(p.p[:,0 if group=='Elbow' else 1])-center)
            p.mask*=step((reach-d)/24.)
            model=Apposition(a,p,sel,opts,cuts)
            dst=model.save(folder/'solver',opts.iters,opts.rounds)
            del model
            torch.cuda.empty_cache()
            apply_patch(a,dst)
            shutil.copyfile(dst,folder/('pressure-'+dst.name))
            print(a.who,p.id,'time',round(time.monotonic()-start,1),flush=True)
    if opts.export:write(a,opts.dest)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('dest')
    p.add_argument('who',choices=PAIR)
    p.add_argument('--groups',nargs='+',default=['Elbow'])
    p.add_argument('--side',choices=SIDES)
    p.add_argument('--iters',type=int,default=115)
    p.add_argument('--rounds',type=int,default=7)
    p.add_argument('--stiffness',type=float,default=1.23)
    p.add_argument('--margin',type=float,default=1.24)
    p.add_argument('--movie')
    p.add_argument('--force',type=float,default=1.)
    p.add_argument('--export',action='store_true')
    run(p.parse_args())
