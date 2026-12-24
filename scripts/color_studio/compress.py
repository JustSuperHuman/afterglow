"""Fit localized, sliding contact folds on the original contour.
Use sparse opposing surface planes and non-folding triangles. The patella, front
tendon, lateral outline and long shafts stay anchored to the reviewed sculpt.
"""
from sculpt import *
from barrier import Barrier
from collision import Surface, set_num_threads
from motion import stress_bends

def views(a,patch):
    # Independent angular training and exercise validation. Include asymmetric
    # curls under load as well as pure hinges with off-axis pole and roll.
    general=patch.selection(a,limit=150)
    frames=[]
    for slug in (['squat','lunge','switch','deadlift'] if patch.group=='Knee' else ['curl','press','wide','arnold','row']):
        clip=np.load(W/'perform'/'show120'/a.who/(slug+'.npz'))
        ix=[16,28,36,46,51,58,62,77,94,106]
        frames.extend(clip['mat'][ix])
    pure=helper_rotations(a,hinges(a,list(range(26,152,4))+[152,154,156,157,158]),a.profile)
    extra=np.concatenate((a.m[general],np.array(frames),pure))
    a.m=np.concatenate((a.m,extra))
    a.coefs=np.concatenate([a.coefs,np.stack([a.weights(row) for row in extra])])
    return np.arange(len(a.m)-len(extra),len(a.m))

class Relief(Sculpt):
    def __init__(self,a,p,sel,stiffness=1.,margin=1.15):
        super().__init__(a,p,sel,'natural')
        self.goal=self.q0
        self.hinge=None
        self.stiffness=stiffness
        self.margin=margin
        inward,sep,hinge=self.axes
        knee=p.group=='Knee'
        # Distance along the material surface relative to the joint centre.
        r=dot(self.q0-self.origin,inward)
        facing=dot(self.hold,sep).abs()
        between=soft((r+12)/(46 if knee else 35))*soft((self.bend-20)/43.)
        self.local_weight=1.72-(.58+.97*facing)*between
        self.normal_weight=(1.56-1.45*between*facing)
        self.goal_lap=self.laplacian(self.q0)
        # Keep deformations away from the hands, foot and groin.
        self.mask=self.mask*soft(((325 if knee else 243)-self.long.abs())/(106 if knee else 83))[...,None]
        self.sections=None
        i,j,k=self.i,self.j,self.h
        crossing=torch.linalg.cross(self.q0[:,j]-self.q0[:,i],self.q0[:,k]-self.q0[:,i])
        self.old_signed=dot(crossing,self.baseN)/self.face_area
        self.old_length=(self.q0[:,self.l]-self.q0[:,self.r]).norm(dim=-1)*self.recip
        self.surf=Surface(p.p,p.faces[p.mask[p.faces].min(1)>.01])
        self.budget=((self.old_length-.84).clamp(-.33,.83)+.84)

    def energy(self,q,change):
        parts={}
        ratio=(q[:,self.l]-q[:,self.r]).norm(dim=-1)*self.recip
        stretch=(ratio-1.56).relu().square()+1.4*(ratio-1.96).relu().square()
        pinch=(.54-ratio).relu().square()+1.2*(.26-ratio).relu().square()
        parts['metric']=((.29*stretch+.54*pinch+.065*(ratio-self.budget).square())*self.lenwt).sum()
        i,j,k=self.i,self.j,self.h
        pt=q[:,i]
        cross=torch.linalg.cross(q[:,j]-pt,q[:,k]-pt)
        signed=dot(cross,self.baseN)/self.face_area
        area=cross.norm(dim=-1)/self.face_area
        parts['fold']=((.39*(.33-area).relu().square()+.418*(.146-signed).relu().square())*self.fwt).sum()
        diff=q-self.goal
        parts['anchor']=(diff.square().sum(-1)*self.local_weight).sum()*.0057*self.stiffness
        parts['shell']=(dot(diff,self.hold).square()*self.normal_weight).sum()*.036*self.stiffness
        parts['smooth']=(self.laplacian(q)-self.goal_lap*.715-self.lap0*.285).square().sum()*.172
        parts['prior']=.00049*change.square().sum()+.0022*change[self.signed].square().sum()
        parts['driver']=.00069*(self.reg@change.reshape(self.k,-1)).square().sum()
        if self.barrier is not None and self.barrier.index is not None:parts['separate']=self.barrier.loss(q)
        self.parts=parts
        return sum(parts.values())

    def fit(self,iters=76,rounds=7):
        self.setup_precondition()
        self.energy(self.q0,self.delta())
        self.report(self.q0,'initial')
        self.barrier=Barrier(self)
        self.barrier.margin=self.margin
        self.barrier.strength=.51
        def closure():
            opt.zero_grad(set_to_none=True)
            d=self.delta()
            loss=self.energy(self.predict(d),d)
            loss.backward()
            return loss
        for k in range(rounds):
            q=self.predict(self.delta()).detach()
            if not self.barrier.find(self,q):break
            self.barrier.strength=min(2.,.51+.16*k)
            opt=torch.optim.LBFGS([self.params],lr=1.,max_iter=iters if k<2 else max(iters//2,28),history_size=12,
                                      line_search_fn='strong_wolfe',tolerance_change=1.e-7)
            opt.step(closure)
        with torch.no_grad():
            delta=self.delta()
            if not torch.isfinite(delta).all():raise ValueError('Invalid solution')
            q=self.predict(delta)
            self.report(q,'fitted')
            norm=(q-self.q0).norm(dim=-1)
            print('Surface displacement mm',np.round(np.quantile(to_np(norm),[.9,.97,.99,.999,1.]),2),flush=True)
            return delta,q

def run(who,src,tag,opts):
    set_num_threads(12)
    a=prepare(who,Model(who,src))
    folder=W/'work'/tag/who
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'base.txt').write_text(src)
    start=time.monotonic()
    for group in opts.groups:
        if group=='Elbow' and who==PAIR[1]:continue
        for side in ([opts.side] if opts.side else SIDES):
            dst=folder/(side+group+'.npz')
            if not (opts.resume and dst.is_file()):
                p=Patch(a,group,side)
                rows=views(a,p)
                solver=Relief(a,p,rows,opts.stiffness,opts.margin)
                solver.save(folder,opts.iters,opts.rounds)
                del solver
                torch.cuda.empty_cache()
            apply_patch(a,dst)
            print(who,side+group,'time',round(time.monotonic()-start,1),'s',flush=True)
    if opts.export:write(a,tag)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('tag')
    p.add_argument('--groups',nargs='+',default=['Knee','Elbow'])
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--side',choices=SIDES)
    p.add_argument('--iters',type=int,default=81)
    p.add_argument('--rounds',type=int,default=8)
    p.add_argument('--stiffness',type=float,default=1.)
    p.add_argument('--margin',type=float,default=1.27)
    p.add_argument('--export',action='store_true')
    p.add_argument('--resume',action='store_true')
    opts=p.parse_args()
    for who in ([opts.who]if opts.who else reversed(PAIR)):run(who,opts.src,opts.tag,opts)

