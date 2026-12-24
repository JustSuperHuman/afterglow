"""Resolve the remaining moving contacts, including pronated and off-axis bends."""
from compress import *
from film_check import motions
from surface_test import region
from barrier import record
import json
from studio import step

def enrich(a,source):
    a.load()
    live=len(a.m)
    raw,names=a.load_capture(True)
    raw=helper_rotations(a,raw,a.profile)
    label,video,weights=motions(a,['show120','latest96'])
    base=helper_rotations(a,hinges(a,np.arange(159)),a.profile)
    a.m=np.concatenate((a.m,raw,video,base))
    a.set_weights()
    return live,live+len(raw),live+len(raw)+len(video)

def cases(a,p,cuts):
    start,vid,study=cuts
    f=a.coefs[:,p.cols]
    idx=np.flatnonzero(np.max(abs(f),axis=1)>.02)
    ids,faces=region(a,p.group,1 if p.side=='Left' else -1)
    surf=Surface(a.p[ids],faces)
    from studio import Skin
    body=Skin(a,ids,normals=False)
    scores=np.zeros(len(a.m),int)
    for k in range(0,len(idx),80):
        row=idx[k:k+80]
        q=body.evaluate(a.m[row],a.coefs[row],False)[0]
        scores[row]=surf.count(to_np(q))
    hit=np.flatnonzero(scores>0)
    if not len(hit):return []
    print(p.id,'poses',len(hit),'hits',scores.sum(),'max',scores.max(),'video',int((scores[vid:study]>0).sum()),flush=True)
    # Cover possible pose directions of the unconstrained ring. All observed
    # contacts plus untouched examples to stabilize nearby parts of the curve.
    rng=np.random.default_rng(6093)
    pool=np.unique(np.r_[hit,idx[rng.integers(0,len(idx),size=365)],np.arange(vid,study,8),
                          np.arange(study+30,len(a.m),2),np.arange(study+151,len(a.m))])
    cols=[a.idx[j]for j in p.bones]
    m=a.canonical(a.m[pool],p.bones[1])
    X=np.concatenate([f[pool],m[:,cols[2],:3,:3].reshape(len(m),9)*.785,m[:,cols[0],:3,:3].reshape(len(m),9)*.394],axis=1)
    selected=[int(np.argmax(scores[pool]))]
    dist=np.full(len(pool),1.e9)
    importance=np.where(scores[pool]>0,118.,1.)
    importance[(pool>=vid)&(pool<study)]*=1.54
    for k in range(272):
        dist=np.minimum(dist,np.square(X-X[selected[-1]]).sum(1))
        if (dist*importance).max()<.00002:break
        selected.append(int(np.argmax(dist*importance)))
    return pool[selected]

class Fold(Relief):
    def __init__(self,a,p,sel,stiffness,margin):
        super().__init__(a,p,sel,stiffness,margin)
        self.oldB=self.baseN
        self.elbow=p.group=='Elbow'
        if self.elbow:
            # Local wrinkles at the tip of the elbow need space along the fold.
            # At near total flexion, build a soft wedge through the compressed
            # muscle centres. The already rounded contours never touch this wedge.
            inward,sep,hinge=self.axes
            r=dot(self.q0-self.origin,inward)
            d=self.long
            angle=self.bend
            depth=(dot(self.q0-self.origin,sep))*d.sign()
            deep=soft((angle-135)/19)*soft((r-45)/55.)*soft((d.abs()-37)/45.)*soft((239.-d.abs())/54)
            self.envelope=deep*soft((10.-depth)/9)
            self.separation=sep
            tip=bell(d,40.)*soft((self.p[None,:,2]-1)/27.)*soft((-self.p[None,:,1]+self.a.hh*1e3-12)/33.)
            self.wrinkle=tip[:,self.i]
            self.soft_term=soft((self.long.abs()-172)/50)[...,None]
            self.lap_target=self.goal_lap*.45+self.lap0*.55
            self.local_weight*=1.-.46*tip
        else:
            self.lap_target=self.goal_lap*.904+self.lap0*.096
        self.old_length=self.old_length.clamp(.45,1.7)

    def energy(self,q,change):
        e={}
        ratio=(q[:,self.l]-q[:,self.r]).norm(dim=-1)*self.recip
        high=(ratio-1.71).relu().square()
        low=(.59-ratio).relu().square()
        e['metric']=((.25*high+.37*low+.083*(ratio-self.old_length).square())*self.lenwt).sum()
        i,j,k=self.i,self.j,self.h
        pt=q[:,i]
        cross=torch.linalg.cross(q[:,j]-pt,q[:,k]-pt)
        signed=dot(cross,self.baseN)/self.face_area
        area=cross.norm(dim=-1)/self.face_area
        combo=.41*(.43-area).relu().square()+.53*(.235-signed).relu().square()
        if self.elbow:
            combo=combo+self.wrinkle*2.28*(.394-signed).relu().square()
            inward,sep,hinge=self.axes
            depth=dot(q-self.origin,self.separation)*self.long.sign()
            e['deep']=((.67-depth).relu().square()*self.envelope).sum()*.076
        e['fold']=(combo*self.fwt).sum()
        diff=q-self.goal
        e['anchor']=(diff.square().sum(-1)*self.local_weight).sum()*.0041*self.stiffness
        e['shell']=(dot(diff,self.hold).square()*self.normal_weight).sum()*.024*self.stiffness
        e['smooth']=(self.laplacian(q)-self.lap_target).square().sum()*.222
        e['prior']=.00061*change.square().sum()+.0017*change[self.signed].square().sum()
        e['driver']=.00032*(self.reg@change.reshape(self.k,-1)).square().sum()
        if self.barrier is not None and self.barrier.index is not None:e['separate']=self.barrier.loss(q)
        self.parts=e
        return sum(e.values())

def tune(who,opts):
    set_num_threads(11)
    a=Model(who,opts.src)
    cuts=enrich(a,opts.src)
    folder=W/'work'/opts.tag/who
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'base.txt').write_text(opts.src)
    start=time.monotonic()
    for group in opts.groups:
        for side in SIDES:
            dst=folder/(side+group+'.npz')
            if not(opts.resume and dst.exists()):
                p=Patch(a,group,side)
                rows=cases(a,p,cuts)
                if len(rows)==0:continue
                s=Fold(a,p,rows,opts.stiffness,opts.margin)
                s.save(folder,opts.iters,opts.rounds)
                del s
                torch.cuda.empty_cache()
            apply_patch(a,dst)
            print(who,side+group,'time',round(time.monotonic()-start,1),flush=True)
    if opts.export:write(a,opts.tag)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('tag')
    p.add_argument('--groups',nargs='+',default=['Knee','Elbow'])
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--iters',type=int,default=89)
    p.add_argument('--rounds',type=int,default=11)
    p.add_argument('--stiffness',type=float,default=1.0)
    p.add_argument('--margin',type=float,default=1.39)
    p.add_argument('--export',action='store_true')
    p.add_argument('--resume',action='store_true')
    opts=p.parse_args()
    for who in ([opts.who]if opts.who else PAIR):tune(who,opts)

