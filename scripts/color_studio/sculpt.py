"""Anatomy first. Optimize an incremental compression field against the original skin folds."""
import sys, argparse, time
from fit import *
from heritage import make
from movement import course
from motion import helper_rotations,hinges

def exercises(a):
    seq=[];desc=[]
    for slug in ['curl','press','wide','squat','lunge','row','arnold','twist','deadlift']:
        m,gear,meta=course(a,slug,19)
        seq.append(m[::2])
        desc.extend(slug+'-'+str(k) for k in range(len(seq[-1])))
    m=helper_rotations(a,np.concatenate(seq),a.profile)
    a.m=np.concatenate([a.m,m])
    a.coefs=np.concatenate([a.coefs,np.stack([a.weights(row) for row in m])])
    a.labels.extend(desc)
    return list(range(len(a.m)-len(m),len(a.m)))

class Sculpt(Solver):
    def __init__(self,a,patch,sel,style):
        self.style=style
        super().__init__(a,patch,sel)
        self.goalscale=.0076
        if self.style in ('natural','fine','seam'):
            # The surface is stiffer normal to its visible contour than along the
            # run of a muscle or in the compressed crease. Let the UVs slide.
            self.goalscale=.00132
            if self.sections is not None and self.sections.points is not None:
                self.sections.w*=1.43
            i,j,k=self.i,self.j,self.h
            v=self.q0
            normal=torch.linalg.cross(v[:,j]-v[:,i],v[:,k]-v[:,i])
            acc=torch.zeros_like(v)
            for ids in [i,j,k]:acc.index_add_(1,ids,normal)
            acc=unit(acc)
            self.hold=unit(self.baseB+acc*(dot(acc,self.baseB)+.28).clamp(0,1)[...,None])
            self.surfaceScale=.0084
        keys={int(n[len('Bend'+patch.id):]):i for i,n in enumerate(patch.names) if n.startswith('Bend')}
        d=sorted(keys)
        L=np.eye(self.k)[[keys[e] for e in d]]
        dx=np.diff(d)[:,None]
        self.reg=tensor(np.diff(np.diff(L,axis=0)/dx,axis=0)*2/(dx[1:]+dx[:-1])*175)

    def set_hinge(self):
        knee=self.group=='Knee'
        _,start,mid,end=(self.a.idx[k] for k in self.patch.bones)
        A,B,C=(self.bones[:,k:k+1] for k in (start,mid,end))
        a,b=unit(A-B),unit(C-B)
        inward=unit(a+b);sep=unit(a-b)
        hinge=unit(torch.linalg.cross(sep,inward))
        angle=torch.acos((-dot(a,b)).clamp(-1,1))*180/np.pi
        d=((self.p-tensor(self.a.jp[mid]*1000))@tensor(norm(self.a.jp[start]-self.a.jp[mid])))[None]
        q=self.q0-B
        r=dot(q,inward)
        side=dot(q,hinge)
        load=soft((angle-9)/85)
        # Modest travel on the extensor side keeps the patella and olecranon legible.
        bone=bell(d-(11 if knee else -3),35 if knee else 23)*bell(side,30 if knee else 20)
        bone*=soft((-r+7)/32)*load
        contact=soft((r+18)/(54 if knee else 41))*soft((angle-28)/55)
        self.local_weight=1.35-.97*contact+1.6*bone
        self.goal=self.q0-inward*(bone*(2.55 if knee else 1.96))[...,None]
        # Leave the flexion line free. The barrier acts on actual opposing skin points.
        self.hinge=None
        self.axes=inward,sep,hinge
        self.origin=B
        self.long=d
        self.bend=angle

    def energy(self,q,change):
        total=super().energy(q,change)
        p=self.parts
        p['driver']=.004*(self.reg@change.reshape(self.k,-1)).square().sum()
        p['response']=.006*change[self.signed].square().sum()
        if hasattr(self,'hold'):
            contour=dot(q-self.goal,self.hold).square()*self.local_weight
            p['contour']=contour.sum()*self.surfaceScale
            total=total+p['contour']
        return total+p['driver']+p['response']

def solve(who,tag,opts):
    begin=time.monotonic()
    folder=W/'work'/tag/who
    folder.mkdir(exist_ok=True,parents=True)
    if opts.from_glb:
        (folder/"base.txt").write_text(opts.from_glb)
        a=Model(who,opts.from_glb)
    else:
        a=make(who,opts.style,opts.source)
    a=prepare(who,a)
    exercise=exercises(a)
    for group in opts.groups:
        for side in ([opts.side] if opts.side else SIDES):
            dst=folder/(side+group+'.npz')
            if not (opts.resume and dst.exists()):
                patch=Patch(a,group,side)
                poses=patch.selection(a,limit=opts.n)
                poses=np.r_[poses,exercise[::2]]
                s=Sculpt(a,patch,poses,opts.style)
                s.save(folder,opts.iters,opts.rounds)
                del s
                torch.cuda.empty_cache()
            apply_patch(a,dst)
            print(who,side+group,'elapsed',round(time.monotonic()-begin,1),flush=True)
    if opts.export:write(a,tag)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--from-glb')
    p.add_argument('--source',default='body_d')
    p.add_argument('--groups',nargs='+',default=['Elbow','Knee'])
    p.add_argument('--style',default='sculpt')
    p.add_argument('--export',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--side')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--n',type=int,default=333)
    p.add_argument('--rounds',type=int,default=6)
    p.add_argument('--iters',type=int,default=359)
    opts=p.parse_args()
    for who in ([opts.who] if opts.who else PAIR):solve(who,opts.tag,opts)
