"""Find the minimum correction over real camera and library poses at local contacts."""
from relief import *
from studio import step

class Touch(Relief):
    def __init__(self,a,p,sel,opts):
        super().__init__(a,p,sel,opts.stiffness,opts.margin)
        self.goal_lap=self.goal_lap.clone()
        self.lap0=self.goal_lap
        self.old_length=self.old_length.clamp(.33,1.86)

    def energy(self,q,change):
        diff=q-self.q0
        parts={}
        ratio=(q[:,self.l]-q[:,self.r]).norm(dim=-1)*self.recip
        parts['metric']=(((ratio-self.old_length).square()*.055+(.38-ratio).relu().square()*.57)*self.lenwt).sum()
        pt=q[:,self.i]
        cross=torch.linalg.cross(q[:,self.j]-pt,q[:,self.h]-pt)
        area=cross.norm(dim=-1)/self.face_area
        signed=dot(cross,self.baseN)/self.face_area
        parts['fold']=((.59*(.38-area).relu().square()+.88*(.225-signed).relu().square())*self.fwt).sum()
        parts['anchor']=(diff.square().sum(-1)*self.local_weight).sum()*.004*self.stiffness
        parts['shell']=(dot(diff,self.hold).square()*self.normal_weight).sum()*.018*self.stiffness
        parts['smooth']=self.laplacian(diff).square().sum()*.39
        parts['dampen']=.00046*change.square().sum()+.0012*change[self.signed].square().sum()
        if self.barrier is not None and self.barrier.index is not None:parts['separate']=self.barrier.loss(q)
        self.parts=parts
        return sum(parts.values())

def run(opts):
    who=opts.who
    set_num_threads(12)
    a=Model(who,opts.src)
    folder=pathof(opts.dest,a)
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'base.txt').write_text(opts.src)
    cuts=enrich(a,opts.src)
    start=time.monotonic()
    for group in opts.groups:
        for side in ([opts.side]if opts.side else SIDES):
            p=Patch(a,group,side)
            sel=cases(a,p,cuts)
            if not len(sel):continue
            reach=174 if group=='Elbow' else 248
            main=0 if group=='Elbow' else 1
            center=abs(a.elbow if group=='Elbow' else a.knee)*1000
            d=abs(abs(p.p[:,main])-center)
            p.mask*=step((reach+2.-d)/23.)
            s=Touch(a,p,sel,opts)
            dst=s.save(folder,opts.iters,opts.rounds)
            del s
            torch.cuda.empty_cache()
            apply_patch(a,dst)
            print(who,side+group,'time',round(time.monotonic()-start,1),flush=True)
    write(a,opts.dest)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('dest')
    p.add_argument('who',choices=PAIR)
    p.add_argument('--groups',nargs='+',default=['Elbow'])
    p.add_argument('--side',choices=SIDES)
    p.add_argument('--iters',type=int,default=68)
    p.add_argument('--rounds',type=int,default=7)
    p.add_argument('--stiffness',type=float,default=1.54)
    p.add_argument('--margin',type=float,default=1.07)
    run(p.parse_args())

