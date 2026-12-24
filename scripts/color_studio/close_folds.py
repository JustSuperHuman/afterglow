"""Use the arm surface itself as a contact constraint on the old shape keys."""
from elastic import *
from film_check import motions
from pressure import identify

def fit(opt):
    torch.set_num_threads(4);set_num_threads(9)
    a,folder=start(opt.who,opt.src,opt.dest)
    M,C,L=bank(a,opt.cap)
    labels,m0,w0=motions(a,[opt.motion]+opt.hold)
    m=np.concatenate([M,m0]);w=np.concatenate([C,w0])
    opt.pose_weights=np.r_[np.ones(len(M)),np.full(len(m0),opt.preserve)]
    t=time.monotonic()
    for side in opt.sides:
        p=collection(a,'Shoulder',side)
        if opt.coupled:
            elbow=Patch(a,'Elbow',side)
            p.names+=elbow.names
            p.cols+=elbow.cols
        data={}
        for src in opt.contacts or [opt.src]:
            path=W/'metrics'/f'{opt.who}-{src}-{opt.cap}-{p.id}-depth1.json'
            data.update(json.loads(path.read_text()))
        candidates=np.array(sorted(map(int,data)),int)
        if not len(candidates):continue
        found=identify(a,'Shoulder',side,M,C,candidates,depth=False)
        print(p.id,'still crossing',len(found),'of',len(candidates),flush=True)
        rows=[k for k,v in found.items() if opt.low<=v['span']<=opt.high and v['count']<=opt.limit]
        if not rows:continue
        if len(rows)>opt.rows:
            rows=np.array(rows)[diverse(w[rows][:,p.cols],opt.rows)]
        if opt.wide:
            y=a.p[:,1]-a.hh
            x=a.p[:,0]*(1 if side=='Left' else -1)
            use=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
            mask=step((x-.012)/.084)*step((a.elbow+.056-x)/.138)*step((y+.396)/.129)*step((.122-y)/.047)*use
            if opt.trunk:
                # Local lat compression with a fixed brachium. Don't move
                # an already fitted hinge to make room for the ribs.
                mask*=step((.262-x)/.068)*step((.077-a.p[:,2])/.113)*step((.023-y)/.114)
            p.ix=ids=np.where(use&(y>-.421)&(y<.139)&(x>-.014)&(x<a.elbow+.063))[0]
            p.n=len(ids);p.mask=mask[ids];p.p=1000.*a.p[ids]
            lut=np.full(len(x),-1);lut[ids]=np.arange(p.n)
            f=lut[a.f]
            p.faces=f[(f>=0).all(1)]
        with threadpool_limits(limits=1,user_api='blas'):
            stage_patch(a,p,m,w,rows,opt,folder)
        seen=identify(a,'Shoulder',side,M,C,candidates,depth=False)
        print(p.id,'left',len(seen),sum(v['span']<108. for v in seen.values()),'time',round(time.monotonic()-t,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src');p.add_argument('dest')
    p.add_argument('--who',choices=PAIR,default='mr-color')
    p.add_argument('--cap',default='pathTrialJ')
    p.add_argument('--motion',default='stage120')
    p.add_argument('--contacts',nargs='+')
    p.add_argument('--sides',nargs='+',default=SIDES)
    p.add_argument('--wide',action='store_true')
    p.add_argument('--trunk',action='store_true')
    p.add_argument('--coupled',action='store_true')
    p.add_argument('--hold',nargs='+',default=[])
    for key,v in [('low',0.),('high',132.),('ridge',.005),('preserve',9.),('stretch',35.),('bend',830.),('tol',.0012),('margin',.41),('bound',164.),('maxshift',10.)]:
        p.add_argument('--'+key,type=float,default=v)
    for key,v in [('iters',440),('rounds',10),('rows',79),('limit',350)]:
        p.add_argument('--'+key,type=int,default=v)
    fit(p.parse_args())
