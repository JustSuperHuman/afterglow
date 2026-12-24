"""Compare contact pressure ramps against the complete high-flexion guard cases."""
from legAstraReachFold import *


def fit(opt):
    who='mr-color'
    a=ready(who,opt.base)
    key=trigger(who)
    p=read_case(who,opt)
    skin=Live(a,p.ids,normals=True)
    panels=[]
    for name,total,rows,m,w,weights in samples(a,p,opt,key):
        if not len(rows):continue
        keep=weights>.001
        if not keep.any():continue
        q,R=skin.pose(m[keep],w[keep],maps=True)
        q*=1.e3
        n=skin.pose(m[keep],w[keep])[1]
        panels.append(NS(name=name,q=q,R=R,n=n,weights=weights[keep],rows=rows[keep],cuts=hits(p,q)))
    out=path(opt.out,who)
    cases=[]
    for margin in opt.margin0:
        for spread in opt.spread0:
            for ratio in opt.ratio:
                opt.split=ratio;opt.spread=spread;opt.margin=margin
                pos,N,res=design(p,opt,key)
                res.update(spread=spread,ratio=ratio,normal=float(norm1(N).max()))
                delta=0;added=0;onsets=0;maxStep=0.
                for case in panels:
                    t=np.einsum('bvij,vj->bvi',case.R,pos)*case.weights[:,None,None]
                    new=hits(p,case.q+t)
                    delta+=int(new.sum()-case.cuts.sum())
                    added+=int(np.maximum(new-case.cuts,0).sum())
                    onsets+=int(np.count_nonzero((case.cuts==0)&(new>0)))
                    if case.name=='hinge':
                        maxStep=float(norm1(np.diff(t,axis=0)).max())
                    # Mean motion into the tissue must be positive for every
                    # contacted edge and face, including oblique test poses.
                    sel=np.unique(np.r_[p.lower,p.upper])
                    pressure=-diag(t[:,sel],case.n[:,sel])
                    res[case.name]=dict(before=int(case.cuts.sum()),after=int(new.sum()),
                        changed=int(np.count_nonzero(new>case.cuts)),onsets=int(np.count_nonzero((case.cuts==0)&(new>0))),
                        pressure=[float(pressure.min()),float(pressure.max())])
                res.update(delta=delta,extra=added,onsets=onsets,maxStep=maxStep)
                print('case',spread,ratio,margin,'net',delta,'added',added,'new',onsets,'max step',round(maxStep,5),flush=True)
                cases.append(res)
                (out/'legAstraReachFoldStudy.json').write_text(json.dumps(cases,indent=2))


if __name__=='__main__':
    t=arguments()
    t.add_argument('--ratio',nargs='+',type=float,default=[.18,.36,.50,.65])
    t.add_argument('--spread0',nargs='+',type=float,default=[11.,16.,21.])
    t.add_argument('--margin0',nargs='+',type=float,default=[.078,.116])
    t.add_argument('--direction',type=float,default=.31)
    t.set_defaults(out='LowerStudy',banks=['set163'])
    fit(t.parse_args())
