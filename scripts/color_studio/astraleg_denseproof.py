"""Run matched cameras, surface tests and contact scans with one CPU model load."""
from astraleg_denseguard import *
from astraleg_denseplates import run as plates
from astraleg_densescan import one as scan_side
from types import SimpleNamespace as NS


def prove(a,r,opt):
    t=table(a.who)
    stages=take_data(a,'staged34')
    changed=[]
    for g in ('Foot','Knee'):
        for side in SIDES:
            d=inspect(a,side,g,opt.tag)
            if d:changed.append(d['ix'])
    ids=np.unique(np.concatenate(changed))
    snapshot={kind:a.morphs(kind)[:,ids].copy()for kind in ['POSITION','NORMAL']}
    def reset():
        for kind,x in snapshot.items():a.morphs(kind)[:,ids]=x
    out=opt.out or opt.tag+'Proof'
    for part in opt.stages:
        reset()
        if part=='plates':
            rows=[17451,18430,18237,61048,52112,61024,36061,15858,57678]
            extras={('Foot','Right'):[15858],('Knee','Right'):[57678]if a.who=='ms-color'else []}
            plates(a,r,NS(rows=rows,px=opt.px,aa=opt.aa,patch=opt.tag,side=SIDES,
                   group=['Foot','Knee'],additional=extras,mark=False,out=out))
        elif part=='guard':
            options=NS(tag=opt.tag,out=out,count=opt.count,floor=True,skipfilm=False)
            for group in opt.group:
                for side in opt.side:guard(a,r,t,stages,side,group,options)
        else:
            options=NS(tag=opt.tag,group=opt.group,mode=part,count=opt.count,batch=opt.batch,
                out=out+part.capitalize(),limit=None,tree=True,reference=False)
            for side in opt.side:scan_side(a,r,t,side,options)
    reset()


if __name__=='__main__':
    parser=parse()
    parser.add_argument('tag')
    parser.add_argument('--out')
    parser.add_argument('--stages',nargs='+',choices=['plates','guard','risk','film','all'],default=['plates','guard','film'])
    parser.add_argument('--count',type=int,default=92)
    parser.add_argument('--px',type=int,default=324)
    parser.add_argument('--aa',type=int,default=2)
    parser.add_argument('--batch',type=int,default=64)
    opt=parser.parse_args()
    for who in opt.who:
        a,r=asset(who)
        prove(a,r,opt)
        del a,r
        gc.collect()
