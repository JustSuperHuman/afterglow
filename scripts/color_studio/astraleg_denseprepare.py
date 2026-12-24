"""Assemble body-only additive patches and refit custom normals in the same basis."""
from astraleg_denseguard import *
from astraleg_densefit import normal,peak
import hashlib


def shape_normals(a,r,t,film,d,side,group,weight):
    motion_keys=d['cols']
    D=drivers(a,r,motion_keys)
    M,G,L=film
    F=G[:,motion_keys].astype(float)
    targets=np.unique(groups(t,side,group)[0])
    wide=diverse(D,128)
    selected=np.unique(np.r_[targets,wide])
    representative=diverse(F,76)
    m,w=motion(a,r,selected)
    all_m=np.concatenate((m,M[representative]))
    all_w=np.concatenate((w,G[representative]))
    align=np.r_[D[selected],F[representative]]
    weights=np.r_[np.ones(len(selected)),np.full(len(representative),weight)]
    region=np.zeros(len(a.p),bool)
    region[d['ix']]=True
    for _ in range(2):region[np.unique(a.f[region[a.f].any(1)])]=True
    ids=np.flatnonzero(region)
    lut,f=graph(a,ids)
    sites=lut[d['ix']]
    offset=np.zeros((len(motion_keys),len(ids),3),'f')
    offset[:,sites]=1000.*d['p']
    N=normal(a,ids,f,all_m,all_w,align,offset,weights)[:,sites]
    print(a.who,side,group,'shot position mm',peak(F,1000.*d['p'])[0],
          'shot normal',peak(F,d['n'])[0],'to',peak(F,N)[0],
          'extreme normal',peak(D[selected],d['n'])[0],'to',peak(D[selected],N)[0],flush=True)
    return N


def assemble(a,r,t,film,side,group,opt):
    tag=getattr(opt,'tag_'+side+group)or opt.src
    d=inspect(a,side,group,tag)
    if d is None:return
    if group in opt.refit:
        d['n']=shape_normals(a,r,t,film,d,side,group,opt.weight)
    del d['cols']
    assert np.isfinite(d['p']).all()and np.isfinite(d['n']).all()
    dst=saved(opt.dest,a,side,group)
    assert not dst.exists()
    np.savez_compressed(dst,**d)
    print(a.who,dst.name,tag,len(d['ix']),hashlib.sha256(dst.read_bytes()).hexdigest()[:18],flush=True)


if __name__=='__main__':
    parser=parse()
    parser.add_argument('src')
    parser.add_argument('dest')
    parser.add_argument('--weight',type=float,default=440.)
    parser.add_argument('--refit',nargs='*',choices=['Foot','Knee'],default=['Foot'])
    for side in SIDES:
        for group in ('Foot','Knee'):parser.add_argument('--tag-'+side+group)
    opt=parser.parse_args()
    for who in opt.who:
        a,r=asset(who)
        t=table(who)
        film=take_data(a,'staged34')
        for group in opt.group:
            for side in opt.side:assemble(a,r,t,film,side,group,opt)
        del a,r,t,film
        gc.collect()
