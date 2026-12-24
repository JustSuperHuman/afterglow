"""Small correction for the newly supported elbow plane in figure177/set181."""
from astraskin_elbow_current import *

def initial(p,prev,rows):
    n=SimpleNamespace(**vars(p))
    n.shade=p.shade.copy()
    n.shade[np.ix_(p.cols,prev.ids)]+=prev.dn
    return n

def update(p,label,dest):
    prev=from_patch(p,label)
    if p.side=='Right':return prev
    rows=np.arange(47867,47918)
    n=initial(p,prev,rows)
    opts=defaults(dict(area=.067,cosine=.096,hold=14.,hinge=5.,ridge=.011,cap=.15,
                       stretch=2.7,bend=12.,edge=0.,history=['fit4'],allrows=True,force=rows.tolist(),
                       margin=.025,local=.008,minsafe=.049,rounds=6))
    s=training(n,opts)
    s.d0=local_offsets(p,s,prev)
    s.q=apply(s,s.d0)
    d=solve(n,s,opts)
    diff=d-s.d0
    dd=travel(p,diff)
    print('added',p.name,'motion',dd.max(),'film',dd[p.film[:p.staged]].max(),'hinge',dd[p.hinge:].max(),flush=True)
    ids=np.union1d(prev.ids,s.ids[np.any(d!=0.,axis=(0,2))])
    assert np.isin(prev.ids,ids).all()
    out=np.zeros((len(p.names),len(ids),3))
    dn=out.copy()
    out[:,np.searchsorted(ids,prev.ids)]=prev.d
    dn[:,np.searchsorted(ids,prev.ids)]=prev.dn
    ix=np.isin(s.ids,ids)
    out[:,np.searchsorted(ids,s.ids[ix])]+=diff[:,ix]
    result=SimpleNamespace(ids=ids,d=out,dn=dn)
    return result

def view(p,label):
    edit=from_patch(p,label)
    cases=np.unique(np.r_[p.risk,np.arange(47880,47906),p.axis[:159:15]])
    t=scope(p,edit,'full')
    for variant in (None,edit):
        block=posed_block(p,t,variant)
        q,n,_=block.transform(cases)
        out=metrics(q,n,*t.part)
        hits=Surface(p.b,p.f).count(q)
        k=out[:,0].argmin()
        print(p.name,'changed',variant is not None,'min',round(float(out[k,0]),5),int(cases[k]),'inv',int(out[:,1].sum()),'cuts',int(hits.sum()),
              'new window',out[(cases>=47889)&(cases<=47894),0].round(4),flush=True)
if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('source');parser.add_argument('dest')
    args=parser.parse_args()
    for side in args.sides:
        p=locations(read(PAIR[0],side,'set181'))
        asset=output(p,update(p,args.source,args.dest),args.dest)
        view(p,args.dest)
        check_motion(p,asset,args.dest)
        detail(p,asset,args.dest)
        del p
        gc.collect()
