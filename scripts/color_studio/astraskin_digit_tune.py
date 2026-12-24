"""Residual projections. Preserve previous support on already clean regions."""
from astraskin_digit_long import *

def residual(p,idx,source,o,verbose):
    ids,d=readfit(p,source,idx)
    hits=clusters(p)[idx]
    record=np.unique(p.rows[hits])
    more=np.clip(record[:,None]+np.arange(-2,3),0,p.dense-1).ravel()
    s=training(p,idx,o,more)
    assert np.array_equal(ids,s.ids)
    s.q=apply(s,d)
    pre=stats(s,s.q)
    if pre['hits']==0 and pre['minP']>=o.minsafe and pre['dot']>.042:
        print('kept',idx,source,'min',round(pre['minP'],3),'dot',round(pre['dot'],3),flush=True)
        return ids,d
    print('adjust',p.name,idx,source,'poses',len(s.q),'edges',len(s.edges),flush=True)
    corr=fit(p,s,o,verbose)
    after=stats(s,apply(s,corr))
    combined=d+corr
    print('change',idx,'hits',pre['hits'],after['hits'],'min',round(pre['minP'],3),round(after['minP'],3),
          'dot',round(after['dot'],3),'residual',round(float(travel(p,corr).max()),4),
          'total',round(float(travel(p,combined).max()),4),flush=True)
    return ids,combined

def improve(p,label,source,opts,verbose=False):
    for idx in range(len(clusters(p))):
        origin=source[idx] if isinstance(source,list) else source
        ids,d=residual(p,idx,origin,opts,verbose)
        np.savez(OUT/f'{p.name}-{label}-{idx}.npz',ids=ids,d=d)
    tracks(p,label)

if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('label')
    parser.add_argument('--sources',default='{}')
    parser.add_argument('--prior',default='test4')
    parser.add_argument('--settings',default='{}')
    parser.add_argument('--verbose',action='store_true')
    parser.add_argument('--scan',action='store_true')
    args=parser.parse_args()
    sources=json.loads(args.sources)
    opts=settings(**json.loads(args.settings))
    for actor in args.who:
        for side in args.sides:
            p=read(actor,side)
            improve(p,args.label,sources.get(p.name,args.prior),opts,args.verbose)
            if args.scan:
                collisions(p,args.label,merge(p,args.label),span=0.)
            del p
            gc.collect()
