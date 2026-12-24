"""Added scope. Palm to middle finger, bind spans 12–18.4 mm."""
from astraskin_digit_verify import *

def marked(p,only=False):
    if not len(p.extra_rows):return p
    z=SimpleNamespace(**vars(p))
    v=p.extra_iv
    span=length(p.b[v[:,:2]].mean(1)-p.b[v[:,2:]].mean(1))
    assert np.max(span)<20.
    z.iv=v if only else np.vstack([p.iv,v])
    z.rows=p.extra_rows if only else np.r_[p.rows,p.extra_rows]
    z.focus=np.unique(z.iv);z.risk=np.unique(z.rows)
    z.span=span if only else np.r_[p.span,span]
    z.name=p.name+('-long' if only else '-joint')
    return z

def combined(p,label,extra):
    u=merge(p,label)
    if not len(p.extra_rows):return u
    w=merge(marked(p,True),extra)
    assert not np.intersect1d(u.ids,w.ids).size
    ids=np.r_[u.ids,w.ids];ix=np.argsort(ids)
    return SimpleNamespace(ids=ids[ix],d=np.concatenate([u.d,w.d],1)[:,ix],
                           dn=np.concatenate([u.dn,w.dn],1)[:,ix])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('label')
    parser.add_argument('--settings',default='{}')
    parser.add_argument('--verbose',action='store_true')
    parser.add_argument('--scan',action='store_true')
    cfg=parser.parse_args()
    p=marked(read('ms-color','Left'),True)
    if not (OUT/f'{p.name}-base-raw.npz').exists():
        sweep(p,'base')
    opts=settings(bound=20.,**json.loads(cfg.settings))
    for idx in range(len(clusters(p))):
        s,d=solve_one(p,idx,opts,cfg.verbose)
        np.savez(OUT/f'{p.name}-{cfg.label}-{idx}.npz',ids=s.ids,d=d)
    tracks(p,cfg.label)
    if cfg.scan:
        collisions(p,cfg.label,merge(p,cfg.label),span=0.)
