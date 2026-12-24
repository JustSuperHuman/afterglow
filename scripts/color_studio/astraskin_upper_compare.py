"""Distinguish distant pre-existing contacts from changes inside the edited upper-arm zone."""
from astraskin_upper_publish import *
def verify(p,label):
    d=result(p,label)
    audit=read_result(OUT/f'{p.name}-{label}-audit.npz')
    if not len(audit.rows):
        print('nothing outside',p.side)
        return
    r=np.unique(audit.rows)
    t=topology(p,d,'subset')
    baseline=posed_block(p,t,None);initial=[]
    for i in range(0,len(r),62):
        q,n,_=baseline.transform(r[i:i+62],fast=True,normals=False)
        collect(t,initial,r[i:i+62],q)
    before=np.concatenate(initial)if initial else np.empty((0,6),int)
    print(p.side,'outside poses',len(r),'cuts',len(before),len(audit.rows),'new poses',np.setdiff1d(r,before[:,0]),flush=True)
    print('begin',r[0],source_name(p,r[0]),'end',r[-1],source_name(p,r[-1]))
    print('span',np.percentile(audit.span,[0,50,100]).round(2))
    for v in (audit.iv[:,:2],audit.iv[:,2:]):
        c=p.b[v].mean(1);lower=c[:,0]*p.sign<225.
        for flag in (lower,~lower):
            if flag.any():print('site',len(c[flag]),c[flag].min(0).round(1),c[flag].max(0).round(1))
    z=dict(before=len(before),after=len(audit.rows),affected=r.tolist(),new=np.setdiff1d(r,before[:,0]).tolist(),source=[source_name(p,k)for k in r])
    (OUT/f'{p.name}-{label}-distant.json').write_text(json.dumps(z,indent=2))
if __name__=='__main__':
    parser=select_arguments();parser.add_argument('label')
    parser.add_argument('--bank',default='set197')
    args=parser.parse_args()
    for side in args.sides:
        p=upper(side,args.bank,keys='all')
        verify(p,args.label)
        del p
        gc.collect()
