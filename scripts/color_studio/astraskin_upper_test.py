"""Surface, signed Jacobian and custom normals in the committed local upper-arm field."""
from astraskin_upper_fit import *
def operating_rows(p,d,label='base',extra=True):
    src=shots(p)
    drift=np.zeros(len(p.F))if d is None else travel(p,d.d)
    risk=np.r_[p.risk,np.unique(src.r[src.ratio<0.]),p.exterior]
    picks=[np.clip(risk[:,None]+np.arange(-3,4),0,p.dense-1).ravel(),np.flatnonzero(src.stats[:p.dense,0]<.087),
           np.argsort(-drift[:p.dense])[:220],p.axis,p.film[:p.staged]]
    if extra:picks+=[np.arange(0,p.dense,84),np.argsort(src.stats[:p.dense,1])[:350]]
    return np.unique(np.concatenate(picks))
def topology(p,d,scope='all'):
    t=SimpleNamespace(ids=np.arange(p.n),index=np.arange(p.n))
    if scope=='all':t.surfaces=[Surface(p.b,p.f)]
    if scope=='subset':
        sel=np.zeros(p.n,bool)
        sel[d.ids]=np.max(abs(d.d),axis=(0,2))>0.
        e=edges(p.f)
        E=sel[e].any(1);F=sel[p.f].any(1)
        t.surfaces=[Surface(p.b,p.f,e[E]),Reverse(p.b,p.f[F],e[~E])]
    if scope=='none':t.surfaces=[]
    return t
def audit(p,label,d,rows=None,scope='subset',suffix='audit'):
    if rows is None:rows=np.arange(len(p.F))
    t=topology(p,d,scope)
    blk=posed_block(p,t,d)
    f,area=tables(p)[2:]
    w=arm_weights(p)
    local=w[f].max(1)>.115
    drift=np.zeros(len(p.F))if d is None else travel(p,d.d)
    print('audit',p.name,label,scope,len(rows),'preskin',np.round([drift[:p.dense].max(),drift[p.film[:p.staged]].max(),drift[p.axis].max()],3),flush=True)
    start=time.monotonic();last=start
    records=[];weak=[];stats=[]
    for i in range(0,len(rows),144):
        sel=rows[i:i+144]
        q,n,_=blk.transform(sel,fast=True)
        ratio,cos=sparse_sign(q,n,f,area)
        bad,j=np.where(((ratio<.135)|(cos<.28))&local)
        weak.append(np.stack([sel[bad],j,ratio[bad,j],cos[bad,j]],1))
        stats.append(np.stack([ratio[:,local].min(1),cos[:,local].min(1),(ratio[:,local]<0).sum(1)],1))
        if t.surfaces:collect(t,records,sel,q)
        if time.monotonic()-last>44:
            print('progress',p.side,'samples',i,'sec',round(time.monotonic()-start,1),'all hits',sum(len(v)for v in records),flush=True)
            last=time.monotonic()
    counts=np.concatenate(stats)
    raw=np.concatenate(weak)
    pairs=np.concatenate(records)if records else np.zeros((0,6),int)
    dr=pairs[:,0];iv=pairs[:,1:]
    span=length(p.b[iv[:,:2]].mean(1)-p.b[iv[:,2:]].mean(1))
    dest=OUT/f'{p.name}-{label}-{suffix}.npz'
    np.savez(dest,samples=rows,stats=counts,r=raw[:,0].astype(int),tri=raw[:,1].astype(int),ratio=raw[:,2],cos=raw[:,3],
             rows=dr,iv=iv,span=span,drift=drift,scope=scope)
    print('elapsed',round(time.monotonic()-start,2),flush=True)
    summary(p,label,suffix)
def summary(p,label,suffix='audit'):
    with np.load(OUT/f'{p.name}-{label}-{suffix}.npz')as data:d=SimpleNamespace(**dict(data))
    x=d.samples
    for key,sel in [('dense',x<p.dense),('staged',(x>=p.dense)&(x<p.dense+p.staged)),('extra',(x>=p.dense+p.staged)&(x<p.hinge)),('hinge',x>=p.hinge)]:
        r=x[sel]
        if not len(r):continue
        threshold=184. if p.name.endswith('set197')else 150.
        ids=np.isin(d.rows,r);target=ids&(d.span<threshold);new=target&~np.isin(d.rows,p.risk)
        s=d.stats[sel];k=r[s[:,0].argmin()]
        print(' ',key,len(r),'cuts',int(target.sum()),'wide',int((ids&~target).sum()),'new',int(new.sum()),
              'negative',int(s[:,2].sum()),'worst',k,source_name(p,k),'min',round(float(s[:,0].min()),5),
              'cos',round(float(s[:,1].min()),5),flush=True)
        if target.any():
            u,c=np.unique(d.rows[target],return_counts=True)
            print('   rows',len(u),list(map(int,u[:18])),'peak',int(u[c.argmax()]),int(c.max()),'span',np.percentile(d.span[target],[0,50,100]).round(2),flush=True)
    top=np.flatnonzero(d.ratio<0.)
    if len(top):
        k=top[np.argsort(d.ratio[top])[:6]]
        print('  negative',d.r[k],d.ratio[k].round(3),p.b[p.f[d.tri[k]]].mean(1).round(2))
if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('label')
    parser.add_argument('--keys',default='all')
    parser.add_argument('--mode',choices=['quick','primary','full','sign','report'],default='quick')
    parser.add_argument('--suffix',default='audit')
    parser.add_argument('--bank',default='set181')
    opt=parser.parse_args()
    for side in opt.sides:
        p=upper(side,opt.bank,keys=opt.keys)
        d=None if opt.label=='base'else result(p,opt.label)
        if opt.mode=='report':summary(p,opt.label,opt.suffix)
        else:
            rows=operating_rows(p,d,extra=opt.mode=='quick')if opt.mode in ('quick','primary')else None
            scope='none' if opt.mode=='sign' else 'subset' if opt.mode=='full'and d is not None else 'all'
            audit(p,opt.label,d,rows,scope,opt.suffix)
        del p,d
        gc.collect()
