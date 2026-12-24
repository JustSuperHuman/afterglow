"""Independent CPU audit for the unbaked arm curves, exercise slugs and pure hinges."""
from astraskin_elbow_depth import *

def tables(p,f=None):
    f=p.f if f is None else f
    edge=edges(f)
    base=length(np.cross(p.b[f[:,1]]-p.b[f[:,0]],p.b[f[:,2]]-p.b[f[:,0]])).astype('f')
    rest=length(p.b[edge[:,1]]-p.b[edge[:,0]]).astype('f')
    return edge,rest,f,base

def operating(p):
    return np.unique(np.r_[np.clip(p.risk[:,None]+np.arange(-3,4),0,p.dense-1).ravel(),
                            np.flatnonzero(p.theta[:p.dense]>=142.),
                            np.arange(p.dense,p.dense+p.staged),p.axis])
def handoff(p,rows):
    return (p.side=='Left')&(rows>=47889)&(rows<=47893)
def source_name(p,row):
    return str(p.bankLabels[row] if row<p.dense else p.labels[row-p.dense])
def from_patch(p,dest):
    src=W/dest/p.actor/(dest+'-'+p.side+'Elbow.npz')
    if not src.is_file():return None
    return patch(p,src)
def screen(p,label='base',edit=None,rows=None,batch=88):
    tic=time.monotonic()
    t=SimpleNamespace(ids=np.arange(p.n),index=np.arange(p.n),surfaces=[Surface(p.b,p.f)])
    mesh=t.surfaces[0]
    table=tables(p)
    block=posed_block(p,t,edit)
    if rows is None:rows=operating(p)
    records=[];summary=[]
    for i in range(0,len(rows),batch):
        idx=rows[i:i+batch]
        q,n,_=block.transform(idx,fast=True)
        collect(t,records,idx,q)
        summary.append(metrics(q,n,*table))
    value=np.concatenate(summary)
    results=np.concatenate(records)if records else np.empty((0,6),int)
    hits,iv=results[:,0],results[:,1:]
    span=length(p.b[iv[:,:2]].mean(1)-p.b[iv[:,2:]].mean(1))
    np.savez(OUT/f'{p.name}-{label}-screen.npz',samples=rows,stats=value,rows=hits,iv=iv,span=span)
    total=0
    for name,mask in [('source',(rows<p.dense)&~handoff(p,rows)),('owner',handoff(p,rows)),
                      ('film',(rows>=p.dense)&(rows<p.hinge)),('hinge',rows>=p.hinge)]:
        sel=rows[mask]
        if not len(sel):continue
        z=value[mask]
        h=hits[np.isin(hits,sel)]
        count=np.sum(z[:,1])
        low=sel[z[:,0].argmin()]
        print(p.name,name,label,'n',len(sel),'hit',len(h),len(np.unique(h)),'extra',len(np.setdiff1d(h,p.risk)),
              'minP',round(float(z[:,0].min()),3),low,source_name(p,low),'neg',int(count),
              'edge',np.round([z[:,6].min(),z[:,7].max()],2),flush=True)
    print('sec',round(time.monotonic()-tic,2),flush=True)
    return SimpleNamespace(samples=rows,stats=value,rows=hits,iv=iv,span=span)

if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('--label',default='base')
    parser.add_argument('--bank',default='set163')
    parser.add_argument('--keys',default='pure')
    args=parser.parse_args()
    for actor in args.who:
        for side in args.sides:
            p=read(actor,side,args.bank,args.keys)
            fix=from_patch(p,args.label)if args.label!='base' else None
            screen(p,args.label,fix)
            del p
            gc.collect()
