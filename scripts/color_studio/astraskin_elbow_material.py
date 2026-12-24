"""Identify the two crease problems and audit local face quality across set163."""
from astraskin_elbow_scan import *

def locations(p):
    raw=np.load(OUT/f'{p.name}-base-screen.npz')
    keep=(~handoff(p,raw['rows']))&(raw['span']<228.)
    z=SimpleNamespace(**vars(p))
    z.rows=raw['rows'][keep]
    z.span=raw['span'][keep]
    z.iv=raw['iv'][keep]
    z.hot=np.unique(z.iv)
    z.focus=z.hot
    z.risk=np.unique(z.rows)
    z.groups=[np.flatnonzero(z.span<15.),np.flatnonzero(z.span>=15.)]
    z.title=['crest','fold']
    return z

def cells(p,rings=5):
    group=p.groups
    ids=[];sets=[];evidence=[]
    for idx,rows in enumerate(group):
        hot=np.unique(p.iv[rows])
        use=neighbors(p.n,p.f,hot,rings)<=rings
        sel=np.flatnonzero(use[p.f].any(1))
        f=p.f[sel]
        ids.append(np.unique(f))
        sets.append(tables(p,f))
        evidence.append(sel)
    chosen=np.unique(np.concatenate(ids))
    index=np.full(p.n,-1,np.int32);index[chosen]=np.arange(len(chosen))
    parts=[(index[e],r,index[f],a)for e,r,f,a in sets]
    return SimpleNamespace(ids=chosen,index=index,parts=parts,groups=group,lookup=evidence,blocks=ids)

def local(p,label='base',edit=None,full=False):
    if full:
        chosen=np.flatnonzero(abs(p.offset[:,0])<135.)
        ix=np.full(p.n,-1,np.int32);ix[chosen]=np.arange(len(chosen))
        sel=np.flatnonzero((ix[p.f]>=0).all(1))
        e,r,f,a=tables(p,p.f[sel])
        t=SimpleNamespace(ids=chosen,index=ix,parts=[(ix[e],r,ix[f],a)],lookup=[sel],blocks=[chosen])
    else:t=cells(p)
    block=posed_block(p,t,edit)
    start=time.monotonic()
    n=len(p.F)
    print('sweep',p.name,'rows',n,'vertices',len(t.ids),[len(ids)for ids in t.blocks],flush=True)
    out=[]
    for j in range(0,n,212):
        q,N,_=block.transform(slice(j,j+212),fast=True)
        out.append(np.stack([metrics(q,N,*s)for s in t.parts],1))
    stats=np.vstack(out)
    for i,vertices in enumerate(t.blocks):
        owner=np.arange(len(p.F))
        keep=~handoff(p,owner)
        zz=stats[keep,i]
        rows=owner[keep]
        r=rows[zz[:,0].argmin()]
        idx=int(stats[r,i,12])
        worst=p.offset[p.f[t.lookup[i][idx]]].mean(0)
        print(i,'min',round(float(zz[:,0].min()),4),'inv',int(zz[:,1].sum()),'poses',int((zz[:,1]>0).sum()),
              'weakest',r,source_name(p,r),worst.round(2),'film',round(float(stats[p.dense:p.hinge,i,0].min()),4),
              'hinge',round(float(stats[p.hinge:,i,0].min()),4),'elapsed',round(time.monotonic()-start,1),flush=True)
    suffix='limb'if full else 'cells'
    np.savez(OUT/f'{p.name}-{label}-{suffix}.npz',stats=stats)
    return stats

if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--label',default='base')
    args=parser.parse_args()
    for actor in args.who:
        for side in args.sides:
            p=locations(read(actor,side))
            if not len(p.rows)and not args.full:continue
            edit=None if args.label=='base' else from_patch(p,args.label)
            local(p,args.label,edit,args.full)
            del p
            gc.collect()
