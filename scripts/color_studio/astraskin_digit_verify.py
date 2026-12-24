"""Evaluate every pose. Check every same-hand edge/triangle pair within 10 mm
whose geometry could change, irrespective of patch boundaries or mesh graph.
Indices in the contact report use hand-local vertex numbering.
"""
from astraskin_digit_assess import *
from astraskin_digit_mirror import Reverse

def coverage(p,edit,span=10.,reverse=False):
    t=topology(p)
    f=p.f
    e=edges(f)
    movable=np.zeros(p.n,bool)
    movable[edit.ids]=np.any(edit.d!=0.,axis=(0,2))
    A=movable[e].any(1);B=movable[f].any(1)
    assert movable[p.iv].any(1).all()
    new=np.unique(t.ids)
    assert np.isin(edit.ids,new).all()
    if span>0:
        xe=p.b[e].mean(1)
        xf=p.b[f].mean(1)
        test_e=cKDTree(xf[B]).query(xe)[0]<(span+.035)
        test_f=cKDTree(xe[A]).query(xf)[0]<(span+.035)
        if reverse:g=[(f[test_f|B],e[A]),(f[B],e[test_e&~A])]
        else:g=[(f[B],e[A|test_e]),(f[test_f&~B],e[A])]
    else:
        g=[(f[B],e[A])]
    ids=np.unique(np.concatenate([new]+[z.ravel()for item in g for z in item]))
    ix=np.full(p.n,-1,np.int32);ix[ids]=np.arange(len(ids))
    lut=ix[t.ids]
    parts=[(lut[edge],rest,lut[face],base)for edge,rest,face,base in t.parts]
    surfaces=[(Reverse if reverse and k==1 else Surface)(p.b[ids],ix[face],ix[edge])
              for k,(face,edge)in enumerate(g)if len(face) and len(edge)]
    return SimpleNamespace(ids=ids,index=ix,parts=parts,surfaces=surfaces,groups=t.groups,
                           changed=movable)

def collect(t,out,rows,q):
    for surf in t.surfaces:
        cnt=surf.count(q)
        for i in np.flatnonzero(cnt):
            a,b=surf.pairs(q[i])
            assert len(a)==cnt[i]
            out.append(np.c_[np.full(len(a),rows[i]),t.ids[a],t.ids[b]])
def collisions(p,label,edit,rows=None,span=10.,before=False,batch=180,save=True,reverse=False):
    t=coverage(p,edit,span,reverse)
    start=time.monotonic()
    blk=posed_block(p,t,None if before else edit)
    if rows is None:rows=np.arange(len(p.F))
    print('scan',p.name,label,len(rows),'rows',len(t.ids),'V',[(len(x.edges),len(x.f))for x in t.surfaces],
          'untouched extra',np.sum(~t.changed[p.extra_iv].any(1)),len(p.extra_iv),flush=True)
    out=[];stats=[]
    now=time.monotonic()
    for j in range(0,len(rows),batch):
        sel=rows[j:j+batch]
        q,N,_=blk.transform(sel,fast=True)
        collect(t,out,sel,q)
        stats.append(np.stack([metrics(q,N,*s)for s in t.parts],1))
        if time.monotonic()-now>32.:
            print('progress',p.name,j+len(q),'seconds',round(time.monotonic()-start,1),'contacts',sum(len(x)for x in out),flush=True)
            now=time.monotonic()
    stats=np.vstack(stats)
    v=np.vstack(out)if out else np.empty((0,6),int)
    dist=length(p.b[v[:,1:3]].mean(1)-p.b[v[:,3:]].mean(1))
    keep=dist<(span if span>0 else 20.)
    if save:
        np.savez(OUT/f'{p.name}-{label}-scan.npz',stats=stats,samples=rows,rows=v[:,0],iv=v[:,1:],span=dist,mask=keep,
                 covered=t.ids,moved=np.flatnonzero(t.changed))
        if np.array_equal(rows,np.arange(len(p.F))):
            np.savez(OUT/f'{p.name}-{label}-raw.npz',stats=stats)
    print('done',p.name,label,'seconds',round(time.monotonic()-start,1),'cuts',int(keep.sum()),'rows',len(np.unique(v[keep,0])),
          'extra',np.sum(~keep),'inversions',stats[:,:,1].sum(0).astype(int).tolist(),'minP',stats[:,:,0].min(0).round(3),
          'min norm dot',stats[:,:,3].min(0).round(3),flush=True)
    if keep.any():
        for i,sel in enumerate(t.groups):
            touch=np.isin(v[keep,1:],np.unique(p.iv[sel])).any(1)
            if touch.any():print('cluster',i,'cut',touch.sum(),'rows',np.unique(v[keep,0][touch])[:12],flush=True)
    return SimpleNamespace(stats=stats,samples=rows,rows=v[:,0],iv=v[:,1:],span=dist)

def risks(p,label,cap=1400):
    base=np.load(OUT/f'{p.name}-base-raw.npz')['stats']
    motion=np.load(OUT/f'{p.name}-{label}-travel.npz')['travel']
    out=[p.risk,p.extra_rows]
    tests=[base]
    path=OUT/f'{p.name}-{label}-raw.npz'
    if path.exists():tests.append(np.load(path)['stats'])
    for i in range(motion.shape[1]):
        out.append(np.argsort(-motion[:,i])[:cap])
        for z in tests:
            out.append(np.argsort(z[:,i,0])[:cap])
            out.append(np.argsort(z[:,i,3])[:max(12,cap//3)])
            out.append(np.argsort(z[:,i,6])[:max(12,cap//3)])
    rows=np.unique(np.concatenate(out))
    return rows

def packed(p,label):
    return patch(p,W/label/p.actor/(label+'-'+p.side+'Digits.npz'))
if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('label')
    parser.add_argument('--control',action='store_true')
    parser.add_argument('--pack',action='store_true')
    parser.add_argument('--local',action='store_true')
    parser.add_argument('--count',type=int)
    parser.add_argument('--risk',type=int)
    parser.add_argument('--save',action='store_true')
    cfg=parser.parse_args()
    for who in cfg.who:
        for side in cfg.sides:
            p=read(who,side)
            label=cfg.label
            edit=packed(p,label)if cfg.pack else merge(p,label)
            rows=None
            if cfg.count:rows=np.linspace(0,len(p.F)-1,cfg.count,dtype=int)
            if cfg.risk:rows=risks(p,label,cfg.risk)
            if cfg.control:label+='-control'
            if cfg.local:label+='-local'
            if rows is not None:label+='-subset'
            collisions(p,label,edit,rows,0. if cfg.local else 10.,cfg.control,save=cfg.save or rows is None)
            del p
            gc.collect()
