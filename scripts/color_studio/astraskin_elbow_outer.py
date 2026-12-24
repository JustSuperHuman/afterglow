"""Compare the biceps forms on corresponding elbow trajectories in isolation."""
from astraskin_elbow_scan import *

def alternate(p,label,scale=1.):
    ans=SimpleNamespace(**vars(p))
    ans.field=p.field.copy();ans.shade=p.shade.copy()
    for tag,w in [(BASE[p.actor],-1.),(label,scale)]:
        if tag=='high152':continue
        src=W/'work'/tag/p.actor/f'{tag}-{p.side}ArmForm.npz'
        d=np.load(src)
        _,i,j=np.intersect1d(p.ids,d['ix'],return_indices=True)
        assert np.array_equal(p.raw[i],d['rawIndex'][j])
        assert set(d['names']).issubset(p.active)
        rows=[list(p.active).index(k)for k in d['names']]
        ans.field[np.ix_(rows,i)]+=w*d['p'][:,j]
        ans.shade[np.ix_(rows,i)]+=w*d['n'][:,j]
    return ans

def domain(p):
    s=p.offset[:,0]
    f=p.f
    A=f[(s[f]<-73.).all(1)]
    B=f[(s[f]>92.).all(1)]
    ids=np.unique(np.r_[A.ravel(),B.ravel()])
    lut=np.full(p.n,-1,np.int32);lut[ids]=np.arange(len(ids))
    a=lut[A];b=lut[B]
    targets=[Surface(p.b[ids],a,edges(b)),Surface(p.b[ids],b,edges(a))]
    return SimpleNamespace(ids=ids,index=lut,surfaces=targets)

def gaps(p,t,q,v):
    offset=p.offset[t.ids]
    spacing=np.full(len(q),100.)
    for j,target in enumerate(t.surfaces):
        use=np.unique(target.edges)
        x=offset[use,0]*(1 if j==0 else -1)
        use=use[(x>=112.)&(x<180.)]
        m=q[:,use]
        hit=nearest_surface(q,target.f,target.nodes,m)
        for c in range(len(q)):
            good=hit[c,:,0]<0.
            if not good.any():continue
            pt=m[c,good]-hit[c,good,1:]*hit[c,good,:1]
            names=np.unique(target.f)
            ids=names[cKDTree(q[c,names]).query(pt)[1]]
            along=offset[ids,0]*(-1 if j==0 else 1)
            filtered=(along>103.)&(along<175.)
            value=hit[c,good,0][filtered]
            if len(value):spacing[c]=min(spacing[c],value.min())
    return np.maximum(0.,-spacing)

def broad(p,t,known=True):
    table=np.load(OUT/f'{p.name}-base-screen.npz')
    extra=table['rows'][table['span']>250.]
    rows=np.unique(np.r_[extra,np.flatnonzero(p.theta[:p.dense]>=119.),np.arange(p.dense,p.dense+p.staged),p.axis])
    block=Poses(p,t.ids)
    out=[]
    for k in range(0,len(rows),126):
        r=rows[k:k+126]
        q=block.transform(r,fast=True,normals=False)[0]
        collect(t,out,r,q)
    if out:
        val=np.concatenate(out)
        span=length(p.b[val[:,1:3]].mean(1)-p.b[val[:,3:]].mean(1))
        return np.unique(np.r_[extra,val[span>240.,0]])if known else np.unique(val[span>240.,0])
    return np.unique(extra)if known else np.empty(0,int)
def comparison(p,fast=False):
    tic=time.monotonic()
    t=domain(p)
    d=np.load(OUT/f'{p.name}-base-screen.npz')
    rows=np.unique(d['rows'][d['span']>250.]) if fast else broad(p,t)
    print(p.name,len(rows),'outer rows','elapsed',round(time.monotonic()-tic,2),flush=True)
    if not len(rows):return
    labels=np.array([source_name(p,k)for k in rows])
    fields={}
    poses={}
    for tag in ['high152','curve164','curve166']:
        z=alternate(p,tag)if tag!=BASE[p.actor] else p
        q=Poses(z,t.ids).transform(rows,fast=True,normals=False)[0]
        poses[tag]=q
        out=[];collect(t,out,rows,q)
        points=np.vstack(out)if out else np.empty((0,6),int)
        r=points[:,0];iv=points[:,1:]
        distance=length(p.b[iv[:,:2]].mean(1)-p.b[iv[:,2:]].mean(1))
        keep=distance>240.
        iv=iv[keep];r=r[keep]
        fields[tag]=np.bincount(np.searchsorted(rows,r),minlength=len(rows))
        if len(r):
            hot=np.unique(iv);up=hot[p.offset[hot,0]<0.]
            dx=length(q-poses['high152'])
            a=dx[:,t.index[up]]
            print(tag,'cut',len(r),'affected',len(np.unique(r)),'up',len(up),'center',p.b[up].mean(0).round(1),
                  'range',p.b[up].min(0).round(1),p.b[up].max(0).round(1),'delta',round(float(a.max()),3),flush=True)
            np.savez(OUT/f'{p.name}-{tag}-outer.npz',rows=r,iv=p.raw[iv],ix=p.ids[iv],b=p.b[iv],span=distance[keep],
                     samples=rows,labels=labels,affected=p.raw[up],welded=p.ids[up],bind=p.b[up],delta=a)
        else:print(tag,'clear',flush=True)
    for tag in ['curve164','curve166']:
        control=poses['high152']
        low=np.zeros(len(rows));high=np.ones(len(rows))
        for iteration in range(9):
            mid=.5*(low+high)
            u=control+(poses[tag]-control)*mid[:,None,None]
            val=sum(s.count(u)for s in t.surfaces)
            low=np.where(val==0,mid,low);high=np.where(val!=0,mid,high)
        fields['safe'+tag[-3:]]=np.where(fields[tag]==0,1.,low)
    for tag in ['curve164','curve166']:
        fields['depth'+tag[-3:]]=gaps(p,t,poses[tag],rows)
    for i,r in enumerate(rows):
        print(f'{r:5d} {labels[i]:<30}',' '.join(str(int(v[i]))if v.dtype.kind in 'ui'else str(round(float(v[i]),3)) for v in fields.values()),flush=True)
    np.savez(OUT/f'{p.name}-outer-comparison.npz',samples=rows,labels=labels,**fields)
if __name__=='__main__':
    for side in SIDES:
        p=read(PAIR[0],side)
        if '--extend' in sys.argv:
            t=domain(p)
            test=['curve166','curve164'] if len(sys.argv)<=2 else sys.argv[2:]
            for label in test:
                rows=broad(alternate(p,label),t,False)
                print(side,label,len(rows),'affected rows',rows.tolist()[:90],flush=True)
                np.save(OUT/f'{p.name}-{label}-extended.npy',rows)
        else:comparison(p,fast='--fast' in sys.argv)
