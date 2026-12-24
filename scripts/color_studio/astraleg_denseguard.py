"""Check the exact edited surface in the exercise take and extreme motion windows."""
from astraleg_densecpu import *
from astraleg_densefit import saved,response
from elastic import diverse
from grounded import support


def inspect(a,side,group,tag):
    file=saved(tag,a,side,group)
    if not file.exists():return None
    d=dict(np.load(file))
    assert set(d)=={'ix','rawIndex','names','p','n'}
    assert np.array_equal(a.first[d['ix']],d['rawIndex'])
    assert (mask(a,side)[d['ix']]).all()
    assert np.max(a.p[d['ix'],1])<a.knee+.112
    assert 'descriptors'not in d
    d['cols']=np.array([a.names.index(n)for n in d['names']])
    return d


def stress(a,r,t,side,group,d,count):
    X=drivers(a,r,d['cols'])
    fields=d['p']*1000.
    amplitude=np.zeros(len(X))
    for i in range(0,len(X),64):
        v=response(X[i:i+64],fields)
        amplitude[i:i+len(v)]=np.sqrt(np.max(np.einsum('rvk,rvk->rv',v,v),axis=1))
    active=np.unique(groups(t,side,group)[0])
    risk=np.unique(np.clip(active[:,None]+np.arange(-4,5)[None],0,len(X)-1))
    choices=np.argsort(-amplitude)[:count]
    bundle=np.unique(np.r_[risk,choices,diverse(X,count)])
    return bundle,active,float(amplitude.max()),int(amplitude.argmax())


def sparse_net(a,ids):
    changed=np.zeros(len(a.p),bool)
    changed[ids]=True
    f=a.f[changed[a.f].any(1)]
    e=a.edges[changed[a.edges].any(1)]
    region=np.unique(np.r_[f.ravel(),e.ravel()])
    lut=np.full(len(a.p),-1)
    lut[region]=np.arange(len(region))
    bind=1000.*a.p[region]
    e=lut[e]
    f=lut[f]
    length=np.linalg.norm(bind[e[:,0]]-bind[e[:,1]],axis=1)
    allowed=(length>=1.5)&(length<40.)
    tri=bind[f]
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    good=area>2.5
    return region,e[allowed],f[good],length[allowed],area[good]


def measure(v,n,e,f,rest,area):
    length=np.linalg.norm(v[:,e[:,0]]-v[:,e[:,1]],axis=2)
    ratio=length/rest
    i,j,k=f.T
    t=np.cross(v[:,j]-v[:,i],v[:,k]-v[:,i])
    size=np.linalg.norm(t,axis=2)
    angle=(t*norm(n[:,i]+n[:,j]+n[:,k])).sum(-1)/size.clip(1.e-8)
    return np.column_stack([ratio.min(1),ratio.max(1),(ratio<.35).sum(1),(ratio>2.).sum(1),
        (angle<0.).sum(1),(angle<.7071).sum(1),(size/area<.10).sum(1),
        ((ratio-1.3).clip(0.)**2+(.69-ratio).clip(0.)**2).sum(1)])


def scores(S):
    return {'shortest':round(float(S[:,0].min()),5),'longest':round(float(S[:,1].max()),5),
        **{key:int(S[:,i].sum())for i,key in enumerate(('short','long','reverse','shading','collapse'),2)},
        'elastic':round(float(S[:,7].sum()),4)}


def tests(first,last,grid,m,w,labels,indices=None):
    base,after,dv,dn,low=[],[],[],[],[]
    for i in range(0,len(m),36):
        sl=slice(i,i+36)
        x,n=first.pose(m[sl],w[sl])
        y,g=last.pose(m[sl],w[sl])
        base.append(measure(x*1000.,n,*grid[1:]))
        after.append(measure(y*1000.,g,*grid[1:]))
        dv.append(1000.*np.linalg.norm(y-x,axis=2).max(1))
        dn.append(np.linalg.norm(n-g,axis=2).max(1))
        low.append(1000.*x[:,:,1].min(1))
    B,A,D,N=[np.concatenate(x)for x in (base,after,dv,dn)]
    summary=dict(frames=len(m),before=scores(B),after=scores(A),
        peakMm=round(float(D.max()),6),peakPose=str(labels[D.argmax()]),
        peakNormalDeg=round(float(np.rad2deg(2*np.arcsin(np.clip(N.max()*.5,0.,1.)))),4),
        lowMm=round(float(np.min(np.concatenate(low))),4))
    dif=A[:,2:7]-B[:,2:7]
    scores1=dif@np.array([3.,3.,4.,.25,4.])
    summary['worstChanges']=[dict(frame=str(labels[j]),delta=dif[j].astype(int).tolist())for j in np.argsort(-scores1)[:7]if scores1[j]>0.]
    if indices is not None:
        summary['sourceBefore']=scores(B[indices])
        summary['sourceAfter']=scores(A[indices])
    print('frame count',len(m),'peak',summary['peakMm'],'normal',summary['peakNormalDeg'],'before',list(summary['before'].values()),
          'after',list(summary['after'].values()),'worst',summary['worstChanges'][:1],flush=True)
    return summary


def floor(a,side,d,m,w,L):
    chosen=mask(a,side)&(a.p[:,1]<.052)
    ids=np.flatnonzero(chosen)
    z0=a.head(side+'Foot')[2]
    z1=a.head(side+'ToeBase')[2]
    z=a.p[ids,2]
    groups={'heel':z<z0+.022,'ball':(z>z1-.036)&(z<z1+.026),'tips':z>=z1+.026}
    lut=np.full(len(a.p),-1)
    lut[ids]=np.arange(len(ids))
    valid=chosen[d['ix']]
    cols=lut[d['ix'][valid]]
    body=Quick(a,ids)
    moving=Live(a,d['ix'][valid])
    info={}
    for i in range(0,len(m),120):
        sl=slice(i,i+120)
        clip=L[i].split('/')[-2]
        dst=body.fast(m[sl],w[sl])
        q,R=moving.pose(m[sl],w[sl],maps=True)
        delta=response(w[sl][:,d['cols']],d['p'][:,valid])
        dx=np.einsum('rvij,rvj->rvi',R,delta)
        dst[:,cols]=q
        src=dst.copy()
        src[:,cols]-=dx
        loaded=src[:,:,1].min(1)
        shift=np.max(np.abs(loaded-dst[:,:,1].min(1)))*1.e3
        guard=float(np.min(src[:,cols,1]-loaded[:,None])*1.e3)
        result=dict(changeMm=float(shift),closestEditAboveLowMm=round(guard,5))
        for name,subset in groups.items():
            old=support(src[:,subset].astype(float))
            new=support(dst[:,subset].astype(float))
            result[name+'Mm']=round(float(np.linalg.norm(old-new,axis=1).max()*1.e3),7)
        info[clip]=result
    print('floor mm',max(v['changeMm']for v in info.values()),'closest changed mm',
        min(v['closestEditAboveLowMm']for v in info.values()),'weighted support mm',
        max(v[k+'Mm']for k in groups for v in info.values()),flush=True)
    return info


def guard(a,r,t,film,side,group,opt):
    d=inspect(a,side,group,opt.tag)
    if not d:return
    start=time.monotonic()
    m,w,L=film
    grid=sparse_net(a,d['ix'])
    first=Live(a,grid[0],True)
    apply_patch(a,saved(opt.tag,a,side,group))
    last=Live(a,grid[0],True)
    rows,old,maxmm,where=stress(a,r,t,side,group,d,opt.count)
    print(a.who,side,group,'modified',len(d['ix']),'keys',len(d['cols']),'peak dense',round(maxmm,4),'at',where,flush=True)
    result=dict(actor=a.who,side=side,region=group,base=TAG[a.who],source=opt.tag,changed=len(d['ix']),
        keys=d['names'].tolist(),minY=float(a.p[d['ix'],1].min()),maxY=float(a.p[d['ix'],1].max()),
        densePeakMaterialMm=round(maxmm,6),densePeakPose=int(where))
    if not opt.skipfilm:result['shot']=tests(first,last,grid,m,w,L)
    result['extremes']=tests(first,last,grid,*motion(a,r,rows),rows,np.isin(rows,old))
    if opt.floor and group=='Foot':
        result['floor']=floor(a,side,d,m,w,L)
    result['seconds']=round(time.monotonic()-start,3)
    target=folder(opt.out or opt.tag,a.who)/f'legAstraDense{side}{group}Guard.json'
    target.write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=parse()
    parser.add_argument('tag')
    parser.add_argument('--out')
    parser.add_argument('--count',type=int,default=90)
    parser.add_argument('--floor',action='store_true')
    parser.add_argument('--skipfilm',action='store_true')
    opt=parser.parse_args()
    for who in opt.who:
        a,r=asset(who)
        t=table(who)
        film=take_data(a,'staged34')
        for group in opt.group:
            for side in opt.side:guard(a,r,t,film,side,group,opt)
        del a,r,t,film
        gc.collect()
