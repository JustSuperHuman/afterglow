"""Isolated CPU set181 shoulder and upper-arm capture on the unbaked figure177 order."""
from astraskin_elbow_current import *
from numba import njit,prange
OUT=W/'skinAstraUpperQA'
OUT.mkdir(exist_ok=True)
ACTOR=PAIR[0]
EL='skinAstraElbowBest'

def combined(bank='set181'):
    merged=bank=='set197'
    a=figure(ACTOR,'build190'if merged else 'figure177')
    for side in SIDES:
        src=W/EL/ACTOR/(EL+'-'+side+'Elbow.npz')
        a.merged.append(hashlib.sha256(src.read_bytes()).hexdigest())
        if merged:
            y=W/'work/build190'/ACTOR/src.name
            assert hashlib.sha256(y.read_bytes()).hexdigest()==a.merged[-1]
        else:apply_patch(a,src)
    return a

def capture(a,lib,side,tag='set181'):
    sign=1 if side=='Left'else -1
    joint=a.idx[side+'Arm']
    anchor=a.idx['Spine2']
    center=1000.*a.jp[joint]
    p=region(a,'Shoulder',side)
    x,y,z=p.p.T
    sel=(x*sign>89.)&(x*sign<390.)&(y>1212.)&(p.vertices>=a.offsets[1])&(p.vertices<a.offsets[4])
    ids=p.ix[sel];raw=a.first[ids]
    lut=np.full(len(a.p),-1,np.int32);lut[ids]=np.arange(len(ids))
    f=lut[a.f];f=f[(f>=0).all(1)]
    b=a.p[ids]*1000.
    allow=control_names(a,'Shoulder',side)
    allnames=list(dict.fromkeys(list(allow)+list(p.names)))
    names=[a.names.index(k)for k in allnames]
    active=np.zeros(len(a.names),bool)
    data=[a.morphs(kind)[:,ids].astype('f')for kind in ['POSITION','NORMAL']]
    for field in data:active|=np.any(field!=0.,axis=(1,2))
    active[names]=True
    fields=np.flatnonzero(active);cols=np.searchsorted(fields,names)
    keyvals=a.J[raw].astype(int);w=a.W[raw].astype('f')
    keyvals[w==0.]=joint
    joints,j=np.unique(keyvals,return_inverse=True)
    j=j.reshape(w.shape)
    clock=lib.clock
    n=len(clock.store)
    labels=np.array([clock.name(i)for i in range(n)])
    slices=[];weights=[];origins=[];frames=[];angle=[]
    def add(m,coefs):
        M=np.linalg.inv(m[:,anchor,None])@m
        slices.append(M[:,joints].astype('f'));weights.append(coefs[:,fields].astype('f'))
        arm=M[:,joint]
        pt=arm[:,:3,:3]@center+1000.*arm[:,:3,3]
        T=arm[:,:3,:3]
        deg=np.rad2deg(np.arccos(np.clip(-T[:,1,0]*sign,-1.,1.)))
        origins.append(pt.astype('f'));frames.append(T.astype('f'));angle.append(deg)
    for k in range(0,n,1300):
        sl=slice(k,k+1300)
        m=clock.matrices(sl)
        add(m,complete_weights(a,m,clock.coefs(sl),clock.spec['shapes']))
    add(lib.m,lib.w)
    theta=np.concatenate(angle)
    source='build190-set197-all197'if tag=='set197'else 'figure177-set181-mini181'
    src=np.load(W/'metrics'/f'{ACTOR}-{source}.npz')
    pairs=src['parts'][src['pair']]
    involved=np.isin(pairs,[side[0]+'upper',side[0]+'shoulder'])
    index=np.full(len(a.P),-1,np.int32);index[raw]=np.arange(len(raw))
    iv=index[src['iv']]
    bound=184. if tag=='set197'else 150.
    local=(iv>=0).all(1)&involved.any(1)&(src['span']<bound)
    missing=(~local)&involved.any(1)&(src['span']<bound)
    if missing.any():print('beyond proximal arm',side,int(missing.sum()),np.unique(src['rows'][missing])[:26],flush=True)
    exterior=np.unique(src['rows'][involved.any(1)&(src['span']>=bound)])
    r=src['rows'][local]
    names_j=np.asarray(a.joints)[joints]
    print(side,len(ids),len(f),len(fields),names_j.tolist(),flush=True)
    print('contacts',len(r),len(np.unique(r)),'shared',np.isin(r,exterior).sum(),np.isin(np.unique(r),exterior).sum(),flush=True)
    np.savez(OUT/f'{side}-{tag}.npz',actor=ACTOR,side=side,b=b.astype(float),ids=ids,raw=raw,f=f,
             normal=a.N[raw].astype('f'),j=j.astype(np.int32),w=w,d=a.D[raw].astype('f'),joints=joints,joint_names=names_j,
             pivot=center,sign=sign,mask=p.mask[sel],names=allnames,cols=cols,allowed=len(allow),active=np.asarray(a.names)[fields],
             field=data[0][fields],shade=data[1][fields],mat=np.concatenate(slices),weights=np.concatenate(weights),
             pt=np.concatenate(origins),T=np.concatenate(frames),theta=theta,bankLabels=labels,labels=lib.labels,
             dense=n,staged=lib.staged,hinge=n+lib.h,angles=lib.angles,iv=iv[local],rows=r,span=src['span'][local],
             exterior=exterior,source=a.merged)
def upper(side,tag='set181',keys='pure'):
    with np.load(OUT/f'{side}-{tag}.npz')as data:p=SimpleNamespace(**dict(data))
    p.actor=ACTOR;p.side=side
    for key in ['sign','dense','staged','hinge','allowed']:setattr(p,key,int(getattr(p,key)))
    p.allnames=p.names;p.allcols=p.cols
    if keys=='pure':sel=np.arange(p.allowed)
    elif keys=='response':sel=np.flatnonzero([i<p.allowed or str(k).startswith('Response')for i,k in enumerate(p.names)])
    else:sel=np.arange(len(p.names))
    p.names=p.names[sel];p.cols=p.cols[sel]
    p.F=p.weights[:,p.cols].astype(float)
    p.name='mr-color-'+side+'-upper-'+tag;p.n=len(p.b)
    p.offset=(p.b-p.pivot)*[p.sign,1.,1.]
    p.film=np.arange(p.dense,p.hinge)
    p.axis=np.arange(p.hinge,len(p.F))
    p.rawkeys=keys;p.risk=np.unique(p.rows);p.focus=np.unique(p.iv)
    return p

@njit(cache=True,parallel=True)
def sparse_sign(q,n,f,area):
    res=np.empty((len(q),len(f)),np.float32)
    cos=np.empty_like(res)
    for t in prange(len(q)):
        x=q[t];y=n[t]
        for r in range(len(f)):
            i,j,k=f[r,0],f[r,1],f[r,2]
            a=x[j,0]-x[i,0];b=x[j,1]-x[i,1];c=x[j,2]-x[i,2]
            d=x[k,0]-x[i,0];e=x[k,1]-x[i,1];g=x[k,2]-x[i,2]
            u=b*g-c*e;v=c*d-a*g;w=a*e-b*d
            na=y[i,0]+y[j,0]+y[k,0];nb=y[i,1]+y[j,1]+y[k,1];nc=y[i,2]+y[j,2]+y[k,2]
            proj=(na*u+nb*v+nc*w)/np.sqrt(max(na*na+nb*nb+nc*nc,1.e-12))
            res[t,r]=proj/area[r]
            cos[t,r]=proj/np.sqrt(max(u*u+v*v+w*w,1.e-12))
    return res,cos

def proportion(p,rows,angles):
    labels=p.bankLabels[np.minimum(rows,p.dense-1)]
    print('worst',rows[angles.argmin()],labels[angles.argmin()],float(angles.min()),flush=True)
def gather(p,label='base',edit=None,rows=None):
    if rows is None:rows=np.arange(len(p.F))
    start=time.monotonic()
    t=SimpleNamespace(ids=np.arange(p.n),index=np.arange(p.n))
    blk=posed_block(p,t,edit)
    f,area=tables(p)[2:]
    compact=[]
    seen=[];last=start
    for j in range(0,len(rows),124):
        r=rows[j:j+124]
        q,n,_=blk.transform(r,fast=True)
        ratio,cos=sparse_sign(q,n,f,area)
        low,u=np.where((ratio<.145)|(cos<.31))
        compact.append(np.stack([r[low],u,ratio[low,u],cos[low,u]],1))
        seen.append(np.stack([ratio.min(1),cos.min(1),(ratio<0).sum(1)],1))
        if time.monotonic()-last>32.:
            print(p.side,'rows',j,'neg',int(np.vstack(seen)[:,2].sum()),'elapsed',round(time.monotonic()-start,2),flush=True)
            last=time.monotonic()
    data=np.vstack(compact);stats=np.vstack(seen)
    x=data[:,0].astype(int);u=data[:,1].astype(int)
    np.savez(OUT/f'{p.name}-{label}-signed.npz',r=x,tri=u,ratio=data[:,2],cos=data[:,3],samples=rows,stats=stats)
    print(p.side,label,'time',round(time.monotonic()-start,2),'min',stats.min(0).round(4),flush=True)
    for threshold in (0.,.075,.14):
        use=data[:,2]<threshold
        z=p.b[f[u[use]]]
        if not use.any():continue
        print('ratio<',threshold,'n',int(use.sum()),'rows',len(np.unique(x[use])),'faces',len(np.unique(u[use])),
              'film',int((x[use]>=p.dense).sum()),'range',z.min((0,1)).round(1),z.max((0,1)).round(1),flush=True)
    proportion(p,rows,stats[:,0])
if __name__=='__main__':
    options=select_arguments()
    options.add_argument('--capture',action='store_true')
    options.add_argument('--sign',action='store_true')
    options.add_argument('--tag',default='set181')
    args=options.parse_args()
    if args.capture:
        a=combined(args.tag)
        lib=library(a,args.tag)
        for side in args.sides:capture(a,lib,side,args.tag)
        del a,lib
        gc.collect()
    if args.sign:
        for side in args.sides:
            p=upper(side,args.tag)
            gather(p)
            del p
            gc.collect()
