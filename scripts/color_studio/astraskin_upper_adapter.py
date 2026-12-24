"""Small independent entry point for the proximal arm / axillary response solve.

Pass the current *unbaked* ready() model, with any preceding patches already
applied in memory. No dependency on the original Mr cap corrections. The code
does not start a fit, create production files or update a model on import.
"""
from astraskin_upper_fit import *
from astraskin_digit_finish import shade

def capture_arm(a,side,bank,metrics,span=38.,keys='all',library_override=None,extra_rows=(),envelope=(-113.,210.,-259.,120.)):
    """Read one side in the upper-spine frame and map the exact raw benchmark pairs."""
    raw=library(a,bank)if library_override is None else library_override
    clock=raw.clock
    sign=1 if side=='Left'else -1
    arm=a.idx[side+'Arm'];chest=a.idx['Spine2']
    center=a.jp[arm]*1000.
    area=region(a,'Shoulder',side)
    x,y,z=((area.p-center)*[sign,1.,1.]).T
    a0,a1,b0,b1=envelope
    sel=(x>a0)&(x<a1)&(y>b0)&(y<b1)&(area.vertices>=a.offsets[1])&(area.vertices<a.offsets[4])
    ids=area.ix[sel];first=a.first[ids]
    lookup=np.full(len(a.p),-1,np.int32);lookup[ids]=np.arange(len(ids))
    f=lookup[a.f];f=f[(f>=0).all(1)]
    b=a.p[ids]*1000.
    allow=control_names(a,'Shoulder',side)
    target=list(dict.fromkeys(allow+(list(area.names)if keys=='all'else [])))
    columns=[a.names.index(k)for k in target]
    data=[a.morphs(kind)[:,ids].astype('f')for kind in ('POSITION','NORMAL')]
    active=np.any(data[0]!=0.,axis=(1,2))|np.any(data[1]!=0.,axis=(1,2))
    active[columns]=True;fields=np.flatnonzero(active)
    cols=np.searchsorted(fields,columns)
    joints=a.J[first].astype(int);w=a.W[first].astype('f');joints[w==0.]=arm
    bones,inv=np.unique(joints,return_inverse=True)
    n=len(clock.store)
    matrices=[];weights=[]
    def add(M,W0):
        matrices.append((np.linalg.inv(M[:,chest,None])@M[:,bones]).astype('f'))
        weights.append(W0[:,fields].astype('f'))
    for k in range(0,n,1200):
        sl=slice(k,k+1200);m=clock.matrices(sl)
        add(m,complete_weights(a,m,clock.coefs(sl),clock.spec['shapes']))
    add(raw.m,raw.w)
    K=np.concatenate(weights)
    with np.load(metrics)as src:
        pairs=src['parts'][src['pair']]
        index=np.full(len(a.P),-1,np.int32);index[first]=np.arange(len(first))
        index=index[a.first[a.welded]]
        iv=index[src['iv']]
        zone=np.isin(pairs,[side[0]+'upper',side[0]+'shoulder']).any(1)
        targetpairs=zone&(src['span']<span)
        ok=targetpairs&(iv>=0).all(1)
        absent=targetpairs&~ok
        if absent.any():print('outside proximal window',np.unique(src['rows'][absent])[:25],flush=True)
        rows=src['rows'][ok];iv=iv[ok]
        other=np.unique(src['rows'][zone&~ok])
        lengths=src['span'][ok]
    risky=np.unique(np.r_[rows,np.asarray(extra_rows,int)])
    p=SimpleNamespace(actor=a.who,side=side,sign=sign,name=a.who+'-'+side+'-isolated',bank=bank,ids=ids,raw=first,
        b=b.astype(float),offset=(b-center)*[sign,1.,1.],pivot=center,n=len(ids),f=f,normal=a.N[first].astype('f'),
        joint_names=np.asarray(a.joints)[bones],j=inv.reshape(joints.shape).astype(np.int32),w=w,d=a.D[first].astype('f'),
        names=np.asarray(target),active=np.asarray(a.names)[fields],allowed=len(allow),cols=cols,field=data[0][fields],shade=data[1][fields],
        mat=np.concatenate(matrices),weights=K,F=K[:,cols].astype(float),dense=n,staged=raw.staged,hinge=n+raw.h,
        film=np.arange(n,n+raw.h),axis=np.arange(n+raw.h,len(K)),labels=np.asarray(raw.labels),rows=rows,iv=iv,span=lengths,
        risk=risky,focus=np.unique(iv),exterior=other)
    print(p.actor,p.side,'samples',len(K),'hits',len(rows),'rows',len(risky),'keys',len(target),flush=True)
    return p

def tune(**overrides):
    base=dict(rings=4,hold=18.,ridge=.0026,prior=.0058,focus=.14,hinge=.30,owner=True,
              stretch=5.4,bend=25.,area=.084,cosine=.112,margin=.031,local=.014,near=18.,
              floor=.19,upper=2.20,edge=8.,slack=.00135,rounds=10,maxiter=142,drop=.80,
              coverage=.051,minsafe=.047,bound=38.,core=.23,corner=.115,profile=1)
    base.update(overrides)
    return options(base)
def candidate_rows(p,film=True,extra=(),dense_sample=72):
    near=np.clip(p.risk[:,None]+np.arange(-3,4),0,p.dense-1).ravel()
    stage=p.film[:p.staged]if film else p.film[::13]
    return np.unique(np.r_[near,p.axis,stage,np.linspace(0,p.dense-1,dense_sample,dtype=int),np.asarray(extra,int)])
def evaluate_arm(p,edit=None,rows=None,span=38.,edge_guard=.115,ratio_guard=.051,dense=False):
    """CPU check. At dense=True checks every sample. Measures every projected face
    with arm influence and all contacts in this local region below span mm."""
    if rows is None:rows=np.arange(len(p.F))if dense else candidate_rows(p)
    rows=np.asarray(rows,int)
    t=SimpleNamespace(ids=np.arange(p.n),index=np.arange(p.n),surfaces=[Surface(p.b,p.f)])
    if dense and edit is not None:
        sel=np.zeros(p.n,bool);sel[edit.ids]=np.any(edit.d!=0.,axis=(0,2))
        e=edges(p.f);fr=sel[p.f].any(1);er=sel[e].any(1)
        t.surfaces=[Surface(p.b,p.f,e[er]),Reverse(p.b,p.f[fr],e[~er])]
    block=posed_block(p,t,edit)
    f,area=tables(p)[2:];zone=arm_weights(p)[f].max(1)>edge_guard
    records=[];weak=[];metrics0=[];start=time.monotonic()
    for j in range(0,len(rows),140):
        grp=rows[j:j+140]
        q,n,_=block.transform(grp,fast=True)
        ratio,cos=sparse_sign(q,n,f,area)
        a,b=np.where(((ratio<ratio_guard)|(cos<.09))&zone)
        weak.append(np.c_[grp[a],b])
        metrics0.append(np.stack([ratio[:,zone].min(1),cos[:,zone].min(1),(ratio[:,zone]<0.).sum(1)],1))
        collect(t,records,grp,q)
    stats=np.concatenate(metrics0);bad=np.concatenate(weak)
    contact=np.concatenate(records)if records else np.empty((0,6),int)
    iv=contact[:,1:];d=length(p.b[iv[:,:2]].mean(1)-p.b[iv[:,2:]].mean(1))
    local=d<span
    print('audit',p.side,len(rows),'cuts',int(local.sum()),'longer',int((~local).sum()),'inverted',int(stats[:,2].sum()),
          'ratio',round(float(stats[:,0].min()),5),'sample',int(rows[stats[:,0].argmin()]),'seconds',round(time.monotonic()-start,2),flush=True)
    return SimpleNamespace(samples=rows,stats=stats,rows=contact[local,0],iv=iv[local],span=d[local],weak=bad[:,0],
                           faces=bad[:,1],allhits=contact,allspan=d)
def solve_arm(p,proof,opt=None,extra_ids=(),extra_rows=(),mobility=None,shade_strength=.66):
    o=opt or tune()
    focus=np.unique(np.r_[p.focus,proof.iv.ravel(),p.f[proof.faces].ravel(),np.asarray(extra_ids,int)])
    if not len(focus):return None
    film=p.film[:p.staged]
    rows=np.unique(np.r_[p.risk,proof.weak,proof.rows,film[diverse(p.F[film],55)],p.axis[::7],np.asarray(extra_rows,int)])
    s=posed(p,subset(p,focus,o.rings),rows)
    s.p=p;s.offset=p.offset[s.ids];s.omega=arm_weights(p)[s.ids].astype(float)
    field=step((arm_weights(p)-o.corner)/(o.core-o.corner))if mobility is None else np.asarray(mobility,float)
    s.mobility=field[s.ids];s.padding=(s.h>o.rings)|(s.mobility<1.e-3);s.fr=~s.padding[s.f].all(1)
    s.q=s.q.astype(float);s.n=s.n.astype(float);s.R=s.R.astype(float)
    s.old=s.q.copy();s.d0=np.zeros((len(p.names),len(s.b),3));s.base=None
    i,j=s.edges.T;s.length=length(s.b[i]-s.b[j]);s.ratio0=length(s.q[:,i]-s.q[:,j])/s.length
    a,b,c=s.f.T;s.area=length(np.cross(s.b[b]-s.b[a],s.b[c]-s.b[a]))
    delta=solve_fit(p,s,o)
    keep=np.any(abs(delta)>1.e-7,axis=(0,2))
    if not np.any(keep):return None
    base=SimpleNamespace(ids=s.ids[keep],d=delta[:,keep])
    if shade_strength:
        asset=shade(p,base,strength=shade_strength,limit=.094,unit=.159,hold=.46,ridge=.0024)
        asset.dn*=field[asset.ids,None]
    else:asset=SimpleNamespace(ids=base.ids,d=base.d,dn=base.d*0.)
    peak=travel(p,asset.d)
    print('preskin mm',np.round([peak[:p.dense].max(),peak[film].max(),peak[p.axis].max()],4),flush=True)
    return asset
def write_arm(p,asset,dest):
    """Explicit path only. Re-opens payload and checks its unbaked addressing."""
    dest=Path(dest)
    assert not dest.exists()and dest.suffix=='.npz'
    keep=(np.max(abs(asset.d),axis=(0,2))>1.e-7)|(np.max(abs(asset.dn),axis=(0,2))>2.e-7)
    ids=asset.ids[keep]
    dest.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dest,ix=p.ids[ids],rawIndex=p.raw[ids],names=p.names,
                        p=(asset.d[:,keep]*.001).astype('f'),n=asset.dn[:,keep].astype('f'))
    return patch(p,dest)
