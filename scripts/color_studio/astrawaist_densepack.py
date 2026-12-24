"""Merge local motion layers and follow the changed curvature with custom normals."""
from astrawaist_denseverify import *
from smooth_light import face_normal

torch.set_num_threads(2)
set_num_threads(2)


def training(a,r,t,F,G,o):
    M,C,L=battery(a)
    old=archive(path(a.who))
    ri=old['rows'][old['bound']<=105.]
    risk=np.unique(ri)
    counts=np.bincount(ri,minlength=len(G))
    bank=C[:,t.cols].astype(float)
    eye=np.eye(len(t.cols))
    prior=F.T@F/len(F)*o.hold+G.T@G/len(G)+.65*bank.T@bank/len(bank)+eye*.00064
    e,H=np.linalg.eigh(prior)
    X=H/np.sqrt(e[None,:])
    Y=(G@X).astype('f')
    damaged=sample(Y,risk,o.hot,1.+counts**.36)
    coverage=sample(Y,np.arange(0,len(G),7),o.cover)
    which=np.unique(np.r_[damaged,coverage])
    hot=np.isin(which,risk)
    p,c=read(a,r,which)
    special=diverse((bank@X).astype('f'),o.guards)
    M=np.concatenate([p,M[special]])
    C=np.concatenate([c,C[special]])
    weights=np.r_[np.where(hot,1.,.51),np.full(len(special),.4)]
    return M,C,weights,bank


def normal_target(s,t,faces,m,c,o):
    R0=dual_skin(tensor(m[:,:,:3,:]),tensor(quat(m[:,:,:3,:3])),s.j,s.w,s.d)
    R=R0[...,:3]
    U=tensor(c)
    V=U[:,t.cols]
    q=s.p+(U@s.fields[0]).view(len(m),-1,3)
    n=s.n+(U@s.fields[1]).view(len(m),-1,3)
    old=face_normal((mul3(R,q)+R0[...,3])*1000.,faces)[:,t.loc]
    delta=(V@t.pmat).view(len(m),-1,3)
    q[:,t.loc]+=delta
    G=face_normal((mul3(R,q)+R0[...,3])*1000.,faces)[:,t.loc]
    R=R[:,t.loc]
    A=mul3(R,n[:,t.loc])
    N=unit(A)
    # Crossings in the previous surface can invert an area-weighted normal.
    # Where it disagrees strongly with authored shading, trust the corrected
    # area and the custom shading rather than transporting an inverted offset.
    similarity=dot(old,N)[...,None]
    confidence=((similarity-.30)/.65).clamp(0.,1.)
    movement=(G-old).norm(dim=-1,keepdim=True)
    live=(delta.norm(dim=-1,keepdim=True)*1270.+movement*6.).clamp(0.,1.)
    shift=G-N+.64*confidence*(N-old)
    strength=o.blend*live
    goal=unit(N+strength*shift)
    # Map the desired tangent change back to the unposed control coordinates.
    # A damped inverse remains bounded under nearly opposite skin rotations.
    target=goal*A.norm(dim=-1,keepdim=True)-A
    H=R.transpose(-1,-2)
    inv=H@R+.031*torch.eye(3)
    corr=torch.linalg.solve(inv,mul3(H,target)[...,None])[...,0]
    return to_np(corr)


def shading(a,t,F,G,r,o):
    p=measure_patch(a,t,0.,False)
    s=Skin(a,p.ix)
    faces=indices(p.full)
    t.loc=indices(p.lut[t.ix])
    t.pmat=tensor(t.p).flatten(1)
    m,c,wt,bank=training(a,r,t,F,G,o)
    X=c[:,t.cols].astype(float)
    total=np.zeros((len(t.cols),len(t.ix)*3))
    start=time.monotonic()
    print('normal fit',len(X),'samples',p.n,'material vertices',flush=True)
    for begin in range(0,len(X),24):
        sl=slice(begin,begin+24)
        target=normal_target(s,t,faces,m[sl],c[sl],o)
        total+=(X[sl].T*wt[sl])@target.reshape(len(target),-1)
    regular=G.T@G/len(G)*.115+bank.T@bank/len(bank)*.55+F.T@F/len(F)*o.hold
    lhs=(X.T*wt)@X+wt.sum()*(regular+np.eye(len(t.cols))*o.ridge)
    dn=np.linalg.solve(lhs,total).reshape(t.n.shape)
    size=np.linalg.norm(dn,axis=-1).max(0)
    dn*=np.minimum(1.,o.maxnormal/size.clip(.0001))[None,:,None]
    dn=lock(F,G,dn,o.light,True)
    print('normal keys',np.round(np.percentile(size,[50,90,100]),4),'time',round(time.monotonic()-start,1),flush=True)
    return dn.astype('f')


def clean(t,F,G,o):
    snapped=lock(F,G,t.p*1000.,o.shot,True)
    p=snapped*.001
    n=t.n.copy()
    p[np.max(np.abs(p),axis=-1)<o.minmm*.001]=0.
    n[np.max(np.abs(n),axis=-1)<o.minrad]=0.
    keys=np.any((p!=0.)|(n!=0.),axis=(1,2))
    live=np.any((p!=0.)|(n!=0.),axis=(0,2))
    print('sparse slots',np.any(p!=0.,axis=2).sum(),np.any(n!=0.,axis=2).sum(),
          'of',int(keys.sum()*live.sum()),flush=True)
    return SimpleNamespace(ix=t.ix[live],cols=np.array(t.cols)[keys].tolist(),names=np.array(t.names)[keys].tolist(),
         added=t.added,p=p[keys][:,live].astype('f'),n=n[keys][:,live].astype('f'))


def publish_trial(a,t,folder,tag):
    if t.added:
        new={r['shape']:r for r in a.features}
        desc=[new[k] for k in t.added]
        zero=np.zeros((len(desc),0,3),np.float32)
        ix=np.empty(0,int)
        np.savez_compressed(folder/f'02-{tag}-supports.npz',ix=ix,rawIndex=ix,names=t.added,
                            descriptors=json.dumps(desc),p=zero,n=zero)
    assert np.all(boundary(a)[t.ix])
    where=folder/(tag+'-Crease.npz')
    np.savez_compressed(where,ix=t.ix,rawIndex=a.first[t.ix],p=t.p,n=t.n,names=t.names)
    print('trial',where,'bytes',where.stat().st_size,flush=True)


def run_pack(o):
    assert o.dest.startswith(PREFIX)
    a,folder=start(o.who,o.reference or BASE[o.who],o.dest)
    src=list(a.names)
    t=stacked(a,o.layer)
    assert a.names[:len(src)]==src
    assert len(a.names)<=256
    F,G=basis(a,Reader(a,o.timeline))
    r=Reader(a,o.timeline)
    if o.normal_source:
        assert o.normal_source.startswith(PREFIX)
        assert o.blend==0. and o.angle==0.
        where=W/'work'/o.normal_source/a.who/(o.normal_source+'-Crease.npz')
        d=archive(where)
        assert list(d['names'])==list(t.names)
        loc=np.searchsorted(t.ix,d['ix'])
        assert np.array_equal(d['ix'],t.ix[loc])
        t.n[:]=0.
        t.n[:,loc]=d['n']
    if o.blend>0.:
        assert not np.any(t.n)
        t.n=shading(a,t,F,G,r,o)
    if o.angle>0.:
        import astrawaist_densenormalguard
        t.n=astrawaist_densenormalguard.protect(a,t,r,o)
    t=clean(t,F,G,o)
    idx=[controls(a)[1].index(k) for k in t.cols]
    effects0=report_delta(a,t,F[:,idx],G[:,idx],r)
    publish_trial(a,t,folder,o.dest)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dest')
    ap.add_argument('--who',default='ms-color',choices=PAIR)
    ap.add_argument('--layer',nargs='+',required=True)
    ap.add_argument('--blend',type=float,default=.82)
    ap.add_argument('--angle',type=float,default=0.)
    ap.add_argument('--normal-source')
    ap.add_argument('--reference')
    ap.add_argument('--timeline',default='set100')
    ap.add_argument('--watch',default='Review13')
    ap.add_argument('--stride',type=int,default=0)
    ap.add_argument('--hold',type=float,default=7000.)
    ap.add_argument('--ridge',type=float,default=.0006)
    ap.add_argument('--light',type=float,default=.0044)
    ap.add_argument('--maxnormal',type=float,default=.96)
    ap.add_argument('--minmm',type=float,default=.00058)
    ap.add_argument('--minrad',type=float,default=.00017)
    ap.add_argument('--hot',type=int,default=290)
    ap.add_argument('--cover',type=int,default=172)
    ap.add_argument('--guards',type=int,default=54)
    ap.add_argument('--shot',type=float,default=.091)
    run_pack(ap.parse_args())
