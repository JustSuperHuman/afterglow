"""Refit the dorsal hallux normal field. Geometry, skin maps and drivers stay fixed."""
from astraleg_densenudge import *
from types import SimpleNamespace as NS


def dataset(a,r,opt):
    d=inspect(a,'Left','Foot','Final')
    for file in folder('Final',a.who).glob('*.npz'):apply_patch(a,file)
    ids,faces,support,seeds,S=ring(a,opt)
    tri=1000.*a.p[ids[faces]]
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    kept=(area>2.5)&(support[faces].max(1)>.001)
    rows,stressrows,D=samples(a,r,table(a.who),d)
    # Cover other instances near the largest combined ankle-side response.
    extra=np.argsort(-D[:,3])[:48]
    if opt.more:extra=np.union1d(extra,opt.more)
    rows=np.union1d(rows,extra)
    M,W0,L=take_data(a,'staged34')
    m,w=motion(a,r,rows)
    G=W0[:,d['cols']].astype(float)
    film=diverse(G,54)
    F=np.r_[D[rows],G[film]]
    R,src,N,A,B=pose(a,ids,faces,np.concatenate([m,M[film]]),np.concatenate([w,W0[film]]))
    labels=np.r_[rows,-1-film]
    use=np.isin(labels,stressrows)
    focus=np.isin(labels,[15100,15101,15102,15103])
    near=(np.linalg.norm(F[:,5:7],axis=-1)<.18)&(F[:,3]<.12)&(abs(F[:,1])<.36)
    orig=cosine(N,B[:,kept],faces[kept])
    print('sample',len(labels),'region',len(ids),'active',int((support>.001).sum()),
          'before reverse, shading, focus shading, peak focus, total error',int((orig[use]<0).sum()),
          int((orig[use]<.7071).sum()),int((orig[focus]<.7071).sum()),round(float(orig[focus].min()),3),
          round(float((1.-orig[use]).sum()),3),flush=True)
    return NS(ids=ids,f=faces[kept],support=support,S=S,names=d['names'],labels=labels,F=F,G=G,
              use=use,focus=focus,near=near,N=N,A=A,src=src,R=R,T=B[:,kept],orig=orig)


def unit(a):
    return torch.nn.functional.normalize(a,dim=-1,eps=1.e-8)


def solve(x,cols,priority,anchor,regularize,opt):
    ns=len(cols)
    G,F=x.G[:,cols],x.F[:,cols]
    moments=F.T@F+anchor*(G.T@G)+np.eye(ns)*.12
    B=np.linalg.inv(np.linalg.cholesky(moments).T)
    z=torch.zeros(ns,len(x.ids)*3,requires_grad=True)
    cond,lens,screen=map(tensor,(B,F@B,G@B))
    W=tensor(x.support[:,None])
    severe=(x.F[:,3]>.233)&(x.F[:,1]>.43)
    pri=tensor(np.where(x.focus,float(priority),np.where(severe,float(opt.flank),1.)))[:,None]
    f=torch.from_numpy(x.f).long()
    i,j,k=f.T
    N,A,R,T,raw,c0,S=map(tensor,[x.N,x.A,x.R,x.T,x.src,x.orig,x.S.toarray()])
    a0=(A*N).sum(-1)
    close=(a0.clamp(0.,1.)**9)
    threshold=torch.minimum(torch.full_like(c0,.748),c0+.014)
    safe=torch.where(c0>=.7071,torch.minimum(torch.full_like(c0,.717),c0+.006),
        torch.where(c0>=0.,torch.minimum(torch.full_like(c0,.081),c0+.012),c0))
    weight=(W[:,0]>.001).float()[None]
    front=tensor(x.near[:,None].astype(float))
    usual=tensor(((x.labels>=0)&(x.labels%483==0))[:,None].astype(float))
    film=tensor((x.labels<0).astype(bool)).bool()
    # Preserve the current look in ordinary stances, especially at already
    # well-aligned vertices. Let a locally inverted highlight return to the
    # shape described by the actual surface.
    keep=regularize*((.025+close)*(1.+front*1.2))
    def vector():
        return (z.reshape(ns,len(x.ids),3)*W).reshape(ns,-1)
    def loss():
        optim.zero_grad()
        x0=vector()
        delta=(lens@x0).view(len(R),-1,3)
        n=unit((R@(raw+delta)[...,None])[...,0])
        c=(T*unit(n[:,i]+n[:,j]+n[:,k])).sum(-1)
        h=(A*n).sum(-1)
        mismatch=((.92-c).relu().square()*pri).sum()
        vertex=((.93-h).relu().square()*weight*pri).sum()
        target=(((A-n).square().sum(-1))*weight*pri*opt.aim*(1.-a0.clamp(0.,1.)**16)).sum()
        preserve=(((threshold-c).relu()**2)*opt.protect).sum()
        if opt.cross>0:
            preserve+=((safe-c).relu().square().sum()*opt.cross)
        shift=((n-N).square().sum(-1)*keep).sum()
        if opt.cap>0:
            shift+=(((n-N).norm(dim=2)-np.deg2rad(opt.cap)).relu().square()*front*22.).sum()
        if opt.usual>0:
            shift+=opt.usual*((c0-c)*usual).sum()
            shift+=opt.usual*2.*(((c0-c)*usual).sum(-1).relu()).sum()
        shot=((screen@x0).square().sum()*anchor)
        if opt.film>0:
            shot+=(((n[film]-N[film]).norm(dim=2)-np.deg2rad(opt.film)).relu().square().sum()*opt.penalty)
        unitfield=x0.reshape(ns,len(x.ids),3)
        smooth=((unitfield-S@unitfield)**2).sum()*opt.blur
        # Bound changes to shape coordinates and avoid unstable normal poles.
        ridge=(cond@x0).square().sum()*.5
        limit=(.139-(raw+delta).norm(dim=2)).relu().square().sum()*12.
        result=mismatch+.9*vertex+target+preserve+shift+shot+smooth+ridge+limit
        result.backward()
        return result
    optim=torch.optim.LBFGS([z],lr=1.,max_iter=opt.iters,line_search_fn='strong_wolfe',history_size=20)
    tick=time.monotonic()
    optim.step(loss)
    print('fit',round(time.monotonic()-tick,2),'s',flush=True)
    return to_np((cond@vector()).view(ns,len(x.ids),3).detach())


def evaluate(x,cols,result):
    disp=response(x.F[:,cols],result)
    n=norm(np.einsum('fijk,fik->fij',x.R,x.src+disp))
    c=cosine(n,x.T,x.f)
    angle=np.rad2deg(2.*np.arcsin((np.linalg.norm(n-x.N,axis=2)*.5).clip(0.,1.)))
    bad=((c<.7071)&(x.orig>=.7071))
    return dict(rev=int((c[x.use]<0.).sum()),shade=int((c[x.use]<.7071).sum()),
        loss=round(float((1.-c[x.use]).sum()),3),focus45=int((c[x.focus]<.7071).sum()),
        focusMin=round(float(c[x.focus].min()),4),addedRev=int(((c<0.)&(x.orig>=0.)).sum()),
        added45=int(bad.sum()),normalPeak=round(float(angle[x.near].max()),4),
        filmPeak=round(float(angle[x.labels<0].max()),5),angularPeak=round(float(angle.max()),3),
        peakRow=int(x.labels[angle.max(1).argmax()]),addedRows=x.labels[bad.any(1)][:6].tolist())


def run(a,r,opt):
    x=dataset(a,r,opt)
    dst=folder(opt.out,a.who)
    info=[]
    for group in opt.include:
        cols=np.array([5,6]if group=='toe'else list(range(len(x.names))))
        for priority in opt.focus:
            for anchor in ([1]if group=='toe'else opt.anchor):
                for reg in opt.regularize:
                    values=solve(x,cols,priority,anchor,reg,opt)
                    for gain in opt.gain:
                        scaled=values*gain
                        used=(abs(scaled).max(axis=(0,2))>.00015)&(x.support>.001)
                        scaled[:,~used]=0.
                        metric=evaluate(x,cols,scaled)
                        label=f'legAstraDense{group}{priority}a{anchor}k{reg}x{gain}'.replace('.','p')
                        data=dict(ix=x.ids[used],rawIndex=a.first[x.ids[used]],names=x.names[cols],
                                  p=np.zeros_like(scaled[:,used]),n=scaled[:,used])
                        np.savez_compressed(dst/(label+'.npz'),**data)
                        print(label,*metric.values(),flush=True)
                        info.append(dict(name=label,**metric))
                        (dst/'legAstraDenseTrials.json').write_text(json.dumps(info,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--radius',type=float,default=18.)
    p.add_argument('--out',default='NormalB')
    p.add_argument('--include',nargs='+',choices=['toe','all'],default=['toe','all'])
    p.add_argument('--focus',nargs='+',type=int,default=[9])
    p.add_argument('--anchor',nargs='+',type=int,default=[75,490])
    p.add_argument('--regularize',nargs='+',type=float,default=[.55])
    p.add_argument('--gain',nargs='+',type=float,default=[.9,1.])
    p.add_argument('--protect',type=float,default=45.)
    p.add_argument('--cross',type=float,default=0.)
    p.add_argument('--film',type=float,default=.0)
    p.add_argument('--penalty',type=float,default=18000.)
    p.add_argument('--aim',type=float,default=0.)
    p.add_argument('--flank',type=float,default=1.)
    p.add_argument('--cap',type=float,default=0.)
    p.add_argument('--usual',type=float,default=0.)
    p.add_argument('--more',type=int,nargs='+')
    p.add_argument('--blur',type=float,default=3.2)
    p.add_argument('--iters',type=int,default=64)
    opt=p.parse_args()
    a,r=asset('mr-color')
    run(a,r,opt)
