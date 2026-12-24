"""Local active-set pass for contacts newly disclosed by a dense verification."""
from astraleg_denseguard import *
from astraleg_densefit import capture,prior,normal,solve,peak,check


def close_patch(a,r,t,film,side,group,opt):
    data=inspect(a,side,group,opt.src)
    if not data:return
    all_rows=[]
    all_sites=[]
    for file in folder(opt.scan,a.who).glob('legAstraDense'+side+'*.npz'):
        with np.load(file)as issue:
            if 'iv'not in issue:continue
            iv=issue['iv']
            chosen=np.isin(iv,data['rawIndex']).any(1)
            if chosen.any():
                all_sites.append(iv[chosen])
                all_rows.append(issue['rows'][chosen])
    if not all_rows:return
    bad=np.unique(np.concatenate(all_rows)).astype(int)
    p,surf=capture(a,side,group,np.concatenate(all_sites),film,opt)
    assert p.names==data['names'].tolist()
    before=Live(a,p.ix)
    apply_patch(a,saved(opt.src,a,side,group))
    live=Live(a,p.ix)
    old=np.unique(groups(t,side,group)[0])
    D=drivers(a,r,p.cols)
    window=np.clip(np.r_[old,bad][:,None]+np.arange(-opt.padding,opt.padding+1)[None],0,len(D)-1)
    R=np.unique(np.r_[window.ravel(),diverse(D,145)])
    G=film[1][:,p.cols].astype(float)
    m,w=motion(a,r,R)
    q=live.all(m,w)*1.e3
    F=D[R]
    idx=np.flatnonzero(surf.count(q))
    print('target',bad,'active region hits',R[idx],flush=True)
    assert len(idx)>0
    ref=q.copy()
    ref[idx]=before.all(m[idx],w[idx])*1.e3
    assert not surf.count(ref).any()
    H=prior(D,G,D[old],opt)
    for j in range(5):
        d=solve(a,p,surf,live,m,w,F,H,idx,q,ref,opt)
        used=(np.max(abs(d),axis=(0,2))>.0002)&(p.mask>0.)
        d[:,~used]=0.
        val=check(a,p,surf,live,m,w,F,d)
        new=np.flatnonzero(val)
        print('residual',int(val.sum()),R[new][:10],'dense mm',peak(D,d[:,used]),'shot mm',peak(G,d[:,used]),flush=True)
        if not len(new):break
        more=np.setdiff1d(new,idx)
        if not len(more):raise RuntimeError('constraint tolerance')
        idx=np.union1d(idx,more[:6])
    assert not len(new)
    sel=np.unique(np.r_[idx,diverse(F,110)])
    s=diverse(G,60)
    N=normal(a,p.ix,p.faces,np.concatenate([m[sel],film[0][s]]),np.concatenate([w[sel],film[1][s]]),
        np.r_[F[sel],G[s]],d,np.r_[np.ones(len(sel)),np.full(len(s),490.)])
    ids=np.union1d(data['ix'],p.ix[used])
    lut=np.full(len(a.p),-1,int)
    lut[ids]=np.arange(len(ids))
    out=dict(ix=ids,rawIndex=a.first[ids],names=p.names)
    for k,v in [('p',d*.001),('n',N)]:
        field=np.zeros((len(p.cols),len(ids),3),'f')
        field[:,lut[data['ix']]]=data[k]
        field[:,lut[p.ix[used]]]+=v[:,used]
        out[k]=field
    print('joined shot mm',peak(G,out['p']*1000.),'normal',peak(G,out['n']),'retouched',used.sum(),'of',len(ids),flush=True)
    np.savez_compressed(saved(opt.dest,a,side,group),**out)
    out.update(ix=p.ix[used],rawIndex=a.first[p.ix[used]],p=d[:,used]*.001,n=N[:,used])
    np.savez_compressed(saved(opt.dest+'Increment',a,side,group),**out)


if __name__=='__main__':
    parser=parse()
    parser.add_argument('src')
    parser.add_argument('scan')
    parser.add_argument('dest')
    parser.add_argument('--radius',type=float,default=12.)
    parser.add_argument('--stretch',type=float,default=19.)
    parser.add_argument('--bend',type=float,default=240.)
    parser.add_argument('--margin',type=float,default=.028)
    parser.add_argument('--penalty',type=float,default=2750.)
    parser.add_argument('--ridge',type=float,default=.0012)
    parser.add_argument('--contour',type=int,default=1)
    parser.add_argument('--padding',type=int,default=4)
    parser.set_defaults(exposure=.12,limit=3.,iters=410,tol=.00007,anchor=None,calf=False,rounds=6,floor=1.6)
    opt=parser.parse_args()
    for who in opt.who:
        a,r=asset(who)
        t=table(who)
        film=take_data(a,'staged34')
        for group in opt.group:
            for side in opt.side:close_patch(a,r,t,film,side,group,opt)
        del a,r,t,film
        gc.collect()
