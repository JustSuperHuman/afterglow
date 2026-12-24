"""Localize low signed Jacobians and arm/flank overlap at the raised fold."""
from astraskin_upper_bank import *
def arm_weights(p):
    b=np.char.find(p.joint_names,'UpperarmTwist')>=0
    b|=p.joint_names==p.side+'Arm'
    return (b[p.j]*p.w).sum(1)
def shots(p,label='base'):
    file=OUT/f'{p.name}-{label}-signed.npz'
    with np.load(file)as data:return SimpleNamespace(**dict(data))
def trends(p,label='base'):
    d=shots(p,label)
    w=arm_weights(p)
    print(p.side,'full',len(d.samples),'worst',d.stats[:,0].min(),flush=True)
    k=np.argsort(d.ratio)
    select=d.ratio<0.
    print(p.side,'neg',select.sum(),len(np.unique(d.r[select])),len(np.unique(d.tri[select])),'uncovered',len(np.setdiff1d(d.r[select],p.risk)))
    f=p.f[d.tri]
    for a,b in [(-.001,.05),(.05,.25),(.25,.55),(.55,.85),(.85,1.001)]:
        ok=(w[f].mean(1)>=a)&(w[f].mean(1)<b)&select
        if not ok.any():continue
        pts=p.b[f[ok]]
        vv=d.ratio[ok]
        print('w',a,b,'n',len(pts),'r',len(np.unique(d.r[ok])),'f',len(np.unique(d.tri[ok])),
              'range',pts.min((0,1)).round(1),pts.max((0,1)).round(1),
              'worst',d.r[ok][vv.argmin()],round(float(vv.min()),3),flush=True)
    if select.any():
        rows=d.r[select]
        u,k=np.unique(rows,return_counts=True)
        begin=np.flatnonzero(np.r_[True,np.diff(u)>3])
        for i,j in zip(begin,list(begin[1:])+[len(u)]):
            rr=u[i:j];sel=np.isin(d.r,rr);ix=np.flatnonzero(sel)[d.ratio[sel].argmin()]
            print('neg',int(rr[0]),int(rr[-1]),int(k[i:j].sum()),'weak',int(d.r[ix]),round(float(d.ratio[ix]),3),
                  p.b[f[ix]].mean(0).round(1),round(float(w[f[ix]].mean()),3),source_name(p,rr[0]))
    print('on anatomy')
    for low,high in [(0.,15.),(15.,43.),(43.,90.),(90.,150.)]:
        ok=(p.span>=low)&(p.span<high)
        iv=p.iv[ok]
        u=w[iv[:,:2]].mean(1);v=w[iv[:,2:]].mean(1)
        print(low,high,'cuts',len(iv),'upper',int((np.minimum(u,v)>.7).sum()),'low',int((np.maximum(u,v)<.30).sum()),
              'difference',np.percentile(abs(u-v),[0,10,50,90,100]).round(2),'side',np.percentile(np.maximum(u,v),[0,10,50,90,100]).round(2))
    if p.side=='Left':
        sel=d.r==53618
        print('53618',sel.sum(),d.ratio[sel].round(3),w[f[sel]].mean(1).round(3),p.raw[f[sel]])
def episodes(p):
    w=arm_weights(p)
    X=p.risk;start=np.flatnonzero(np.r_[True,np.diff(X)>3])
    for i,j in zip(start,list(start[1:])+[len(X)]):
        r=X[i:j];m=np.isin(p.rows,r)
        iv=p.iv[m]
        mid=p.b[iv].mean((0,1))
        t=p.span[m]
        k=np.unique(p.rows[m],return_counts=True)[1].argmax()
        print('epi',r[0],r[-1],len(t),int(t.min()),int(t.max()),'worst',r[k],int(p.theta[r[k]]),'ext',int(np.isin(p.rows[m],p.exterior).sum()),
              'center',np.round(mid,0),'arm',np.round([w[iv].min(),w[iv].max()],2),source_name(p,r[k]))
if __name__=='__main__':
    cli=select_arguments()
    cli.add_argument('--episodes',action='store_true')
    args=cli.parse_args()
    for side in args.sides:
        p=upper(side)
        trends(p)
        if args.episodes:episodes(p)
        del p
        gc.collect()
