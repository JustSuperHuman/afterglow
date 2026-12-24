"""Coverage of the revised set197 trajectories and author-requested long-span shoulder rows."""
from astraskin_upper_finish import *
BASE_UPPER='skinAstraUpperA'
def special(p):
    return np.array([33477,15637,15638,15639,53618,17757,15566,63022,63023] if p.side=='Left'else [16376,18189,18190,15637,48792,54032])
def changed(p,old):
    for k in ['ids','raw','f','source','joint_names','names','active','labels']:
        assert np.array_equal(getattr(p,k),getattr(old,k)),k
    for k in ['field','shade','j','w','normal','b']:
        delta=np.max(abs(getattr(p,k)-getattr(old,k)))
        print(k,round(float(delta),8),end=' ')
        assert delta<2.e-6,k
    motion=np.max(abs(p.mat-old.mat),axis=(1,2,3))
    values=np.max(abs(p.weights-old.weights),axis=1)
    live=np.maximum(motion,values)
    print('changed',p.side,len(np.flatnonzero(live>0.)),len(np.flatnonzero(live>1.e-6)),len(np.flatnonzero(live>1.e-5)),flush=True)
    return np.flatnonzero(live>1.e-5)
def transfer(p,old,rows):
    prev=shots(old)
    if len(rows):
        gather(p,'source',rows=rows)
        revised=shots(p,'source')
        keep=~np.isin(prev.r,rows)
        parts={k:np.r_[getattr(prev,k)[keep],getattr(revised,k)]for k in ['r','ratio','tri','cos']}
        prev.stats[rows]=revised.stats
        np.savez(OUT/f'{p.name}-base-signed.npz',samples=prev.samples,stats=prev.stats,**parts)
    else:np.savez(OUT/f'{p.name}-base-signed.npz',**vars(prev))
    np.savez(OUT/f'{p.name}-base-primary.npz',rows=p.rows,iv=p.iv,span=p.span)
def check(p,old):
    changed_rows=changed(p,old)
    if len(changed_rows)>12000:
        changed_rows=np.unique(np.r_[p.risk,special(p),p.exterior])
    transfer(p,old,changed_rows)
    data=np.load(OUT/f'{old.name}-{BASE_UPPER}-audit.npz')
    cases=data['rows'][data['span']<150.]
    candidates=np.unique(np.r_[changed_rows,p.risk,p.exterior,special(p),cases,np.arange(53550,53633),np.arange(17555,17774)])
    print(p.side,'candidates',len(candidates),'priority',special(p),flush=True)
    for r in special(p):
        sel=p.rows==r
        if not sel.any():continue
        v=p.b[p.iv[sel]]
        print(r,int(sel.sum()),'span',np.round([p.span[sel].min(),p.span[sel].max()],2),
              'xyz',v.min((0,1)).round(2),v.max((0,1)).round(2),flush=True)
    audit(p,BASE_UPPER,result(p,BASE_UPPER),candidates,'all')
    d=np.load(OUT/f'{p.name}-{BASE_UPPER}-audit.npz')
    for r in np.unique(d['rows']):
        sel=d['rows']==r
        z=d['span'][sel]
        coords=p.b[d['iv'][sel]]
        if len(z):
            print('still',int(r),int(sel.sum()),np.round([z.min(),z.max()],2),coords.min((0,1)).round(1),coords.max((0,1)).round(1),flush=True)
def prepare(p,source=BASE_UPPER):
    return options(dict(rings=5,hold=45.,ridge=.0028,focus=.12,prior=.0042,hinge=1.1,coverage=.062,owner=True,
                 area=.071,cosine=.097,local=.019,margin=.060,drop=.81,slack=.0011,stretch=4.9,bend=20.,
                 seedrows=special(p).tolist(),history=[source],focusfrom=source,start=source,profile=1,
                 bound=185.,boundhigh=185.,safety=.025,rounds=12,maxiter=152))
def residual(p,source,label):
    base=result(p,source);edit=result(p,label)
    driver=SimpleNamespace(**vars(p))
    driver.field=p.field.copy();driver.shade=p.shade.copy()
    driver.field[np.ix_(p.cols,base.ids)]+=base.d*.001
    driver.shade[np.ix_(p.cols,base.ids)]+=base.dn
    difference=np.zeros((len(p.names),p.n,3));n=difference.copy();d=difference.copy()
    difference[:,edit.ids]=edit.d
    difference[:,base.ids]-=base.d
    d[:,edit.ids]=edit.d
    n[:,edit.ids]=edit.dn
    ids=np.flatnonzero(np.any(abs(difference)>1.e-7,axis=(0,2)))
    if not len(ids):return edit
    print('residual',p.side,len(ids),'peak',round(float(length(difference).max()),3),flush=True)
    change=SimpleNamespace(ids=ids,d=difference[:,ids])
    shade_field=shade(driver,change,strength=.63,limit=.083,unit=.139,hold=.57,ridge=.0027)
    x=p.offset[:,0]
    mask=step((arm_weights(p)-.125)/.146)*step((x+21.)/27.)*step((165.-x)/18.)
    n[:,shade_field.ids]+=shade_field.dn*mask[shade_field.ids,None]
    keep=(np.max(abs(d),axis=(0,2))>1.e-7)|(np.max(abs(n),axis=(0,2))>3.e-7)
    ids=np.flatnonzero(keep)
    return SimpleNamespace(ids=ids,d=d[:,ids],dn=n[:,ids])
if __name__=='__main__':
    cli=select_arguments()
    cli.add_argument('--bank',default='set197')
    cli.add_argument('--capture',action='store_true')
    cli.add_argument('--check',action='store_true')
    cli.add_argument('--fit')
    cli.add_argument('--settings',default='{}')
    cli.add_argument('--export')
    args=cli.parse_args()
    if args.capture:
        a=combined(args.bank);lib=library(a,args.bank)
        for side in args.sides:capture(a,lib,side,args.bank)
        del a,lib
        gc.collect()
    for side in args.sides:
        p=upper(side,args.bank,keys='all')
        if args.check:
            old=upper(side,keys='all')
            check(p,old)
            del old
            gc.collect()
        if args.fit:
            opt=prepare(p)
            vars(opt).update(json.loads(args.settings))
            fit(p,args.fit,opt)
            if args.export:serialize(p,args.export,residual(p,opt.start,args.fit))
        del p
        gc.collect()
