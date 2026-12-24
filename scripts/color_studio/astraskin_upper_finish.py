"""Preserve the authored custom normals and follow the remaining skin response."""
from astraskin_upper_clearance import *
from astraskin_digit_finish import shade
def correct(p,label):
    edit=result(p,label)
    pre=result(p,'soft0')if p.side=='Left'else None
    u=SimpleNamespace(**vars(p))
    u.field=p.field.copy();u.shade=p.shade.copy()
    delta=np.zeros((len(p.names),p.n,3))
    fixed=delta.copy()
    delta[:,edit.ids]=edit.d
    fixed[:,edit.ids]=edit.dn
    if pre is not None:
        u.field[np.ix_(p.cols,pre.ids)]+=pre.d*.001
        u.shade[np.ix_(p.cols,pre.ids)]+=pre.dn
        delta[:,pre.ids]-=pre.d
    ids=np.flatnonzero(np.max(abs(delta),axis=(0,2))>1.e-7)
    residual=SimpleNamespace(ids=ids,d=delta[:,ids])
    follow=shade(u,residual,strength=.67,limit=.101,unit=.168,hold=.40,ridge=.0022)
    arm=arm_weights(p)
    x=p.offset[:,0]
    mask=step((arm-.126)/.132)*step((x+22.)/27.)*step((166.-x)/17.)
    fixed[:,follow.ids]+=follow.dn*mask[follow.ids,None]
    merged=np.union1d(edit.ids,follow.ids)
    dx=np.zeros_like(fixed)
    dx[:,edit.ids]=edit.d
    keep=(np.max(abs(dx),axis=(0,2))>1.e-7)|(np.max(abs(fixed),axis=(0,2))>3.e-7)
    ids=np.flatnonzero(keep)
    return SimpleNamespace(ids=ids,d=dx[:,ids],dn=fixed[:,ids])
def serialize(p,label,edit):
    assert label.startswith('skinAstraUpper')
    target=W/label/p.actor/(label+'-'+p.side+'Cap.npz')
    target.parent.mkdir(exist_ok=True,parents=True)
    assert not target.exists()
    ix=edit.ids
    np.savez_compressed(target,ix=p.ids[ix],rawIndex=p.raw[ix],names=p.names,
                        p=(edit.d*.001).astype('f'),n=edit.dn.astype('f'))
    d=result(p,label)
    print(label,p.side,len(d.ids),p.b[d.ids].min(0).round(1),p.b[d.ids].max(0).round(1),
          'arm influence',round(float(arm_weights(p)[d.ids].min()),3),flush=True)
    return d
def check(p,label,d):
    rows=operating_rows(p,d,extra=False)
    t=SimpleNamespace(ids=np.arange(p.n),index=np.arange(p.n))
    blk=posed_block(p,t,d)
    f,area=tables(p)[2:]
    local=arm_weights(p)[f].max(1)>.115
    lows=[]
    for i in range(0,len(rows),161):
        q,n,_=blk.transform(rows[i:i+161],fast=True)
        ratio,c=sparse_sign(q,n,f,area)
        lows.append(np.stack([ratio[:,local].min(1),c[:,local].min(1),(ratio[:,local]<0.).sum(1)],1))
    y=np.concatenate(lows)
    for ids in [rows<p.dense,(rows>=p.dense)&(rows<p.hinge),rows>=p.hinge]:
        r=rows[ids];v=y[ids]
        j=v[:,0].argmin()
        print(p.side,'check',len(v),'neg',int(v[:,2].sum()),'min',round(float(v[:,0].min()),4),
              'cos',round(float(v[:,1].min()),4),'row',int(r[j]),flush=True)
    if p.side=='Left':crossing(p,read_far(p),label,d)
if __name__=='__main__':
    cli=select_arguments();cli.add_argument('label')
    cli.add_argument('--sources',nargs='+',default=['fit04','fit02'])
    cli.add_argument('--skip',action='store_true')
    options=cli.parse_args()
    for side in options.sides:
        p=upper(side,keys='all')
        edit=correct(p,options.sources[list(SIDES).index(side)])
        d=serialize(p,options.label,edit)
        if not options.skip:check(p,options.label,d)
        del p,d
        gc.collect()
