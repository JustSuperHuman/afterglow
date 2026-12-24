"""Verify all edge pairs and strain metrics in the compact lateral hip patch."""
from legAstraReachLateral import *


def prepare(a,p,opt):
    z=np.load(path(opt.ref,a.who)/'legAstraReachLateralTrial.npz')
    assert np.array_equal(a.first[z['ix']],z['rawIndex'])
    assert set(z['keys']).issubset(set(p.keys))
    p.keys=z['keys'].tolist()
    p.cols=z['cols'].tolist()
    s=p.lut[z['ix']]
    assert s.min()>=0
    pressure=path('PressurePayload',a.who)/'legAstraReachRightKneePressure.npz'
    t=np.load(pressure)
    ix=p.lut[t['ix']]
    p.pressure=np.zeros((2,len(p.ids),3),'f')
    p.pressure[:,ix[ix>=0]]=np.stack([t['p'][0]*1000.,t['n'][0]])[:,ix>=0]
    p.v=np.einsum('ab,bci->aci',z['d'],z['v']).astype('f')*.001
    p.h=np.einsum('ab,bci->aci',z['d'],z['n']).astype('f')
    p.use=s
    p.full=NS(ix=p.ids[s],rawIndex=p.raw[s],names=np.array(p.keys),p=p.v,n=p.h)
    p.affected=np.isin(p.ids,p.ids[s])
    p.measure,p.cutedges,p.cutfaces=check_surface(p,p.affected[:,None].astype(float),np.zeros((len(p.ids),1)))
    p.faces=surface_pair(p.bind,p,p.affected)
    print('  loaded',len(s),'vertices',len(p.cutedges),'edges',len(p.cutfaces),'faces',
          'pressure common',int(np.sum((norm1(p.pressure[0])>0)&p.affected)),flush=True)
    return p


def eval_batch(a,p,m,c):
    q,R=p.skin.pose(m,c,maps=True)
    q*=1000.
    n=p.n+np.einsum('ab,bci->aci',c,p.nm,optimize=True)
    n=np.einsum('bvij,bvj->bvi',R,n)
    gate=knee_pressure(a,m)[:,1]
    if gate.max()>0.:
        q+=np.einsum('bvij,vj->bvi',R,p.pressure[0])*gate[:,None,None]
        n+=np.einsum('bvij,vj->bvi',R,p.pressure[1])*gate[:,None,None]
    a0=p.use
    def d(u):
        values=np.einsum('ab,bci->aci',c[:,p.cols].astype('f'),u,optimize=True)
        return np.einsum('bvij,bvj->bvi',R[:,a0],values)
    dp=d(p.v)*1.e3
    dh=d(p.h)
    src=norm(n)
    trial=q.copy()
    trial[:,a0]+=dp
    n[:,a0]+=dh
    post=norm(n)
    return q,trial,src,post,dp,gate


def measure(a,r,p,tag,opt):
    if tag=='set178':
        count=len(r.store)
        source=lambda ids:motion(a,r,ids)
    else:
        m0,c0,_=take_data(a,tag)if tag=='staged34'else bank(a,tag)
        count=len(m0)
        source=lambda ids:(m0[ids],c0[ids])
    times=time.monotonic()
    logs=[];faults=[]
    for j in range(0,count,opt.chunk):
        sl=slice(j,j+opt.chunk)
        m,c=source(sl)
        q,t,n,k,dp,w=eval_batch(a,p,m,c)
        h0=list_hits(q,p.faces)
        h1=list_hits(t,p.faces)
        b0,_=p.measure(q,n)
        b1,_=p.measure(t,k)
        before=np.stack([x.sum(1)for x in b0],1)
        after=np.stack([x.sum(1)for x in b1],1)
        extra=np.stack([(y&~x).sum(1)for x,y in zip(b0,b1)],1)
        for typ,(x,y)in enumerate(zip(b0,b1)):
            ii,ff=np.nonzero(y&~x)
            if len(ff):faults.append(np.c_[ii+j,np.full(len(ff),typ),ff])
        magnitude=norm1(dp).max(1)
        deg=angle(np.stack([n[:,p.use],k[:,p.use]],axis=2)).max(1)
        logs.append(np.column_stack([h0,h1,before,after,extra,magnitude,deg,w]))
        if j%(opt.chunk*65)==0:
            z=np.concatenate(logs)
            print(tag,j,count,'hits',z[:,:2].sum(0).astype(int),'extra',z[:,14:20].sum(0).astype(int),
                  'sec',round(time.monotonic()-times,1),flush=True)
    stats=np.concatenate(logs)
    faults=np.vstack(faults)if faults else np.empty((0,3),int)
    report=dict(samples=len(stats),sourceHits=int(stats[:,0].sum()),trialHits=int(stats[:,1].sum()),
       addedRows=np.flatnonzero(stats[:,1]>stats[:,0]).tolist(),
       newContacts=np.flatnonzero((stats[:,1]>0)&(stats[:,0]==0)).tolist(),
       strain0=stats[:,2:8].sum(0).astype(int).tolist(),strain1=stats[:,8:14].sum(0).astype(int).tolist(),
       newFlags=stats[:,14:20].sum(0).astype(int).tolist(),peakMm=float(stats[:,20].max()),
       peakNormal=float(stats[:,21].max()),percentileMm=np.percentile(stats[:,20],[50,95,99,99.9]).tolist(),
       simultaneousPeak=float(np.max(stats[stats[:,22]>0.,20],initial=0.)))
    out=path(opt.out,a.who)
    np.savez_compressed(out/f'legAstraReachLateral{tag}.npz',stats=stats,bad=faults,ix=p.ids,edges=p.cutedges,faces=p.cutfaces)
    if tag=='set178':
        report['locations']={str(j):stats[j,[0,1,20,21]].tolist()for j in [5501,5506,26080,26082,60752,60858,61050,61052,61705,62522]}
    print(tag,'summary',report,flush=True)
    return report


def run(a,r,opt):
    p=prepare(a,hip_region(a,opt),opt)
    doc=dict(actor=a.who,bank=opt.bank,base=opt.base,vertices=len(p.use),controls=len(p.cols))
    out=path(opt.out,a.who)
    for name in opt.check:
        doc[name]=measure(a,r,p,name,opt)
        (out/'legAstraReachLateralReview.json').write_text(json.dumps(doc,indent=2))
    if opt.seal:
        for name in ['set178','staged34','sweep38']:
            assert not(doc[name]['newContacts']or any(doc[name]['newFlags']))
            assert doc[name]['trialHits']<=doc[name]['sourceHits']
            if name!='sweep38':assert not doc[name]['addedRows']
            assert doc[name]['simultaneousPeak']<.0001
        assert doc['staged34']['peakMm']<.065
        assert doc['set178']['trialHits']==0
        file=out/'legAstraReachRightLateral.npz'
        assert not file.exists()
        np.savez_compressed(file,**vars(p.full))
        print('sealed',file.name,flush=True)


def verify_options():
    t=lateral_options()
    t.add_argument('--ref',default='Lateral2')
    t.add_argument('--check',nargs='+',default=['staged34','set178','sweep38'])
    t.add_argument('--seal',action='store_true')
    t.add_argument('--chunk',type=int,default=112)
    t.set_defaults(out='LateralCheck2')
    return t


if __name__=='__main__':
    opt=verify_options().parse_args()
    a=ready(ACTOR,opt.base)
    a.has_terminal_source=True
    a.pressure_curve=[.903,.035]
    r=Reader(a,opt.bank)
    run(a,r,opt)
