"""Test smooth local compression on existing high flexion and airborne channels."""
from legAstraReachLocal import *
from motion import hinges,stress_bends
from pose_bank import bank


def trigger(who,explicit=False):
    return 'BendRightKnee158'if who=='mr-color'and not explicit else 'Response'+CASES[who][0]+'HipAir'


def active(a,m,w,key):
    if key in a.names:return w[:,a.names.index(key)]
    return air(a,m)[:,SIDES.index(CASES[a.who][0])]


def orient_map(p,d,mode):
    axis=p.axis[None]
    ref=norm(p.n[p.idx])
    sign=np.where(p.bind[:,1]<p.centers[:,1].mean(),-1.,1.)
    linear=axis*sign[:,None]
    t=mode*smooth((diag(-ref,linear)-.46)/.47)
    world=norm(linear*(1.-t[:,None])-ref*t[:,None])
    return np.linalg.solve(p.R[p.idx],(world*d[:,None])[:,:,None])[:,:,0]


def design(p,opt,key):
    side,j,tag=CASES[p.who]
    if key=='BendRightKnee158':
        r=W/'test'/'set163'/(p.who+'-cycles')
        spec=json.loads(r.with_suffix('.json').read_text())
        idx=spec['shapes'].index(key)-len(spec['shapes'])
        stream=np.memmap(r.with_suffix('.bin'),dtype='<f4',mode='r').reshape(66106,-1)
        p.D=stream[p.rows,idx].astype(float)
        assert np.array_equal(np.flatnonzero(stream[:,idx]),[j])
        p.use=np.flatnonzero(p.D>0.)
    w=p.D[p.idx]
    v=np.zeros(len(p.bind))
    half=opt.split if opt.split is not None else (.20 if p.who=='mr-color'else .56)
    s=opt.spread or (19. if p.who=='mr-color'else 15.)
    for i,factor in enumerate([half,1.-half]):
        r=norm1(p.bind-p.centers[i])
        sigma=s*(1.+.16*i if p.who=='mr-color'else 1.)
        bump=np.exp(-.5*(r/sigma)**2)*smooth((2.37-r/sigma)/.79)
        v+=bump*factor
    local=orient_map(p,v,opt.direction)
    movement=np.einsum('vij,vj->vi',p.R[p.idx],local)
    grid=np.linspace(0.,1.8,37)
    test=p.q[p.idx]+grid[:,None,None]*movement
    count=hits(p,test)
    assert np.any(count==0)
    hi=grid[np.flatnonzero(count==0)[0]];lo=max(0.,hi-.05)
    for _ in range(12):
        mid=.5*(hi+lo)
        q=p.q[p.idx]+mid*movement
        if hits(p,q[None])[0]:lo=mid
        else:hi=mid
    amount=hi+opt.margin
    v=local*(amount/w)
    v[np.max(abs(v),axis=1)<.0002]=0.
    ids=p.use
    R=p.R[ids]
    d=np.einsum('bvij,vj->bvi',R,v)*p.D[ids,None,None]
    after=p.q[ids]+d
    before_geo=np.stack([vertex_normals(x,p.f)for x in p.q[ids]])
    after_geo=np.stack([vertex_normals(x,p.f)for x in after])
    expected=norm(norm(p.n[ids])+after_geo-before_geo)*norm1(p.n[ids])[:,:,None]
    z=np.linalg.solve(R,(expected-p.n[ids])[:,:,:,None])[:,:,:,0]
    weights=p.D[ids]**1.48
    z=np.einsum('b,bvi->vi',weights*p.D[ids],z)/(weights@(p.D[ids]**2))
    z[np.max(abs(z),axis=1)<.00012]=0.
    src=p.q[p.idx].copy()
    qnew=src+np.einsum('vij,vj->vi',p.R[p.idx],v)*w
    motion=norm1(qnew-src)
    print(p.who,key,'minimum separation step',round(hi,5),'plus',opt.margin,
        'peak mm',round(float(motion.max()),5),'at full strength',round(float(norm1(v).max()),5),
        'max normal',round(float(norm1(z).max()),5),'before',p.base[p.idx],'after',int(hits(p,qnew[None])[0]),flush=True)
    return v,z,dict(estimatedOpening=float(hi),margin=float(opt.margin),peakMotion=float(motion.max()),
                   peakChannel=float(norm1(v).max()),referenceWeight=float(w))


def samples(a,p,opt,key):
    side,j,tag=CASES[a.who]
    for name in opt.banks:
        if not (W/'test'/name/(a.who+'-cycles.json')).exists():continue
        r=Reader(a,name)
        if key in a.names:
            col=r.spec['shapes'].index(key)+r.num
            coeff=r.store[:,col]
        else:
            coeff=np.concatenate([air(a,r.matrices(slice(i,i+1200)))for i in range(0,len(r.store),1200)])[:,SIDES.index(side)]
        rows=np.flatnonzero(coeff>0.)
        m,w=motion(a,r,rows)
        yield name,len(coeff),rows,m,w,coeff[rows]
    m,w,L=take_data(a,'staged34')
    coeff=active(a,m,w,key)
    assert not coeff.any()
    yield 'staged34',len(coeff),np.empty(0,int),None,None,None
    for take in ['sweep38','pathTrialJ']:
        m,w,L=bank(a,take)
        coeff=active(a,m,w,key)
        rows=np.flatnonzero(coeff>0.)
        yield take,len(coeff),rows,m[rows],w[rows],coeff[rows]
        del m,w,L
        gc.collect()
    if a.who=='mr-color':
        angles=np.arange(152.,158.51,.125)
        raw=helper_rotations(a,hinges(a,angles,part='Knee'),a.profile)
        w=np.stack([a.weights(x)for x in raw])
        coeff=active(a,raw,w,key)
        print('angle step',float(np.diff(angles).max()),'key ramp',
              np.column_stack([angles[::4],coeff[::4]]).round(6).tolist(),flush=True)
        yield 'hinge',len(angles),angles,raw,w,coeff
        cases=np.array([[angle,pole,roll,upper,0.]for angle in (153.,154.,154.8,155.,155.3,155.8,156.,156.5,157.,157.5,158.)
             for pole in (-27.,0.,27.)for roll in (-35.,0.,35.)for upper in (-25.,0.,25.)])
        raw=helper_rotations(a,stress_bends(a,cases),a.profile)
        w=np.stack([a.weights(x)for x in raw])
        coeff=active(a,raw,w,key)
        yield 'oblique',len(cases),np.arange(len(cases)),raw,w,coeff


def diagnostics(p,v,z):
    tri=p.f
    use=(np.max(abs(v),axis=1)>0.)|(np.max(abs(z),axis=1)>0.)
    F=use[tri].any(1)&(p.area>.47)
    E=use[p.edges].any(1)&(p.length>.72)
    def inspect(q,n):
        e=p.edges[E]
        rat=norm1(q[:,e[:,0]]-q[:,e[:,1]])/p.length[E]
        x=q[:,tri[F]]
        surf=np.cross(x[:,:,1]-x[:,:,0],x[:,:,2]-x[:,:,0])
        signed=diag(surf,norm(n[:,tri[F]].sum(2)))
        d=norm1(surf)/p.area[F]
        cos=signed/norm1(surf).clip(.00001)
        return np.column_stack([(rat>2.).sum(1),(rat<.35).sum(1),(cos<0.).sum(1),
            (signed/p.area[F]<.13).sum(1),(d<.1).sum(1),(cos<.6).sum(1)])
    return inspect


def run(who,opt):
    p=read_case(who,opt)
    key=trigger(who,opt.air)
    v,z,res=design(p,opt,key)
    a=ready(who,opt.base)
    assert np.array_equal(p.raw,a.first[p.ids])
    skin=Live(a,p.ids,normals=True)
    guard=diagnostics(p,v,z)
    out=path(opt.out,who)
    results=dict(source=opt.base,key=key,**res)
    for name,total,rows,m,w,weights in samples(a,p,opt,key):
        report=dict(count=int(total),probed=len(rows))
        results[name]=report
        if not len(rows):
            print(name,total,0,flush=True)
            continue
        records=[]
        for start in range(0,len(rows),32):
            sl=slice(start,start+32)
            q,R=skin.pose(m[sl],w[sl],maps=True)
            q*=1.e3
            n=a.N[p.raw].astype('f')+np.einsum('ij,jvk->ivk',w[sl],a.morphs('NORMAL')[:,p.ids],optimize=True)
            n=np.einsum('bvij,bvj->bvi',R,n)
            dt=np.einsum('bvij,vj->bvi',R,v)*weights[sl,None,None]
            dn=np.einsum('bvij,vj->bvi',R,z)*weights[sl,None,None]
            q1=q+dt
            n1=n+dn
            before=hits(p,q)
            after=hits(p,q1)
            stats0=guard(q,norm(n))
            stats1=guard(q1,norm(n1))
            dx=norm1(dt).max(1)
            error=angle(np.stack([norm(n),norm(n1)],axis=2)).max(1)
            records.append(np.column_stack([before,after,stats0,stats1,dx,error]))
        allstats=np.concatenate(records)
        added=allstats[:,8:14]-allstats[:,2:8]
        report.update(before=int(allstats[:,0].sum()),after=int(allstats[:,1].sum()),
            beforeMax=int(allstats[:,0].max()),afterMax=int(allstats[:,1].max()),
            newContactRows=rows[(allstats[:,1]>0)&(allstats[:,0]==0)].tolist(),
            higherCounts=rows[allstats[:,1]>allstats[:,0]].tolist(),
            strainBefore=allstats[:,2:8].sum(0).astype(int).tolist(),strainAfter=allstats[:,8:14].sum(0).astype(int).tolist(),
            strainAdded=added.clip(0.).sum(0).astype(int).tolist(),peakMm=float(allstats[:,14].max()),peakNormal=float(allstats[:,15].max()))
        print(name,'samples',total,'probed',len(rows),'hits',report['before'],report['after'],'new rows',report['newContactRows'][:7],
            'strain',report['strainBefore'],report['strainAfter'],'new',report['strainAdded'],'peak mm/deg',np.round(allstats[:,-2:].max(0),4),flush=True)
        if name=='hinge':
            report['maxStepMm']=float(np.max(np.abs(np.diff(allstats[:,14]))))
            report['ramp']=[[float(angle0),float(val),float(mm)]for angle0,val,mm in zip(rows,weights,allstats[:,14])]
        np.savez_compressed(out/f'legAstraReachLocal{name}.npz',rows=rows,stats=allstats,weights=weights)
    if opt.full:
        side=CASES[who][0]
        r=Reader(a,'set163')
        act=np.zeros((len(r.store),2),'f')
        localIndex=SIDES.index(side)
        act[p.rows[p.use],localIndex]=p.D[p.use]
        good=(np.max(abs(v),axis=1)>0.)|(np.max(abs(z),axis=1)>0.)
        empty=dict(rawIndex=np.empty(0,int),p=np.zeros((1,0,3),'f'))
        edits=[empty,empty]
        edits[localIndex]=dict(rawIndex=p.raw[good],p=v[None,good].astype('f')*.001)
        results['whole']=wide(a,r,edits,act,None,opt)
    (out/'legAstraReachLocalChecks.json').write_text(json.dumps(results,indent=2))
    if opt.pics:
        delta=lambda x:np.einsum('vij,vj->vi',p.R[p.idx],x)*p.D[p.idx]
        views(p,opt,[('Source',0.,0.),('Source surface',0.,0.),('Soft contact',delta(v),delta(z))])
    if opt.seal:
        for test in ['set163','staged34','sweep38','pathTrialJ']:
            sub=results[test]
            assert not sub.get('newContactRows',[]) and not any(sub.get('strainAdded',[]))
        assert not results['set163']['after']
        assert all(not item.get('newContactRows',[])for item in results.values()if isinstance(item,dict))
        good=(np.max(abs(v),axis=1)>0.)|(np.max(abs(z),axis=1)>0.)
        dest=out/f'legAstraReach{p.leg}{p.tag}Soft.npz'
        assert not dest.exists()
        np.savez_compressed(dest,ix=p.ids[good],rawIndex=p.raw[good],names=[key],
            p=v[None,good].astype('f')*.001,n=z[None,good].astype('f'))
        print('sealed',dest.name,int(good.sum()),flush=True)


if __name__=='__main__':
    p=arguments()
    p.add_argument('--banks',nargs='+',default=['set163','set165','set167'])
    p.add_argument('--split',type=float)
    p.add_argument('--direction',type=float,default=.31)
    p.add_argument('--spread',type=float)
    p.add_argument('--margin',type=float,default=.118)
    p.add_argument('--air',action='store_true')
    p.add_argument('--seal',action='store_true')
    p.add_argument('--full',action='store_true')
    p.add_argument('--layer',default='waistAstraDenseFold28')
    p.add_argument('--pics',action='store_true')
    p.set_defaults(out='LowerTrial')
    opt=p.parse_args()
    for who in opt.who:
        run(who,opt)
        gc.collect()
