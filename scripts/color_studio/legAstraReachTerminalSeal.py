"""Pack and prove the incremental response directly on figure177 in its welded order."""
from legAstraReachTerminalGuard import *
from hashlib import sha256


def gates(a,r,opt):
    expected=np.concatenate([knee_pressure(a,r.matrices(slice(i,i+950)))for i in range(0,len(r.store),950)])
    rows=np.flatnonzero(expected.max(1)>0.)
    assert np.array_equal(rows,[61050]),rows
    out=path(opt.out)
    f=out/(a.who+'.npy')
    if not f.exists():np.save(f,expected.astype('<f4'))
    assert np.array_equal(np.load(f),expected.astype('<f4'))
    theta=np.arange(145.,159.1,.125)
    m=helper_rotations(a,hinges(a,theta,'Knee'),a.profile)
    m=np.concatenate([m,r.matrices(rows)])
    weights=knee_pressure(a,m)
    rot=Rotation.from_rotvec(np.array([1.1,-.56,1.03])).as_matrix()
    x=m.copy()
    x[:,:,:3,:]=3.7*(rot@m[:,:,:3,:])
    x[:,:,:3,3]+=np.array([.29,.37,-.48])
    error=float(np.max(abs(knee_pressure(a,x)-weights)))
    assert error<1.e-8
    report=dict(base=opt.base,bank=opt.bank,rows=rows.tolist(),values=expected[rows].tolist(),
         shape=list(expected.shape),dtype='float32',columns=['Left','Right'],rotationScaleError=error,
         hinge=np.c_[theta,weights[:-1]].tolist())
    (out/(a.who+'.json')).write_text(json.dumps(report,indent=2))
    print(a.who,'controls',rows,expected[rows],'test under scale and rotation',error,flush=True)
    return expected


def display(a,r,p,v,h,opt):
    theta=np.array([158.,157.])
    raw=synthetic(a,{p.leg+'Leg':orient(np.array([1.,0.,0.]),np.deg2rad(theta))})
    m=helper_rotations(a,raw,a.profile)
    c=np.stack([a.weights(q)for q in m])
    if p.leg=='Right':
        md,cd=motion(a,r,np.array([61050]))
        m=np.concatenate([m,md]);c=np.concatenate([c,cd])
    state=posed(a,p,m,c)
    k=knee_pressure(a,m)[:,SIDES.index(p.leg)]
    q1,n1=shifted(state,v,h,k)
    hinge_key=c[:,a.names.index('Bend'+p.leg+'Knee158')]
    static_q,_=shifted(state,v,h,hinge_key*k[0])
    static_peak=norm1(static_q-state.q).max(1)
    report=[]
    # Include the opposite leg and torso so the pelvic silhouette is closed.
    ids=np.flatnonzero((a.first<a.offsets[4])&(a.p[:,1]<a.hy+.45))
    lut,f=graph(a,ids)
    assert (lut[p.ids]>=0).all()
    skin=Live(a,ids,normals=True)
    full,N=skin.pose(m,c)
    full*=1.e3
    panels=[]
    for j,(B,F)in enumerate(zip(state.root,state.F)):
        old=depth(p,state.q[j]-B,F)
        final=depth(p,q1[j]-B,F)
        stock=depth(p,static_q[j]-B,F)
        distal=lambda q:float(q.gap[:,200:].min())
        actual=norm1(q1[j]-state.q[j])
        ankle_outside=p.y<-255.
        near=p.y>255.
        c0=all_hits(p,state.q[j:j+1])
        c1=all_hits(p,q1[j:j+1].astype('f'))
        data=dict(pose=['158','157','61050'][j],before=int(c0[0][0]),after=int(c1[0][0]),weight=float(k[j]),
            beforeGap=distal(old),afterGap=distal(final),usingOrdinaryKeyGap=distal(stock),peak=float(actual.max()),
            ankle=float(actual[ankle_outside].max()),proximal=float(actual[near].max()),usingOrdinaryKeyPeak=float(static_peak[j]))
        print(' ',p.leg,data,flush=True)
        report.append(data)
        if not opt.pics or j==1:continue
        center=B+F[1]*374.
        profile=F[0]*p.sign
        fire=lut[p.ids[np.unique(c0[2])]]
        mark=np.isin(f,fire).any(1)
        for title,q,n,emphasis in [('Accepted',state.q[j],state.n[j],0.),('Pressure',q1[j],n1[j],0.)]:
            source=full[j].copy()
            normals=N[j].copy()
            source[lut[p.ids]]=q
            normals[lut[p.ids]]=norm(n)
            tiles=[]
            for mid,view,width,hint in [(B+F[1]*306.,profile,733.,False),
                   (center,profile-.05*F[2],298.,False),(center,profile-.57*F[2],318.,False),
                   (B+F[1]*370.,profile-.18*F[2],197.,True)]:
                color=mark*.91 if hint and title=='Accepted' else mark*0.
                tiles.append(render(source,normals,f,color,mid,view,F[1],width,opt.size,aa=opt.aa))
            panel=np.hstack(tiles)
            label(panel,f'{a.who}    {p.leg}    '+('158 deg' if j==0 else '61050')+'    '+title)
            panels.append(panel)
    if panels:
        file=path(opt.out,a.who)/f'legAstraReach{p.leg}Pressure.png'
        assert cv2.imwrite(str(file),np.vstack(panels))
    return report


def review(a,r,opt):
    ctrl=gates(a,r,opt)
    edits=[];batch=[];summary={}
    for side in SIDES:
        p=legmask(a,side)
        z=path(opt.ref,a.who)/f'legAstraReachDetails{side}.json'
        info=json.loads(z.read_text())
        assert info['base']==opt.base and np.array_equal(info['curve'],opt.curve)
        assert all(k in info['tests']for k in ('hinge','staged34','set178','sweep38','pathTrialJ','oblique'))
        for key,values in info['tests'].items():
            if key in {'staged34','set178','sweep38','pathTrialJ','hinge'}:assert values.get('after',0)==0
            assert not values.get('newContacts',[])
            assert not any(values.get('newStrain',[])),(side,key,values.get('newStrain'))
        v,h,_=candidate(a,p,opt)
        u=(norm1(v)>0.)|(norm1(h)>0.)
        patch=dict(ix=p.ids[u],rawIndex=p.raw[u],names=np.array(['Response'+side+'KneePressure']),
              p=v[None,u].astype('<f4')*.001,n=h[None,u].astype('<f4'))
        assert np.array_equal(a.first[patch['ix']],patch['rawIndex'])
        assert len(np.unique(patch['rawIndex']))==len(patch['ix'])
        assert np.isfinite(patch['p']).all() and np.isfinite(patch['n']).all()
        edits.append(patch)
        v[u]=patch['p'][0]*1.e3;h[u]=patch['n'][0]
        info['photos']=display(a,r,p,v,h,opt)
        info['vertices']=int(u.sum())
        summary[side]=info
        dest=path(opt.out,a.who)/f'legAstraReach{side}KneePressure.npz'
        batch.append(dest)
    assert not np.intersect1d(*(x['rawIndex']for x in edits)).size
    summary['whole']=wide(a,r,edits,ctrl,None,NS(layer='None'))
    assert sum(summary['whole']['trial'].values())==0
    for file,data in zip(batch,edits):
        if opt.seal:
            assert not file.exists()
            np.savez_compressed(file,**data)
            summary[file.name]=sha256(file.read_bytes()).hexdigest()
            print('sealed',file.name,len(data['ix']),flush=True)
    (path(opt.out,a.who)/'legAstraReachResults.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    t=guard_options()
    t.add_argument('--seal',action='store_true')
    t.set_defaults(ref='Pressure4',out='PressurePayload',size=324)
    opt=t.parse_args()
    for who in opt.who:
        a=model(who,opt)
        r=Reader(a,opt.bank)
        review(a,r,opt)
        del a,r
        gc.collect()
