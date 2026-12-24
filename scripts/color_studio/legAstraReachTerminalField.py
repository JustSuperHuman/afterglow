"""Optional posterior-pressure response, calculated from final joint directions."""
from legAstraReachTerminalSurvey import *
from scipy.ndimage import gaussian_filter, maximum_filter, map_coordinates


def knee_pressure(a,m):
    def point(k):
        i=a.idx[k]
        return position(m[...,i,:,:],a.jp[i])
    up=norm(m[...,a.idx['Hips'],:3,1])
    rows=[]
    for side in SIDES:
        knee=point(side+'Leg')
        d=norm(knee-point(side+'UpLeg'))
        e=norm(point(side+'Foot')-knee)
        shut=-np.sum(d*e,axis=-1)
        down=-np.sum(d*up,axis=-1)
        a0,b0=getattr(a,'pressure_curve',(.904,.028))
        rows.append(smooth((shut-a0)/b0)*smooth((down-.11)/.79))
    return np.stack(rows,axis=-1)


def base_field(a,p,opt):
    raw=helper_rotations(a,hinges(a,np.array([opt.target]),'Knee'),a.profile)
    w=np.stack([a.weights(m)for m in raw])
    s=posed(a,p,raw,w)
    p.base=s
    p.strength=knee_pressure(a,raw)[0,SIDES.index(p.leg)]
    p.axes=s.F[0]
    p.x=(s.q[0]-s.root[0])@p.axes.T
    p.nx=norm(s.n[0])@p.axes.T
    p.dx=1.
    p.span=depth(p,s.q[0]-s.root[0],p.axes,p.dx,(-180.,5.,180.,620.))
    p.uv=np.stack([p.x[:,0]-p.span.X[0,0],p.x[:,1]-p.span.Y[0,0]])/p.dx
    p.orientation=np.sign(p.y)
    # Surface mask in the original material coordinates. Prevent the posterior
    # displacement from reaching the patella, the anterior shin or toe box.
    p.back=p.hip[2]-p.bind[:,2]
    p.midline=smooth((p.sign*p.bind[:,0]-12.)/36.)
    p.upper_stop=smooth((p.hip[1]+119.-p.bind[:,1])/47.)
    p.side_guard=smooth((220.-p.sign*p.bind[:,0])/32.)
    return p


def membrane(p,lower,upper,margin,kernel,passes):
    z=p.span
    val=np.where((z.Y>lower)&(z.Y<upper),np.maximum(0.,margin-z.gap),0.)
    if val.max()<.005:return np.zeros(len(p.x))
    target=maximum_filter(val,(3,3))
    # Propagate a smooth envelope of the measured support surface. Retain
    # the imprinted contour without projecting the triangular mesh noise.
    u=target.copy()
    sd=(kernel,kernel*1.34)
    for _ in range(passes):u=np.maximum(target,gaussian_filter(u,sd))
    u=gaussian_filter(u,sd)
    for i in range(6):
        err=np.maximum(target-u,0.)
        u+=gaussian_filter(maximum_filter(err,9),(kernel*.68,kernel*.87))*.77
    return map_coordinates(u,p.uv,order=3,mode='constant').clip(0.)


def vol(x,f):
    a,b,c=x[f].transpose(1,0,2)
    return np.einsum('ij,ij->',a,np.cross(b,c))/6000.


def recovery(p,source,opt):
    x,y,z=p.x.T
    d=np.zeros_like(p.x)
    report={}
    for upper in [True,False]:
        tt=1 if upper else -1
        k=source*(p.orientation==tt)[:,None]
        f=p.upper if upper else p.lower
        # Distribute the displaced volume around the contact, particularly
        # to the broad outside of the hamstrings. Keep the bony heel quiet.
        w=71. if upper else 31.
        a=92. if upper else 66.
        b=386. if upper else 346.
        center=7. if p.who=='mr-color'and p.leg=='Right'else -3.
        u=(x-center)/w
        r=u*np.exp(.5-.5*u*u-.5*((y-b)/a)**2)
        r*=smooth((y-145.)/76.)*smooth(((584. if upper else 455.)-y)/(72. if upper else 62.))
        r*=smooth((p.back+(78. if upper else 25.))/(108. if upper else 39.))
        r*=p.midline*p.side_guard*p.upper_stop*(p.orientation==tt)
        # Keep the outward transport away from the load-bearing area.
        r*=smooth((abs(x-center)-(11. if upper else 5.))/(45. if upper else 19.))
        rim=np.stack([r,0.*r,0.*r],1)
        v0=vol(p.x,f);v1=vol(p.x+k,f);v2=vol(p.x+k+rim,f)
        limit=5.80 if upper else 1.20
        response=np.clip((v0-v1)/max(v2-v1,.004)*opt.restore,0.,limit)
        d+=response*rim
        v3=vol(p.x+k+response*rim,f)
        report['upper'if upper else'lower']=dict(baselineMl=v0,removedMl=v0-v1,returnedMl=v3-v1,residualMl=v0-v3,peakRimMm=response)
    return d,report


def pressure(a,p,opt):
    base_field(a,p,opt)
    close=membrane(p,17.,252.,opt.proximal,6.,7)
    far=membrane(p,251.,545.,opt.distal,opt.sigma,opt.steps)
    distal_share=min(opt.ankle/max(far.max(),.1),.24)
    w=np.where(p.orientation>0.,1.-distal_share,-distal_share)
    limit=smooth((abs(p.y)-20.)/23.)*p.midline*p.side_guard*p.upper_stop
    rear=smooth((p.back-1.)/np.where(p.y>0.,28.,16.))
    u=(p.orientation*.5*close+w*far)*limit*rear
    field=np.stack([0.*u,0.*u,u],1)
    add,report=recovery(p,field,opt)
    local=field+add
    local[np.max(abs(local),axis=1)<.001]=0.
    # The normal map is incremental. Retain the sculpted detail, then
    # rotate with the actual geometric change of each material triangle.
    q=p.base.q[0]
    g0=vertex_normals(q,p.f)
    g1=vertex_normals(q+local@p.axes,p.f)
    n=p.base.n[0]
    if opt.normal=='swing':
        axis=np.cross(g0,g1)
        first=np.cross(axis,n)
        dn=first+np.cross(axis,first)/np.maximum(1.+diag(g0,g1),.01)[:,None]
    else:dn=norm(norm(n)+g1-g0)*norm1(n)[:,None]-n
    R=p.base.R[0]
    in_bind=lambda v:np.linalg.solve(R,v[:,:,None])[:,:,0]/p.strength
    v=in_bind(local@p.axes)
    h=in_bind(dn)
    h[np.max(abs(h),axis=1)<.00012]=0.
    each=np.linalg.norm(local,axis=1)
    normal=angle(np.stack([norm(n),norm(n+dn)],axis=1))
    active=(each>0.)|(norm1(h)>0.)
    report.update(pressure=p.strength,peakMm=each.max(),angleChange=normal.max(),angleP99=np.percentile(normal[active],99),
                 regionMm={k:each[m].max() for k,m in [('thigh',p.y>220.),('ankle',p.y<-220.),('knee',abs(p.y)<=220.)]},
                 vertices=int(active.sum()))
    print('  source',p.leg,'maximums',np.round([report['peakMm'],report['angleChange'],report['angleP99'],report['regionMm']['ankle'],report['regionMm']['knee']],2),
          'volume loss/return ml',np.round([[report[t][k]for k in ['removedMl','returnedMl','residualMl','peakRimMm']]for t in ['upper','lower']],2).tolist(),
          'vertices',report['vertices'],flush=True)
    return v,h,report


def shifted(s,v,h,coeff):
    delta=lambda t:np.einsum('bvij,vj->bvi',s.R,t)*coeff[:,None,None]
    return s.q+delta(v),s.n+delta(h)


def tile(p,opt,q,n,B,F,title,k=1,show=False):
    h0,_,iv=all_hits(p,q[None].astype('f'))
    flag=np.isin(p.f,np.unique(iv)).any(1)
    center=B+F[1]*366.
    axis=F[0]*p.sign
    imgs=[]
    for point,face,width,high in [(B+F[1]*306.,axis,703.,0.),(center,axis,294.,.9 if show else 0.),
              (center,-axis,316.,.8 if show else 0.),(center,axis+.81*F[2],318.,0.)]:
        imgs.append(render(q,norm(n),p.f,flag*high,point,face,F[1],width,opt.size,aa=opt.aa))
    img=np.hstack(imgs)
    label(img,title+f'     crossings {h0[0]}')
    return img


def test(a,r,p,opt):
    v,h,stats=pressure(a,p,opt)
    angles=np.array([150.,153.,154.,154.5,155.,155.5,156.,156.5,157.,157.5,158.,158.25,158.5])
    m=helper_rotations(a,hinges(a,angles,'Knee'),a.profile)
    c=np.stack([a.weights(x)for x in m])
    if p.leg=='Right':
        k,z=motion(a,r,np.array([61050]))
        m=np.concatenate([m,k]);c=np.concatenate([c,z])
    s=posed(a,p,m,c)
    coeff=knee_pressure(a,m)[:,SIDES.index(p.leg)]
    q,n=shifted(s,v,h,coeff)
    H,_,_=all_hits(p,s.q)
    D,row,iv=all_hits(p,q.astype('f'))
    check=diagnostics(p,v,h)
    a0=check(s.q,norm(s.n))
    a1=check(q,norm(n))
    panels=[];details=[]
    for j,(t,b,f)in enumerate(zip(s.theta,s.root,s.F)):
        orig=depth(p,s.q[j]-b,f)
        final=depth(p,q[j]-b,f)
        loc=lambda p0:np.array([p0.gap[:,:185].min(),p0.gap[:,186:].min()])
        excess=np.maximum(a1[j]-a0[j],0)
        details.append(dict(theta=t,weight=coeff[j],source=int(H[j]),trial=int(D[j]),before=loc(orig).tolist(),after=loc(final).tolist(),
            strain=(a1[j]-a0[j]).tolist(),peak=float(norm1(q[j]-s.q[j]).max())))
        if j>=4:
            print(' ',round(t,2),round(coeff[j],4),'hits',H[j],D[j],'gap mm',np.round(loc(orig),2),'to',np.round(loc(final),2),
                 'strain',excess,'max mm',round(details[-1]['peak'],3),flush=True)
        if D[j]:
            g=p.y[iv[row==j]]
            print('  residual min/max',np.array([g.min(),g.max()]).round(1),flush=True)
        if opt.pics and j in [8,10,12,13]:
            part=f'{a.who} {p.leg} '+('61050'if j==13 else f'{t:.1f} deg')
            panels.append(tile(p,opt,s.q[j],s.n[j],b,f,part+' source',show=True))
            panels.append(tile(p,opt,q[j],n[j],b,f,part+' pressure'))
    out=path(opt.out,a.who)
    if panels:assert cv2.imwrite(str(out/f'legAstraReachPressure{p.leg}.png'),np.vstack(panels))
    payload=dict(controls=vars(opt),measure=stats,cases=details)
    (out/f'legAstraReachPressure{p.leg}.json').write_text(json.dumps(payload,indent=2,default=float))


def options():
    t=arguments()
    t.add_argument('--side',nargs='+',default=['Right','Left'])
    t.add_argument('--distal',type=float,default=.85)
    t.add_argument('--proximal',type=float,default=.42)
    t.add_argument('--sigma',type=float,default=8.)
    t.add_argument('--steps',type=int,default=10)
    t.add_argument('--ankle',type=float,default=1.84)
    t.add_argument('--restore',type=float,default=.94)
    t.add_argument('--normal',default='swing')
    t.add_argument('--target',type=float,default=158.)
    t.add_argument('--curve',type=float,nargs=2,default=[.904,.028])
    t.add_argument('--pics',action='store_true')
    t.set_defaults(out='Pressure1',size=271,aa=2,bank='set167')
    return t


def model(who,opt):
    a=ready(who,opt.base)
    a.has_terminal_source=opt.base!='raised152'
    a.pressure_curve=opt.curve
    print(who,opt.base,len(a.p),len(a.names),'curve',a.pressure_curve,'target',opt.target,flush=True)
    return a


if __name__=='__main__':
    opt=options().parse_args()
    for who in opt.who:
        a=model(who,opt)
        r=Reader(a,opt.bank)
        for side in opt.side:test(a,r,legmask(a,side),opt)
        del a,r
        gc.collect()
