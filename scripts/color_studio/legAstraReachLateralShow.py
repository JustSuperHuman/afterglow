"""Check independent materials, verify representative whole poses and capture seam views."""
from legAstraReachLateralVerify import *


def presentation(a,r,p,opt):
    out=path(opt.out,a.who)
    t=np.load(W/'work'/opt.other/a.who/(opt.other+'-Crease.npz'))
    raw=t['rawIndex'];our=p.full.rawIndex
    assert np.array_equal(raw,a.first[t['ix']])
    assert not len(np.intersect1d(raw,our))
    d=cKDTree(a.p[t['ix']]).query(a.p[p.full.ix])[0].min()*1000.
    print('independent',opt.other,len(raw),len(our),'nearest mm',round(d,3),flush=True)
    body=np.flatnonzero(a.first<a.offsets[4])
    lut,f=graph(a,body)
    hot=lut[p.full.ix]
    use=np.zeros(len(body),bool);use[hot]=True
    barrier=surface_pair(a.p[body],NS(f=f,edges=edge_set(f)),use)
    pred=Live(a,body)
    normref=np.load(path(opt.ref,a.who)/'legAstraReachLateralTrial.npz')
    gt=normref['g']@normref['d']
    mx=abs(gt).max(1)
    peak=np.argsort(-mx)[:22]
    source=W/'metrics'/'ms-color-figure177-set178-all178.npz'
    data=np.load(source)
    involved=np.isin(a.welded[data['iv']],p.full.ix).any(1)
    region=np.unique(data['rows'][involved])
    print('active surface original hits',len(region),region[:30],flush=True)
    rows=np.unique(np.r_[SAMPLES,peak,region,5503,26081,60752,61050,61052,62521,62522,62523,62524,
          SAMPLES[0]+np.arange(-5,6),SAMPLES[1]+np.arange(-5,6)])
    m,c=motion(a,r,rows)
    c=c.astype('f')
    # Apply the compact waist layer in both versions. Its material support
    # and pressure contacts are outside this update.
    cW=c[:,[a.names.index(k)for k in t['names']]]
    dp0=np.einsum('ab,bci->aci',cW,t['p'],optimize=True)
    dp=np.einsum('ab,bci->aci',c[:,p.cols],p.v,optimize=True)
    ixW=lut[t['ix']]
    before=[];after=[]
    for j in range(0,len(rows),6):
        sl=slice(j,j+6)
        q,R=pred.pose(m[sl],c[sl],maps=True)
        q[:,ixW]+=np.einsum('bnij,bnj->bni',R[:,ixW],dp0[sl])
        before.extend(list_hits(q,barrier))
        q[:,hot]+=np.einsum('bnij,bnj->bni',R[:,hot],dp[sl])
        after.extend(list_hits(q,barrier))
    stamp=lambda h:{str(k):int(v)for k,v in zip(rows,h)if v}
    info=dict(waist=opt.other,waistVertices=len(raw),lateralVertices=len(our),nearestMm=float(d),
             rows=rows.tolist(),before=stamp(before),after=stamp(after))
    print('selected full-body',len(rows),info['before'],info['after'],flush=True)
    assert not sum(after)
    (out/'legAstraReachLateralWhole.json').write_text(json.dumps(info,indent=2))
    z=np.searchsorted(rows,SAMPLES)
    keep=(a.first<a.offsets[4])
    show=np.flatnonzero(keep)
    L,tri=graph(a,show)
    v0,N0=Live(a,show,normals=True).pose(m[z],c[z])
    v0*=1.e3
    q,x,n,ns,_,_=eval_batch(a,p,m[z],c[z])
    seen=L[p.ids]
    assert seen.min()>=0
    basis=anchors(a,m[z],p.leg)['basis']
    panels=[]
    for i,row in enumerate(SAMPLES):
        take=p.iv[p.rows==row]
        focus=intersections(q[i,take]).mean(0)
        index=np.unique(take)
        Y=p.bind[index,1]
        above=Y>np.mean(Y)
        axis=norm(n[i,index[above]].mean(0)-n[i,index[~above]].mean(0))
        lat,up,front=basis[i]
        view=norm(lat+.63*front)
        edge=norm(view-axis*(axis@view))
        marked=np.isin(tri,seen[index]).any(1)
        for text,u,w in [('Source',q,n),('Revised',x,ns)]:
            X=v0[i].copy();N=N0[i].copy()
            X[seen]=u[i];N[seen]=w[i]
            imgs=[]
            for direction,width,hint in [(view-.71*front,471.,False),(edge,161.,False),(edge+.44*front,112.,False),(edge,77.,True)]:
                color=marked*.9 if text=='Source'and hint else marked*0.
                imgs.append(render(X,N,tri,color,focus,direction,up,width,opt.size,aa=opt.aa))
            panel=np.hstack(imgs)
            label(panel,f'Ms  {row}   {text}')
            panels.append(panel)
    assert cv2.imwrite(str(out/'legAstraReachLateral.png'),np.vstack(panels))


if __name__=='__main__':
    t=verify_options()
    t.add_argument('--other',default='waistAstraDenseCrease178e')
    t.set_defaults(size=267,out='LateralCheck2')
    opt=t.parse_args()
    a=ready(ACTOR,opt.base)
    a.has_terminal_source=True
    a.pressure_curve=[.903,.035]
    r=Reader(a,opt.bank)
    p=prepare(a,hip_region(a,opt),opt)
    presentation(a,r,p,opt)
