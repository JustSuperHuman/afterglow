"""Independent inspection of high-flexion roll combinations after KneePressure."""
from legAstraReachTerminalSeal import *


def mounted(a,p):
    path0=path('PressurePayload',a.who)/('legAstraReach'+p.leg+'KneePressure.npz')
    d=np.load(path0)
    v=np.zeros((len(p.ids),3),'f');n=v.copy()
    ix=p.lut[d['ix']]
    assert ix.min()>=0
    v[ix]=d['p'][0]*1.e3;n[ix]=d['n'][0]
    return v,n


def slant(a,p,m):
    s=anchors(a,m,p.leg)
    D=norm(s['knee']-s['hip']);E=norm(s['foot']-s['knee'])
    Z=norm(-D-E)
    cols=lambda key:m[:,a.idx[key],:3,0]
    hip=cols('Hips')
    side=p.sign
    up=norm(m[:,a.idx['Hips'],:3,1])
    closing=-diag(D,E)
    down=-diag(D,up)
    x,y,z=[side*diag(Z,norm(cols(j))) for j in ['Hips',p.leg+'UpLeg',p.leg+'Leg']]
    return np.stack([closing,down,x,y,z],axis=1)


def gather(a,p,opt):
    src=path('Pressure4',a.who)/('legAstraReach'+p.leg+'oblique.npz')
    z=np.load(src)
    rows=z['rows']
    hits=z['hits'][:,1]
    ankle=z['ankle'][:,1]
    leg=hits-ankle
    print(a.who,p.leg,'after',hits.sum(),'proximal',leg.sum(),'far',ankle.sum(),flush=True)
    def cube(i,j,which):
        return np.stack([np.array([[q[(rows[:,i]==u)&(rows[:,j]==v)&which].sum()
              for v in np.unique(rows[:,j])]for u in np.unique(rows[:,i])])for q in [leg,ankle]])
    for j in (2,3):
        print('  proximal, distal grouped pole',('roll'if j==2 else 'upper'),cube(1,j,rows[:,0]>=155).astype(int).tolist(),flush=True)
    print('  by flexion',np.array([[v,leg[rows[:,0]==v].sum(),ankle[rows[:,0]==v].sum()]for v in np.unique(rows[:,0])]).tolist(),flush=True)
    ids=np.flatnonzero(np.isin(rows[:,0],opt.angles))
    m=helper_rotations(a,stress_bends(a,rows[ids]),a.profile)
    c=np.stack([a.weights(x)for x in m])
    v,n0=mounted(a,p)
    co=knee_pressure(a,m)[:,SIDES.index(p.leg)]
    X=slant(a,p,m)
    q=[];N=[];RF=[];axes=[];base=[]
    for start in range(0,len(m),16):
        sl=slice(start,start+16)
        s=posed(a,p,m[sl],c[sl])
        u,n=shifted(s,v,n0,co[sl])
        q.append(u.astype('f'));N.append(n.astype('f'));RF.append(s.R)
        axes.append(s.F);base.append(s.root)
    q,n,R,F,B=map(np.concatenate,[q,N,RF,axes,base])
    gap=[];marked=[]
    for j in range(len(q)):
        chart=depth(p,q[j]-B[j],F[j],gap=1.25,box=(-150.,35.,150.,542.))
        near=np.where(chart.Y<235.,chart.gap,1000.)
        far=np.where(chart.Y>=235.,chart.gap,1000.)
        item=[]
        for field in (near,far):
            a0,b0=np.unravel_index(field.argmin(),field.shape)
            item.extend([field.min(),chart.X[a0,0],chart.Y[0,b0],np.maximum(0.,-field).sum()*.001*1.25**2])
        gap.append(item)
    d=np.array(gap)
    group=rows[ids,0]==158.
    print('  worst at 158 by pole and upper [near,far]',
         [d[group,j].reshape(3,3,3).min(1).round(1).tolist()for j in [0,4]],flush=True)
    key0=np.flatnonzero(group)[np.argmin(d[group,0])]
    key1=np.flatnonzero(group)[np.argmin(d[group,4])]
    for idx in [key0,key1]:
        print('  severe',rows[ids[idx],:4],'features',X[idx].round(3),'gap',d[idx].round(1),flush=True)
    out=path(opt.out,a.who)
    np.savez_compressed(out/('legAstraReachOblique'+p.leg+'.npz'),index=ids,conditions=rows[ids],q=q,n=n,R=R,F=F,B=B,features=X,
            co=co,gap=d,near=leg[ids],far=ankle[ids],rawIndex=p.raw,ids=p.ids,bind=p.bind,f=p.f,hip=p.hip,knee=p.knee,foot=p.foot)
    if opt.pics:
        frames=np.unique([key0,key1]+[np.flatnonzero(group)[v]for v in [0,13,26]])
        panels=[]
        for k in frames:
            source=q[k];Ns=norm(n[k])
            h,_,iv=all_hits(p,q[k:k+1])
            label0=' '.join(map(str,rows[ids[k],:4].astype(int)))
            flag=np.isin(p.f,np.unique(iv)).any(1)
            cam=F[k,0]*p.sign
            up=F[k,1]
            imgs=[]
            for point,axis,width,weight in [(290.,cam,697.,0.),(366.,cam,309.,0.),(350.,cam+.23*F[k,2],340.,.87),(139.,cam+.2*F[k,2],245.,.83)]:
                img=render(source,Ns,p.f,flag*weight,B[k]+point*up,axis,up,width,opt.size,aa=opt.aa)
                imgs.append(img)
            pane=np.hstack(imgs)
            label(pane,f'{p.who} {p.leg}   {label0}     {h[0]} hits')
            panels.append(pane)
        assert cv2.imwrite(str(out/('legAstraReachOblique'+p.leg+'.png')),np.vstack(panels))


def oblique_options():
    t=guard_options()
    t.add_argument('--angles',type=float,nargs='+',default=[158.])
    t.set_defaults(out='Oblique',size=237,aa=2)
    return t


if __name__=='__main__':
    opt=oblique_options().parse_args()
    for who in opt.who:
        a=model(who,opt)
        for side in opt.side:gather(a,legmask(a,side),opt)
        del a
        gc.collect()
