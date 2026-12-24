"""Protect real poses and local edge, triangle, and shading metrics in a separate trial."""
from legAstraReachObliqueBlend import *


def conditions():
    return np.array([[angle,pole,roll,upper,0.]for angle in (153.,154.,154.8,155.,155.3,155.8,156.,156.5,157.,157.5,158.)
        for pole in (-27.,0.,27.)for roll in (-35.,0.,35.)for upper in (-25.,0.,25.)])


def load_pair(p,opt):
    trial=path(opt.source,p.who)/('legAstraReach'+p.leg+'Tilt.npz')
    z=np.load(trial)
    assert np.array_equal(z['rawIndex'],p.raw)
    v=z['p'].astype(float);n=z['n'].astype(float)
    v[norm1(v)<.003]=0.
    n[norm1(n)<.00045]=0.
    return v,n


def tension(a,p,m,c,K,v,n,opt):
    # Both scalar drivers are positive-part pulses with disjoint support.
    # Solve for the two surfaces independently on the same posed material.
    assert np.max(K[:,0]*K[:,1])<1.e-10
    pv,pn=mounted(a,p)
    strength=knee_pressure(a,m)[:,SIDES.index(p.leg)]
    affected=(norm1(v).max(0)>0.)|(norm1(n).max(0)>0.)
    ed=affected[p.edges].any(1)&(p.length>.72)
    tr=affected[p.f].any(1)&(p.area>.47)
    e=p.edges[ed];f=p.f[tr];length=p.length[ed];area=p.area[tr]
    ids=np.unique(np.r_[e.ravel(),f.ravel()])
    lut=np.full(len(affected),-1);lut[ids]=np.arange(len(ids))
    surf=Live(a,p.ids[ids]);hm=p.nm[:,ids]
    e0=lut[e];f0=lut[f]
    store=[[[]for _ in range(5)]for j in range(2)]
    def gauges(q,n):
        L=norm1(q[:,e0[:,1]]-q[:,e0[:,0]])/length
        x,y,z=q[:,f0].transpose(2,0,1,3)
        g=np.cross(y-x,z-x)
        cs=diag(g,norm(norm(n)[:,f0].sum(2)))
        size=norm1(g)
        return [L,-L,cs/size.clip(.0001),cs/area,size/area]
    for u in [0,1]:
        use=np.flatnonzero(K[:,u]>.000025)
        for j in range(0,len(use),opt.chunk):
            sl=use[j:j+opt.chunk]
            q,R=surf.pose(m[sl],c[sl],maps=True)
            nn=p.n[ids]+np.einsum('jk,kvi->jvi',c[sl],hm,optimize=True)
            baseQ=q*1.e3+np.einsum('bvij,vj->bvi',R,pv[ids])*strength[sl,None,None]
            baseN=np.einsum('bvij,bvj->bvi',R,nn+pn[ids]*strength[sl,None,None])
            R=R*K[sl,u,None,None,None]
            test=baseQ+np.einsum('bvij,vj->bvi',R,v[u,ids])
            shade=baseN+np.einsum('bvij,vj->bvi',R,n[u,ids])
            zero=gauges(baseQ,baseN);one=gauges(test,shade)
            for t,(before,after)in enumerate(zip(zero,one)):
                ii,jj=np.nonzero(after<[.41,-1.89,.73,.2,.18][t])
                if not len(ii):continue
                verts=(e if t<2 else f)[jj]
                jx=lut[verts];ix=(ii[:,None],jx)
                store[u][t].append([verts,before[ii,jj],(length if t<2 else area)[jj],baseQ[ix],baseN[ix],R[ix]])
    for u in [0,1]:
        entries=[(t,*map(np.concatenate,zip(*rows)))for t,rows in enumerate(store[u])if rows]
        v[u],n[u]=force(p,entries,v[u],n[u])
    return v,n


def scan(a,p,m,c,K,v,n,opt):
    pv,pn=mounted(a,p)
    strength=knee_pressure(a,m)[:,SIDES.index(p.leg)]
    guard,e,f=check_surface(p,abs(v).max(0),abs(n).max(0))
    stats=[];new=[];volume=[]
    start=time.monotonic()
    for j in range(0,len(m),opt.chunk):
        sl=slice(j,j+opt.chunk)
        s=posed(a,p,m[sl],c[sl])
        s.q,s.n=shifted(s,pv,pn,strength[sl])
        s.q=s.q.astype('f')
        q,N=moved(s,v,n,K[sl])
        H,r,iv=all_hits(p,s.q)
        H1,r1,iv1=all_hits(p,q)
        def distal(ra,T):
            y=p.y[T]
            far=(y.min(1)<-230.)&(y.max(1)>200.)
            return np.bincount(ra[far],minlength=len(H))
        h0,_=guard(s.q,norm(s.n))
        h1,_=guard(q,norm(N))
        add=np.stack([np.sum(y&~x,1)for x,y in zip(h0,h1)],1)
        delta=np.stack([np.sum(y,1)-np.sum(x,1)for x,y in zip(h0,h1)],1)
        for t,(q0,q1)in enumerate(zip(h0,h1)):
            ii,jj=np.nonzero(q1&~q0)
            if len(ii):new.append(np.c_[ii+j,np.full(len(ii),t),jj])
        mm=norm1(q-s.q)
        deg=angle(np.stack([norm(s.n),norm(N)],axis=2))
        stats.append(np.column_stack([H,H1,distal(r,iv),distal(r1,iv1),add,delta,
                     mm.max(1),mm[:,p.y<-340.].max(1),deg.max(1),np.percentile(deg,99,axis=1)]))
        for k in range(len(H)):
            if H[k]==0 and H1[k]==0:
                volume.append((0.,0.,0.,0.));continue
            values=[]
            for x in [s.q[k],q[k]]:
                chart=depth(p,x-s.root[k],s.F[k],gap=1.5,box=(-150.,35.,150.,542.))
                values.extend([float(min(chart.gap.min(),0.)),float(np.maximum(0.,-chart.gap).sum()*.00225)])
            volume.append(values)
        if j%96==0:print('    scanned',j,len(m),round(time.monotonic()-start,1),flush=True)
    s=np.concatenate(stats);areas=np.array(volume)
    bad=np.concatenate(new)if new else np.empty((0,3),int)
    rows=conditions()
    cuts=s[:,:4].sum(0).astype(int)
    defect=s[:,4:10].sum(0).astype(int)
    print(a.who,p.leg,'hits',cuts.tolist(),'poses',np.count_nonzero(s[:,:2],axis=0),
        'new physical contacts',np.count_nonzero((s[:,0]==0)&(s[:,1]>0)),
        'new flags',defect,'max mm',s[:,16:].max(0).round(3),
        'depth',areas[:,[0,2]].min(0).round(2),'total ml',areas[:,[1,3]].sum(0).round(2),flush=True)
    if len(bad):print('  changed flags',bad[:8].tolist(),flush=True)
    out=path(opt.out,a.who)
    np.savez_compressed(out/('legAstraReach'+p.leg+'ObliqueAudit.npz'),rows=rows,stats=s,areas=areas,bad=bad,edges=e,f=f,K=K,ids=p.ids)


def reference(a,r,opt):
    class entry:
        pass
    collected={}
    for name in ['set178','staged34','sweep38']:
        if name=='set178':
            count=len(r.store)
            read=lambda j:r.matrices(slice(j,j+840))
        else:
            m,c,_=take_data(a,name)if name=='staged34'else bank(a,name)
            count=len(m)
            read=lambda j:m[j:j+840]
        for side in SIDES:
            entry.leg=side;entry.sign=1 if side=='Left'else -1
            x=np.concatenate([slant(a,entry,read(j))for j in range(0,count,840)])
            z=steer(x,opt)
            rms=float(abs(z).max())
            collected[side+name]=dict(rows=count,peak=rms,active=int(np.sum(z>1.e-6)))
            print('  activation',name,side,count,'peak',rms,'active',int(np.sum(z>1.e-6)),flush=True)
        if name!='set178':
            del m,c
            gc.collect()
    return collected


def test_all(a,r,opt):
    out=path(opt.out,a.who)
    if opt.gates:
        stamp=reference(a,r,opt)
        (out/'legAstraReachControlUse.json').write_text(json.dumps(stamp,indent=2))
    rows=conditions()
    m=helper_rotations(a,stress_bends(a,rows),a.profile)
    c=np.stack([a.weights(x)for x in m])
    for side in opt.side:
        p=legmask(a,side)
        X=slant(a,p,m);K=steer(X,opt)
        print(a.who,side,'peak',K.max(0),'accepted material count',len(p.ids),flush=True)
        file=out/('legAstraReach'+p.leg+'Guarded.npz')
        if file.exists():
            data=np.load(file)
            assert np.array_equal(data['rawIndex'],p.raw) and np.array_equal(K,data['weights'])
            v,h=data['v'],data['h']
        else:
            v,h=load_pair(p,opt)
            v,h=tension(a,p,m,c,K,v,h,opt)
            v=v.astype('f');h=h.astype('f')
            np.savez_compressed(file,v=v,h=h,rawIndex=p.raw,ix=p.ids,rows=rows,weights=K)
        if not opt.trial:scan(a,p,m,c,K,v,h,opt)
        del p
        gc.collect()


def guard_parameters():
    t=blend_options()
    t.add_argument('--source',default='Oblique5')
    t.add_argument('--gates',action='store_true')
    t.add_argument('--trial',action='store_true')
    t.set_defaults(out='Oblique6',upper=.26,distalroll=.13,width=.42,chunk=16)
    return t


if __name__=='__main__':
    opt=guard_parameters().parse_args()
    for who in opt.who:
        a=model(who,opt)
        r=Reader(a,opt.bank)
        test_all(a,r,opt)
        del a,r
        gc.collect()
