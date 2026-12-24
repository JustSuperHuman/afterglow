"""Check guarded maps again in the assembled material order, correcting threshold straddles."""
from legAstraReachObliqueGuard import *


def local_guard(a,p,m,c,v,h,flags,K):
    # Recheck all neighboring triangles of a constrained edge and the
    # other flexion angles before accepting a change at that edge.
    seeds=[]
    for i,t,j in flags['bad']:
        seeds.extend((flags['edges']if t<2 else flags['f'])[j])
    near=np.zeros(len(p.ids),bool);near[seeds]=True
    for _ in range(7):near[p.edges[near[p.edges].any(1)]]=True
    euse=near[p.edges].all(1)&(p.length>.72)
    fuse=near[p.f].all(1)&(p.area>.47)
    ids=np.flatnonzero(near)
    e=p.edges[euse];f=p.f[fuse]
    length=p.length[euse];area=p.area[fuse]
    lut=np.full(len(p.ids),-1);lut[ids]=np.arange(len(ids))
    sk=Live(a,p.ids[ids])
    pos,R=sk.pose(m,c,maps=True)
    normal=p.n[ids]+np.einsum('bk,kvi->bvi',c,p.nm[:,ids],optimize=True)
    normal=np.einsum('bvij,bvj->bvi',R,normal)
    pv,pn=mounted(a,p);w=knee_pressure(a,m)[:,SIDES.index(p.leg)]
    shift=lambda d:np.einsum('bvij,vj->bvi',R,d[ids])
    base=(pos*1000.+w[:,None,None]*shift(pv)).astype('f')
    n0=normal+w[:,None,None]*shift(pn)
    def rates(q,n):
        x,y=q[:,lut[e]].transpose(2,0,1,3)
        u=norm1(x-y)/length
        x,y,z=q[:,lut[f]].transpose(2,0,1,3)
        G=np.cross(y-x,z-x)
        S=norm1(G)
        P=diag(norm(norm(n)[:,lut[f]].sum(2)),G)
        return [u,-u,P/S.clip(.00001),P/area,S/area]
    ref=rates(base,n0)
    for part in (0,1):
        k=K[:,part]
        q=base+k[:,None,None]*shift(v[part])
        n=n0+k[:,None,None]*shift(h[part])
        trial=rates(q,n)
        rows=[]
        for j,(a0,x1)in enumerate(zip(ref,trial)):
            limit=[.35,-2.,.6,.13,.10][j]
            margin=[.00078,.001,.0015,.00077,.00051][j]
            hot=(a0>limit-.0001)&(x1<limit+.042)&(k[:,None]>.002)
            ii,jj=np.nonzero(hot)
            if not len(ii):continue
            vi=(e if j<2 else f)[jj]
            ix=ii[:,None],lut[vi]
            aim=limit+(margin/.36)*(.12+.88*np.minimum(1.,k[ii]*2.))
            rows.append((j,vi,aim,(length if j<2 else area)[jj],base[ix],n0[ix],R[ix]*k[ii,None,None,None]))
        if rows:v[part],h[part]=force(p,rows,v[part],h[part])
    return v,h


def fix(a,p,m,c,data,flags):
    v=data['v'].astype(float)
    n=data['h'].astype(float)
    bad=flags['bad'];K=data['weights']
    # The audit stores stretch before compression. The solver groups
    # positive and negative signed edge constraints in reverse order.
    index=np.array([1,0,2,3,4,2],int)
    types=np.array([1.,2.,.75,.21,.11,.75])
    known=np.unique(bad[:,0])
    s=posed(a,p,m[known],c[known])
    pv,pn=mounted(a,p)
    coeff=knee_pressure(a,m[known])[:,SIDES.index(p.leg)]
    s.q,s.n=shifted(s,pv,pn,coeff)
    s.q=s.q.astype('f')
    edge=flags['edges']
    tri=flags['f']
    for part in (0,1):
        rows=[]
        for t in range(6):
            use=bad[(bad[:,1]==t)&(K[bad[:,0],part]>0.)]
            if not len(use):continue
            row,_,fc=use.T
            local=np.searchsorted(known,row)
            verts=(edge if t<2 else tri)[fc]
            pos=p.bind[verts]
            length=norm1(pos[:,1]-pos[:,0])if t<2 else norm1(np.cross(pos[:,1]-pos[:,0],pos[:,2]-pos[:,0]))
            sl=local[:,None],verts
            q=s.q[sl];nn=s.n[sl]
            R=s.R[sl]*K[row,part,None,None,None]
            print('  raw material',row[:6],np.round(pos.mean((0,1)),3),'control',K[row[:6],part],flush=True)
            target=np.full(len(use),types[t])
            if t==1:target=.35028+.0040*K[row,part]
            rows.append((index[t],verts,target,length,q,nn,R))
        if rows:v[part],n[part]=force(p,rows,v[part],n[part])
    v,n=local_guard(a,p,m,c,v,n,flags,K)
    return v.astype('f'),n.astype('f')


def redo(a,opt):
    src=path(opt.ref,a.who)
    out=path(opt.out,a.who)
    (out/'legAstraReachControlUse.json').write_bytes((src/'legAstraReachControlUse.json').read_bytes())
    rows=conditions()
    m=helper_rotations(a,stress_bends(a,rows),a.profile)
    c=np.stack([a.weights(x)for x in m])
    for side in opt.side:
        prefix='legAstraReach'+side
        trial=prefix+'Guarded.npz';review=prefix+'ObliqueAudit.npz'
        z=dict(np.load(src/trial));r=dict(np.load(src/review))
        if not len(r['bad']):
            print(a.who,side,'already clean',flush=True)
            for name in (trial,review):(out/name).write_bytes((src/name).read_bytes())
            continue
        print(a.who,side,'repair',r['bad'].tolist(),flush=True)
        p=legmask(a,side)
        assert np.array_equal(z['rawIndex'],p.raw)
        v,h=fix(a,p,m,c,z,r)
        z.update(v=v,h=h)
        np.savez_compressed(out/trial,**z)
        scan(a,p,m,c,z['weights'],v,h,opt)
        del p
        gc.collect()


if __name__=='__main__':
    t=guard_parameters()
    t.set_defaults(ref='Oblique6',out='Oblique7')
    opt=t.parse_args()
    for who in opt.who:
        a=model(who,opt)
        redo(a,opt)
        del a
        gc.collect()
