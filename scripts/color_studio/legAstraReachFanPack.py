"""Prepare additive HipAir maps and directly audit all faces touching the changed material."""
from legAstraReachFanNormal import *
from collections import Counter


def seal(who,side,opt):
    source=path(opt.normalcache,who)/f'legAstraReachFan{side}N{opt.slot}.npz'
    data=dict(np.load(source))
    v=data['v'].astype('f')*.001
    n=data['n'].astype('f')
    v[np.max(abs(v),axis=2)<2.e-7]=0.
    n[np.max(abs(n),axis=2)<.00012]=0.
    used=(np.max(abs(v),axis=(0,2))>0.)|(np.max(abs(n),axis=(0,2))>0.)
    name='Response'+side+'HipAir'
    assert np.isfinite(v).all() and np.isfinite(n).all()
    out=path(opt.out,who)/f'legAstraReach{side}HipAir.npz'
    assert not out.exists()
    np.savez_compressed(out,ix=data['ix'][used],rawIndex=data['raw'][used],
             names=[name],p=v[:,used],n=n[:,used])
    return out


def surface_pair(patch,base,active):
    e=base.edges;f=base.f
    te=active[e].any(1);tf=active[f].any(1)
    # Partition pairs. Changed edges see every triangle. Unchanged edges
    # need checking only against triangles that contain a changed vertex.
    return [Surface(patch,tri,edge)for tri,edge in [(f,e[te]),(f[tf],e[~te])]]


def list_hits(q,meshes):
    res=np.zeros(len(q),int)
    for mesh in meshes:
        h,t=record(q,mesh.edges,mesh.f,mesh.nodes,2000)
        assert h.max()<2000
        res+=h
    return res


def wide(a,r,edits,act,stage,opt):
    idx=np.flatnonzero((act>0).any(1))
    assert not np.any(np.all(act>0,axis=1))
    ids=np.flatnonzero(a.first<a.offsets[4])
    lut,faces=graph(a,ids)
    base=NS(f=faces,edges=edge_set(faces))
    flag=np.zeros(len(ids),bool)
    for d in edits:
        use=lut[a.welded[d['rawIndex']]]
        assert not len(use) or np.min(use)>=0
        flag[use]=True
    before=Live(a,ids)
    meshes=surface_pair(a.p[ids],base,flag)
    use=np.flatnonzero(flag)
    local=NS(ids=ids[use],lut=np.full(len(a.p),-1,int))
    local.lut[ids[use]]=np.arange(len(use))
    dp=np.zeros((2,len(use),3),'f')
    for j,d in enumerate(edits):
        dp[j,local.lut[a.welded[d['rawIndex']]]]=d['p'][0]
    hits0=[];hits1=[]
    start=time.monotonic()
    m,c=motion(a,r,idx)
    delta,n0=coat(a,local,c,opt.layer)
    for j in range(0,len(idx),8):
        sl=slice(j,j+8)
        p,R=before.pose(m[sl],c[sl],maps=True)
        p[:,use]+=np.einsum('bvij,bvj->bvi',R[:,use],delta[sl])
        hits0.extend(list_hits(p,meshes))
        v=np.einsum('bi,ivk->bvk',act[idx[sl]].astype('f'),dp)
        p[:,use]+=np.einsum('bvij,bvj->bvi',R[:,use],v)
        hits1.extend(list_hits(p,meshes))
        if j%48==0:print('whole scan',j,len(idx),round(time.monotonic()-start,2),flush=True)
    stamp=lambda h:{int(k):int(count)for k,count in zip(idx,h)if count}
    result=dict(source=stamp(hits0),trial=stamp(hits1),frames=len(idx))
    print('full mesh hit check',result,flush=True)
    assert sum(hits1)==0
    return result


def local(a,r,p,d,act,opt):
    idx=np.searchsorted(p.ix,d['ix'])
    assert np.array_equal(p.ix[idx],d['ix'])
    assert np.array_equal(a.first[p.ix],p.raw)
    assert np.array_equal(a.first[d['ix']],d['rawIndex'])
    ids=p.use
    rows=p.rows[ids]
    drive=act[:,SIDES.index(p.side)]
    assert np.array_equal(np.flatnonzero(drive>0.),rows)
    p.D[ids,0]=drive[rows]
    m,c=motion(a,r,rows)
    cache=Live(a,p.ix,normals=True)
    q,R=cache.pose(m,c,maps=True)
    model=NS(ids=p.ix,lut=np.full(len(a.p),-1,int))
    model.lut[p.ix]=np.arange(len(p.ix))
    dp,dn=coat(a,model,c,opt.layer)
    q+=np.einsum('bvij,bvj->bvi',R,dp)
    print('maximum change from fit bank in mm',float(abs(q*1.e3-p.q[ids]).max()),flush=True)
    p.q[ids]=q*1.e3
    p.R[ids]=R
    z=np.einsum('ij,jvk->ivk',c,a.morphs('NORMAL')[:,p.ix],optimize=True)
    raw=np.einsum('bvij,bvj->bvi',p.R[ids],a.N[p.raw].astype('f')+z+dn)
    v=np.zeros((1,len(p.ix),3),'f');n=v.copy()
    v[:,idx]=d['p']*1.e3;n[:,idx]=d['n']
    stats=inspect_q(p,v,n,raw,opt)
    good=stats[1,:,:6]<=stats[0,:,:6]
    assert np.all(good)
    summary=dict(key=str(d['names'][0]),vertices=len(idx),frames=len(rows),
        strainBefore=stats[0,:,:6].sum(0).astype(int).tolist(),strainAfter=stats[1,:,:6].sum(0).astype(int).tolist(),
        sharpBefore=stats[0,:,8:10].sum(0).astype(int).tolist(),sharpAfter=stats[1,:,8:10].sum(0).astype(int).tolist())
    posed=pose(p,v,ids)
    limit=norm1(posed)
    highest=limit.max(1)
    turn=angle(np.stack([norm(raw),norm(raw+pose(p,n,ids))],axis=2))
    summary.update(maxMm=float(limit.max()),normalDegrees=float(turn.max()),
                normalP99=float(np.percentile(turn[:,idx],99)),maxAt=int(rows[highest.argmax()]),
                anchors={str(k):dict(keyWeight=float(drive[k]),maxMm=float(highest[j]),
                    over40=stats[:,j,8].astype(int).tolist(),over65=stats[:,j,9].astype(int).tolist())
                    for j,k in enumerate(rows)if k in p.pick})
    print('payload',summary,flush=True)
    if opt.pics:view(p,raw,[('Source',0.*v,0.*n),('Revised',v,n)],opt)
    return summary


def pack(opt):
    for who in opt.who:
        a=ready(who,opt.base)
        r=Reader(a,opt.bank)
        weights=np.concatenate([air(a,r.matrices(slice(j,j+1450)))for j in range(0,len(r.store),1450)]).astype('f')
        expected=np.load(W/'work'/'legAstraHipAir'/(who+'.npy'))
        print(who,opt.bank,'source activation error',float(abs(expected-weights).max()))
        m,_,_=take_data(a,'staged34')
        assert air(a,m).max()==0.
        results=dict(actor=who,tag=opt.base,extra=opt.layer,bank=opt.bank,timeline=len(weights),exerciseFrames=len(m))
        candidates=[]
        for side in SIDES:
            p=load(who,side,opt)
            file=seal(who,side,opt)
            d=dict(np.load(file))
            results[side]=local(a,r,p,d,weights,opt)
            candidates.append(d)
            del p
            gc.collect()
        assert len(np.intersect1d(*[z['rawIndex']for z in candidates]))==0
        if opt.full:results['scan']=wide(a,r,candidates,weights,None,opt)
        (path(opt.out,a.who)/'legAstraReachAudit.json').write_text(json.dumps(results,indent=2))
        del a,r
        gc.collect()


if __name__=='__main__':
    t=params()
    t.add_argument('--full',action='store_true')
    t.add_argument('--slot',type=int,default=0)
    t.set_defaults(out='FanPayload',normalcache='FanNormal2',size=404,width=330.)
    pack(t.parse_args())
