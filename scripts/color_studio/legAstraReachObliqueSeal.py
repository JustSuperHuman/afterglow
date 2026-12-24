"""Isolated optional medial and lateral maps for the artificial high-flexion sweep."""
from legAstraReachObliqueGuard import *


def direction_coefficients(a,m):
    # x columns are the actor's anatomical axes, normalized in world space.
    up=norm(m[...,a.idx['Hips'],:3,1])
    X=lambda name: norm(m[...,a.idx[name],:3,0])
    point=lambda name:position(m[...,a.idx[name],:,:],a.jp[a.idx[name]])
    keys=[]
    for side,sign in zip(SIDES,(1.,-1.)):
        A,B,C=[point(side+part)for part in ('UpLeg','Leg','Foot')]
        d=norm(B-A);e=norm(C-B)
        pulse=smooth((-diag(d,e)-.884)/.043)*smooth((-diag(d,up)-.41)/.54)
        Z=norm(-d-e)
        h=sign*diag(Z,X('Hips')+.26*X(side+'UpLeg')-.13*X(side+'Leg'))/.42
        keys.extend([pulse*smooth(h),pulse*smooth(-h)])
    return np.stack(keys,axis=-1)


def optional(a,s,opt):
    out=path(opt.ref,a.who)
    z=np.load(out/f'legAstraReach{s}Guarded.npz')
    rows=conditions()
    assert np.array_equal(rows,z['rows'])
    ix=z['ix']
    assert np.array_equal(a.first[ix],z['rawIndex'])
    v=z['v'];h=z['h']
    active=(norm1(v).max(0)>0.)|(norm1(h).max(0)>0.)
    names=['Response'+s+'Knee'+k for k in ('Medial','Lateral')]
    w=dict(ix=ix[active],rawIndex=a.first[ix[active]],names=np.array(names),p=v[:,active].astype('f')*.001,n=h[:,active].astype('f'))
    m=np.load(out/f'legAstraReach{s}ObliqueAudit.npz')
    summary=m['stats']
    gap=m['areas']
    new=np.flatnonzero((summary[:,0]==0.)&(summary[:,1]>0.))
    inc=np.flatnonzero(summary[:,0]<summary[:,1])
    note=dict(names=names,n=int(active.sum()),hits=summary[:,:4].sum(0).astype(int).tolist(),
         touched=np.count_nonzero(summary[:,:2],axis=0).tolist(),addedPoses=new.tolist(),higherCounts=inc.tolist(),
         flags=summary[:,4:10].sum(0).astype(int).tolist(),net=summary[:,10:16].sum(0).astype(int).tolist(),
         extrema=summary[:,16:].max(0).tolist(),gapMm=gap[:,[0,2]].min(0).tolist(),totalMl=gap[:,[1,3]].sum(0).tolist())
    return w,note


def paired_hits(model,q,sign):
    vals=[]
    for mesh in model:
        h,t=record(q,mesh.edges,mesh.f,mesh.nodes,9000)
        assert max(h)<9000
        row,k=np.nonzero(np.arange(t.shape[1])<h[:,None])
        i,f=t[row,k].T
        iv=np.column_stack([mesh.edges[i],mesh.f[f]])
        different=(sign[iv].min(1)<0)&(sign[iv].max(1)>0)
        opposite=np.bincount(row[different],minlength=len(q))
        vals.append(np.column_stack([h,opposite]))
    return np.sum(vals,axis=0)


def soft(a,patches,w,idx):
    # The two directional channels on each side are wholly separate
    # from the accepted primary KneePressure shape.
    z=[]
    for sl in (slice(0,1),slice(1,2))if w.shape[1]==2 else (slice(0,2),slice(2,4)):
        part=patches[len(z)]
        use=idx[part['ix']]
        assert use.min()>=0
        project=lambda d:np.einsum('bi,ivj->bvj',w[:,sl].astype('f'),part[d],optimize=True)
        z.append((use,project('p'),project('n')))
    return z


def overlay(q,R,n,items):
    for ix,dx,dn in items:
        q[:,ix]+=np.einsum('bvij,bvj->bvi',R[:,ix],dx)
        n[:,ix]+=np.einsum('bvij,bvj->bvi',R[:,ix],dn)


def bilateral(a,m,c,w,layers,opt):
    ids=np.flatnonzero((a.first<a.offsets[4])&(a.first>=a.offsets[1])&(a.p[:,1]<a.hy+.184))
    lut,f=graph(a,ids)
    base=NS(f=f,edges=edge_set(f))
    sign=np.sign(a.p[ids,0])
    act=np.zeros(len(ids),bool)
    for item in layers:
        select=lut[item['ix']]
        assert np.min(select)>=0
        act[select]=True
    meshes=surface_pair(a.p[ids],base,act)
    primary=[dict(np.load(path('PressurePayload',a.who)/f'legAstraReach{s}KneePressure.npz'))for s in SIDES]
    skin=Live(a,ids)
    normals=a.morphs('NORMAL')[:,ids]
    x0=a.N[a.first[ids]].astype('f')
    H=[];H1=[];delta=[];panels=[]
    active=np.flatnonzero((w>1.e-7).any(1))
    if opt.rings=='max':active=np.arange(len(m)-27,len(m))
    out=path(opt.out,a.who)
    start=time.monotonic()
    for begin in range(0,len(active),9):
        sl=active[begin:begin+9]
        M=m[sl];C=c[sl]
        q,R=skin.pose(M,C,maps=True)
        n=x0+np.einsum('bk,kvi->bvi',C.astype('f'),normals,optimize=True)
        n=np.einsum('bvij,bvj->bvi',R,n)
        overlay(q,R,n,soft(a,primary,knee_pressure(a,M),lut))
        t=q.copy();u=n.copy()
        overlay(t,R,u,soft(a,layers,w[sl],lut))
        H.append(paired_hits(meshes,q,sign))
        H1.append(paired_hits(meshes,t,sign))
        panels0=[]
        for i,j in enumerate(sl):
            # The waist and toe cut planes are stationary in both variants.
            if j<270 or not opt.pics or j not in [270,276,290,296]:continue
            x=anchors(a,M[i:i+1],'Right')
            hip=x['hip'][0];knee=x['knee'][0];foot=x['foot'][0]
            center=(hip+foot)*.5
            up=norm(hip-knee)
            right=np.array([-1.,0.,0.]);behind=np.array([0.,0.,-1.])
            sight=norm(right+.11*behind)
            for title,Q,N in [('Pressure',q,n),('Directional',t,u)]:
                pictures=[]
                for pt,view,width in [(knee+.62*(center-knee),sight,720.),(center-up*58.,sight,307.),
                    (center-up*65.,norm(right+.6*behind),357.),(center-up*98.,norm(behind+.55*right),426.)]:
                    pictures.append(render(Q[i]*1.e3,norm(N[i]),f,np.zeros(len(f),'f'),pt,view,up,width,opt.size,aa=opt.aa))
                pane=np.hstack(pictures)
                label(pane,f'{title}   {conditions()[j,:4].astype(int).tolist()}')
                panels.append(pane)
        if begin%72==0:print('  bilateral',begin,len(active),'sec',round(time.monotonic()-start,1),flush=True)
    before=np.concatenate(H);after=np.concatenate(H1)
    if panels:assert cv2.imwrite(str(out/'legAstraReachObliqueViews.png'),np.vstack(panels))
    result=dict(rows=len(active),before=before.sum(0).tolist(),after=after.sum(0).tolist(),
          introduced=active[(before[:,1]==0)&(after[:,1]>0)].tolist(),
          higherOpposite=active[before[:,1]<after[:,1]].tolist())
    print('  bilateral',result,flush=True)
    np.savez_compressed(path('ObliqueCompare',a.who)/'legAstraReachBoth.npz',rows=active,source=before,trial=after)
    return result


def seal(a,opt):
    out=path(opt.out,a.who)
    ref=path(opt.ref,a.who)
    gates=json.loads((ref/'legAstraReachControlUse.json').read_text())
    result=dict(controls=gates,source=opt.base)
    layers=[]
    for side in SIDES:
        w,note=optional(a,side,opt)
        result[side]=note
        layers.append(w)
    assert not np.intersect1d(*(u['rawIndex']for u in layers)).size
    rows=conditions()
    m=helper_rotations(a,stress_bends(a,rows),a.profile)
    c=np.stack([a.weights(x)for x in m])
    W0=direction_coefficients(a,m)
    for j,s in enumerate(SIDES):
        u=np.load(ref/f'legAstraReach{s}Guarded.npz')['weights']
        assert abs(W0[:,2*j:2*j+2]-u).max()<1.e-11
    inv=m.copy()
    inv[:,:,:3,:]=.38*Rotation.from_rotvec([1.8,-.09,.32]).as_matrix()@m[:,:,:3,:]
    inv[:,:,:3,3]+=np.array([2.,.4,-.3])
    result['rigidError']=float(np.max(abs(direction_coefficients(a,inv)-W0)))
    assert result['rigidError']<1.e-8
    np.savez_compressed(path('ObliqueCompare',a.who)/'legAstraReachAngles.npz',conditions=rows,
         matrix=m,weights=W0.astype('f'),names=np.concatenate([u['names']for u in layers]))
    result['both']=bilateral(a,m,c,W0,layers,opt)
    (out/'legAstraReachMedialReview.json').write_text(json.dumps(result,indent=2))
    if opt.seal:
        assert not result['both']['introduced']
        for side in SIDES:
            assert not any(result[side]['flags'])and not result[side]['addedPoses']
            assert result[side]['hits'][1]<result[side]['hits'][0]
        assert all(u['active']==0 for u in gates.values())
        for side,data in zip(SIDES,layers):
            dest=out/f'legAstraReach{side}KneeDirections.npz'
            assert not dest.exists()
            np.savez_compressed(dest,**data)
            print('sealed optional',dest.name,len(data['ix']),flush=True)


if __name__=='__main__':
    t=guard_parameters()
    t.add_argument('--rings',choices=['all','max'],default='all')
    t.add_argument('--seal',action='store_true')
    t.set_defaults(ref='Oblique6',out='ObliquePayload',size=239)
    opt=t.parse_args()
    for who in opt.who:
        a=model(who,opt)
        seal(a,opt)
        del a
        gc.collect()
