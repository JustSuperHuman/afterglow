"""Fit and save only existing cervical keys, carrying the skin's custom normal offsets along."""
import argparse,json
from pathlib import Path
from astraskin_dense_margin import *
from astraleg_densepack import Live

def angle(a,b):
    return np.degrees(np.arccos((norm(a)*norm(b)).sum(-1).clip(-1.,1.)))
def units(x):
    return np.asarray(x,dtype=np.float32)
def avoid_chain(a,d,p,initial):
    # The rear link at the top of a hammer curl has only .012 mm clearance.
    # Constrain the smooth head response in that motion's coefficient range.
    # Keep the high, opposite shoulder reach neutral at the same time.
    labels,mat,X=motions(a,['staged34'])
    U=d.staged
    assert np.max(abs(X[:,p.cols]-U))<1.e-6
    curl=np.array([k.startswith('staged34/curl/') for k in labels])
    G=U[curl]
    assert len(G)==120
    F=d.bank
    A=F.T@F/len(F)+8.*U.T@U/len(U)+np.eye(18)*.00032
    M=np.vstack([F[15601],F[53190]])
    b=np.array([1.,0.])
    C=np.vstack([G[38:87:2],U[::3],-U[::3]])
    c=np.r_[np.full(len(G[38:87:2]),.0003),np.full(len(U[::3]),-.027),np.full(len(U[::3]),-.047)]
    for j in range(6):
        def objective(x):
            t=x-initial
            return .5*t@A@t,A@t
        result=minimize(objective,initial,jac=True,method='SLSQP',
                constraints=[dict(type='eq',fun=lambda x:M@x-b,jac=lambda x:M),
                             dict(type='ineq',fun=lambda x:C@x-c,jac=lambda x:C)],
                options=dict(ftol=1.e-11))
        assert result.success,result.message
        x=result.x
        hot=np.argsort(F@x)[:12]
        if (F@x).min()>=-.251:break
        C=np.vstack([C,F[hot]])
        c=np.r_[c,np.full(len(hot),-.25)]
    print('chain-aware response range',np.percentile(G@x,[0,50,100]),'nape extremes',(F@x)[d.rows].round(4),flush=True)
    return x
def external(a,p,d,gate):
    # A few full-motion extrema and ordinary repetitions, disjoint from the
    # validation stage. Never duplicate the whole capture in memory.
    r=Reader(a,'set100')
    F=d.bank
    selector=F@gate
    rows=np.unique(np.r_[p.rows,diverse(F[::11],105)*11,np.argsort(abs(selector))[-32:]])
    mat=r.matrices(rows)
    X=r.coefs(rows).astype(float)
    labels,M,U=motions(a,['staged34'])
    film=diverse(U[:,p.cols],38)
    weights=np.r_[np.where(np.isin(rows,p.rows),4.2,1.),np.full(len(film),6.)]
    return a.canonical(np.concatenate([mat,M[film]]),'Spine2'),np.concatenate([X,U[film]]),weights
def transport(a,p,d,gate,delta,opt):
    m,w,weights=external(a,p,d,gate)
    used=length(delta)>.0002
    support=used.copy()
    # Smoothly fade the transported normal into its unchanged neighbours.
    for _ in range(2):support[np.unique(p.faces[support[p.faces].any(1)])]=True
    local=np.flatnonzero(support)
    ids=p.ids[local]
    tri=mapped_faces(a,ids)
    fade=np.clip(length(delta[local])/.08,0.,1.)
    for j in range(3):
        np.maximum.at(fade,tri[:,j],np.max(fade[tri],axis=1)*.42)
    body=Live(a,ids,normals=True)
    active=body.active
    baseN=body.normal.numpy()
    den=body.fields[1].numpy()
    responses=[]
    F=w[:,p.cols].astype(float)
    G=F@gate
    for k in range(0,len(m),12):
        s=slice(k,k+12)
        Q,R=body.pose(m[s],w[s],maps=True)
        Q=Q.astype(float)*1000.
        alter=shifted(Q,R,G[s],delta[local])
        raw=baseN+(w[s][:,active]@den).reshape(len(Q),len(ids),3)
        authored=norm(np.einsum('bvij,bvj->bvi',R,raw))
        prev=np.array([vertex_normals(q,tri) for q in Q])
        post=np.array([vertex_normals(q,tri) for q in alter])
        # Retain intended shading. Downweight unreliable differences where
        # the initial pose was folded through itself and reversed a face.
        clean=step((angle(authored,prev)-10.)/22.)*step(abs(G[s])/.71)[:,None]
        target=norm(post+(authored-prev)*(1.-clean[...,None]))
        inv=np.linalg.inv(R)
        back=norm(np.einsum('bvij,bvj->bvi',inv,target))*length(raw)[...,None]
        correction=back-raw
        correction*=np.clip(.64/(length(correction)+1.e-7),0.,1.)[...,None]
        responses.append(correction*fade[None,:,None])
    out=np.concatenate(responses).reshape(len(m),-1)
    # A rank-one normal projection keeps the correction exactly zero whenever
    # the positional response is zero, including the neutral bind pose.
    coeff=(G*weights)@out/(G@(G*weights)+.001)
    cube=np.zeros((len(p.cols),len(p.ids),3),'f')
    first=gate[:,None]*coeff[None]
    if opt.flex>0.:
        # Optional ridge fit of residual articulation. Zero in the compact pass.
        lhs=F.T*weights
        residual=np.linalg.solve(lhs@F+.15*np.eye(len(gate)),lhs)@(out-F@first)
        first+=residual*opt.flex
    cube[:,local]=(first*opt.shade).reshape(len(gate),len(local),3)
    return cube
def save(a,p,mode,opt):
    data=cached(opt.tag,p.kind)
    assert np.array_equal(p.raw,data.raw)
    gate,field=profile(data,p.kind,mode)
    if opt.chain and p.kind=='nape':
        gate=avoid_chain(a,data,p,gate)
        x=form(p= data,low=7.55,high=2.05,under=4.5,over=1.48,tilt=.055,depth=-7.,span=42.)
        field=relief(data,x,gate,.14,6.3)
    # Feather machine-epsilon displacements away, including the last support ring.
    field*=step(length(field)/.003)[:,None]
    delta=gate[:,None,None]*field[None]
    dn=transport(a,p,data,gate,field,opt)
    used=((length(delta).max(0)>.0001)|(length(dn).max(0)>1.e-5))
    ids=p.ids[used]
    names=[a.names[k]for k in p.cols]
    dest=W/opt.name/a.who
    dest.mkdir(parents=True,exist_ok=True)
    file=dest/(opt.name+'-'+p.kind.title()+'.npz')
    if file.exists():raise FileExistsError(file)
    np.savez(file,ix=ids,rawIndex=a.first[ids],names=names,p=units(delta[:,used]*.001),n=units(dn[:,used]))
    stats=dict(bindRange=[p.b[used].min(0).tolist(),p.b[used].max(0).tolist()],vertices=len(ids),jointCount=len(a.joints),keys=names)
    print('saved',file,stats['vertices'],'peak field',round(float(length(field).max()),4),flush=True)
    for key,X in [('dense',data.bank),('studio',data.staged)]:
        g=X@gate
        peak=length(field).max()*abs(g)
        bounds=np.percentile(peak,[0,50,90,95,99,100])
        stats[key]=dict(rows=len(X),peakDisplacementMm=bounds.tolist())
        print(key,len(X),'peak control displacement mm p0/50/90/95/99/100',bounds.round(4),flush=True)
    gt=data.k@gate
    pos=shifted(data.q,data.R,gt,field)
    geo=np.array([vertex_normals(q,p.faces) for q in pos])
    d_raw=(data.k@dn.reshape(len(gate),-1)).reshape(data.q.shape)
    nfield=a.morphs('NORMAL')[:,p.ids]
    w=Reader(a,'set100').coefs(data.rows)
    raw=a.N[p.raw]+(w@nfield.reshape(len(w[0]),-1)).reshape(data.q.shape)
    new_n=norm(np.einsum('bvij,bvj->bvi',data.R,raw+d_raw))
    active=(length(field)>.1)
    for label,g,n in [('old',np.array([vertex_normals(q,p.faces)for q in data.q]),data.n),('geometry',geo,data.n),('corrected',geo,new_n)]:
        err=angle(g[:,active],n[:,active])
        stats[label]=np.percentile(err,[50,90,95,99,100]).tolist()
        print(label,'normal error deg p50/90/95/99/100',np.round(stats[label],2),flush=True)
    np.savez(OUT/(opt.name+'-'+p.kind+'-gate.npz'),gate=gate,ix=ids,rawIndex=a.first[ids],field=field[used])
    return stats
def run():
    ar=argparse.ArgumentParser()
    ar.add_argument('tag')
    ar.add_argument('name')
    ar.add_argument('--mode',type=int,default=2)
    ar.add_argument('--flex',type=float,default=0.)
    ar.add_argument('--shade',type=float,default=.95)
    ar.add_argument('--chain',action='store_true')
    args=ar.parse_args()
    assert args.name.startswith('skinAstraDense') and args.name.isalnum()
    a=ready('mr-color',args.tag)
    summary={}
    for kind in ('chest','nape'):
        p=region(a,kind)
        summary[kind]=save(a,p,args.mode,args)
    save_summary(args.name+'-stats',summary)
if __name__=='__main__':run()
