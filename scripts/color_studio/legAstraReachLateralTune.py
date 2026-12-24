"""Confine the lateral response to the subspace absent from independent twist tests."""
from legAstraReachLateralVerify import *


def basis(z,opt):
    g,f=z['g'].astype(float),z['f'].astype(float)
    extra=np.load(path('Lateral2',ACTOR)/'legAstraReachBattery.npy').astype(float)
    silent=np.max(abs(extra[5503:32127]),axis=0)<1.e-7
    x=g[:,silent];y=f[:,silent];t=extra[:,silent]
    protected=np.array([5501,5503,5506,26080,26081,26082,60752,61052,62521,62522,62523,62524,61024])
    C=x.T@x/len(g)+opt.ridge*np.eye(x.shape[1])+opt.hold*y.T@y/len(y)
    C+=opt.protect*x[protected].T@x[protected]/len(protected)+1.8*t.T@t/len(t)
    C0=C.copy()
    A=x[np.r_[SAMPLES,61050]]
    for j in range(opt.robust+1):
        b=np.linalg.solve(C,A.T)
        d=b@np.linalg.inv(A@b)[:,:2]
        v=x@d
        high=np.argsort(-np.max(abs(v),1))[:55]
        film=np.argsort(-np.max(abs(y@d),1))[:49]
        C=.57*C+.43*(C0+opt.strength*x[high].T@x[high]/len(high)+opt.peak*y[film].T@y[film]/len(film))
    z['keys']=z['keys'][silent]
    z['cols']=z['cols'][silent]
    z['g']=x;z['f']=y;z['d']=d
    print('silent channels',len(d),'peaks',
          np.round([np.max(abs(vals),0)for vals in [d,x@d,y@d,t@d,x[protected]@d]],4).tolist(),
          'max synthetic',np.max(abs(t[5503:32127]@d)),flush=True)


def risks(a,r,p,z,opt):
    blocks=[]
    for label in ['set178','sweep38']:
        source=np.load(path('LateralCheck2',ACTOR)/('legAstraReachLateral'+label+'.npz'))
        s=source['stats']
        high=np.flatnonzero((s[:,:20]>0.).any(1))
        if label=='set178':
            rows=np.unique(np.r_[high,source['bad'][:,0],SAMPLES])
            rows=np.unique((rows[:,None]+np.arange(-4,5)).ravel())
            m,c=motion(a,r,rows)
        else:
            rows=high[high<5503]
            if len(rows)==0:continue
            mv,cv,_=bank(a,'sweep38')
            m=mv[rows];c=cv[rows]
            del mv,cv
        u=c[:,z['cols']]@z['d']
        blocks.append((m,c,u,rows+(0 if label=='set178'else 100000)))
        print(label,'risk rows',len(rows),flush=True)
    m,c,w,rows=map(np.concatenate,zip(*blocks))
    storage=[]
    for j in range(0,len(m),60):
        sl=slice(j,j+60)
        h=posed(a,p,m[sl],c[sl])
        storage.append((h.q,h.n,h.R))
    q,n,R=map(np.concatenate,zip(*storage))
    return NS(q=q,n=n,R=R,w=w,rows=rows)


def correct(p,s,z,opt):
    idx=p.lut[z['ix']]
    V=np.zeros((len(p.ids),2,6))
    V[idx]=np.concatenate([z['v'],z['n']],2).transpose(1,0,2)
    weights=s.w
    def eval0(matrix):
        delta=np.einsum('bg,vgk->bvk',weights,matrix,optimize=True)
        return s.q+np.einsum('bvij,bvj->bvi',s.R,delta[:,:,:3]),s.n+np.einsum('bvij,bvj->bvi',s.R,delta[:,:,3:])
    def info(q,n,verbose=False):
        H,_,_=all_hits(p,q.astype('f'))
        metric,_=p.measure(q,norm(n))
        if verbose:
            print('  selected set hits',H[s.rows<100000].sum(),'other',H[s.rows>=100000].sum(),'flags',
                [int(t.sum())for t in metric],flush=True)
        return H,metric
    before,source=info(s.q,s.n,True)
    q,n=eval0(V)
    baseline,trial=info(q,n,True)
    for source_tag,alpha in [('set178',s.rows<100000),('stress',s.rows>=100000)]:
        print('  prior changes',source_tag,'flags',[int(np.sum((~x&y)[alpha]))for x,y in zip(source,trial)],
           'hit change',np.c_[s.rows,before,baseline][alpha&(before!=baseline)].tolist()[:18],flush=True)
    visible=np.isin(np.arange(len(p.ids)),idx)
    edges=p.cutedges;faces=p.cutfaces
    length=norm1(p.bind[edges[:,1]]-p.bind[edges[:,0]])
    i,j,k=p.bind[faces].transpose(1,0,2)
    area=norm1(np.cross(j-i,k-i))
    E=sparse.coo_matrix((np.ones(len(edges)),tuple(edges.T)),shape=(len(V),len(V))).tocsr()
    E+=E.T.tocsr()
    S=sparse.diags(visible.astype(float))@(.7*sparse.eye(len(V))+.3*sparse.diags(1./np.maximum(np.asarray(E.sum(1)).ravel(),1.))@E)
    blur=sparse.kron(S,sparse.eye(12),format='csr')
    prior=V.copy()
    def measures(q,n):
        r=norm1(q[:,edges[:,1]]-q[:,edges[:,0]])/length
        a,b,c=q[:,faces].transpose(2,0,1,3)
        u=np.cross(b-a,c-a)
        cs=diag(norm(u),norm(norm(n)[:,faces].sum(2)))
        v=norm1(u)/area
        return [r,-r,cs,v*cs,v]
    origin=measures(s.q,s.n)
    scale=np.array([.012]*3+[.005]*3)
    for iteration in range(13):
        q,n=eval0(V)
        values=measures(q,n)
        pieces=[]
        for g,(ref,test) in enumerate(zip(origin,values)):
            threshold=[.35,-2.,.6,.13,.1][g]
            slack=[.00019,.0002,.00075,.00017,.00017][g]
            limit=np.where(ref>=threshold,threshold+np.minimum((ref-threshold)*.38,slack),np.minimum(ref,threshold)-slack)
            # Preserve signed orientation of pre-existing compressed faces.
            if g==2:limit=np.where((ref>=0.)&(ref<.6),np.maximum(.0001,limit),limit)
            ids,fc=np.nonzero((limit-test)>slack*.03)
            if not len(ids):continue
            vertices=edges[fc]if g<2 else faces[fc]
            loc=ids[:,None],vertices
            P=q[loc];N=n[loc]
            if g<2:
                d=norm(P[:,1]-P[:,0])/length[fc,None]*(1. if g==0 else -1.)
                qgrad=np.stack([-d,d],1);ngrad=np.zeros_like(qgrad)
            else:
                L=norm1(N)[:,:,None]
                e=N/L
                L2=norm1(e.sum(1))[:,None]
                m=e.sum(1)/L2
                e1=P[:,1]-P[:,0];e2=P[:,2]-P[:,0]
                u=np.cross(e1,e2)
                geo=norm(u)
                if g==2:
                    dg=(m-geo*diag(geo,m)[:,None])/norm1(u)[:,None];dm=geo
                elif g==3:dg=m/area[fc,None];dm=u/area[fc,None]
                else:dg=geo/area[fc,None];dm=np.zeros_like(u)
                g1=np.cross(e2,dg);g2=np.cross(dg,e1)
                qgrad=np.stack([-g1-g2,g1,g2],1)
                sumd=(dm-m*diag(dm,m)[:,None])/L2
                ngrad=(sumd[:,None]-e*diag(e,sumd[:,None])[:,:,None])/L
            back=lambda u:np.einsum('nvji,nvj->nvi',s.R[loc],u)
            J=np.concatenate([back(qgrad),back(ngrad)],2)[:,:,None,:]*weights[ids,None,:,None]*scale
            sz=norm1(J.reshape(len(J),-1)).clip(1.e-7)
            col=vertices[:,:,None,None]*12+np.arange(12).reshape(2,6)
            row=np.broadcast_to(np.arange(len(J))[:,None,None,None],col.shape)
            A=sparse.coo_matrix(((J/sz[:,None,None,None]).ravel(),(row.ravel(),col.ravel())),shape=(len(J),V.size)).tocsr()
            pieces.append((A,(limit-test)[ids,fc]/sz))
        if not pieces:break
        A=sparse.vstack([x for x,y in pieces])@blur
        b=np.concatenate([y for x,y in pieces])
        K=A@A.T+sparse.eye(len(b))*.001
        def objective(x):
            y=K@x
            return .5*x@y-x@b,y-b
        sol=minimize(objective,np.zeros(len(b)),jac=True,bounds=[(0.,None)]*len(b),method='L-BFGS-B',
            options=dict(ftol=1.e-12,maxiter=200)).x
        u=(blur.T@(A.T@sol)).reshape(*V.shape)*scale
        if iteration in (0,4,12):print('  step',iteration,'active',len(b),'maximum',float(abs(u).max()),flush=True)
        V+=u
        if abs(u).max()<1.e-7:break
    q,n=eval0(V)
    result,revised=info(q,n,True)
    print('  final additions',[int(np.sum(~x&y))for x,y in zip(source,revised)],'new contacts',s.rows[(before==0)&(result>0)].tolist(),
           'shift mm',norm1(V[...,:3]-prior[...,:3]).max(),'norm',norm1(V[...,3:]-prior[...,3:]).max(),flush=True)
    z['v']=V[idx,:,:3].transpose(1,0,2)
    z['n']=V[idx,:,3:].transpose(1,0,2)


if __name__=='__main__':
    t=verify_options()
    t.add_argument('--peak',type=float,default=2.)
    t.set_defaults(out='Lateral3',hold=10.,protect=.13,ridge=.00065)
    opt=t.parse_args()
    a=ready(ACTOR,opt.base)
    a.has_terminal_source=True
    a.pressure_curve=[.903,.035]
    r=Reader(a,opt.bank)
    z=dict(np.load(path(opt.ref,ACTOR)/'legAstraReachLateralTrial.npz'))
    p=prepare(a,hip_region(a,opt),opt)
    basis(z,opt)
    s=risks(a,r,p,z,opt)
    correct(p,s,z,opt)
    np.savez_compressed(path(opt.out,ACTOR)/'legAstraReachLateralTrial.npz',**z)
