"""Fit a normal-only correction over the small exposed dorsal toe fan at 15101.

Positions, all skin maps and the topology are immutable. Work against the
pose-conditioned custom normal, preserving its offset in neutral poses.
"""
from astraleg_densevisibility import *
from elastic import maps
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve


def ring(a,opt):
    data=np.load(folder('Visible',a.who)/'legAstraDenseLeftVisibility.npz')
    flip=data['reverse']&(data['rows']==15101)
    seeds=np.unique(data['ids'][data['iv'][flip]])
    X=a.p*1000.
    use=mask(a,'Left')&(a.p[:,1]<.109)
    e=a.edges[use[a.edges].all(1)]
    graph0=csr_matrix((np.linalg.norm(X[e[:,1]]-X[e[:,0]],axis=1),(e[:,0],e[:,1])),shape=(len(X),len(X)))
    dist=dijkstra(graph0,directed=False,indices=seeds,min_only=True,limit=opt.radius+21.)
    weight=step((opt.radius-dist)/(.65*opt.radius))*step((X[:,1]-12.)/8.)
    nail=(a.first>=a.offsets[4])&(a.first<a.offsets[5])&(a.p[:,1]<.1)
    weight*=step((cKDTree(X[nail]).query(X)[0]-2.)/6.)
    region=weight>.001
    for _ in range(2):region[np.unique(a.f[region[a.f].any(1)])]=True
    ids=np.flatnonzero(region)
    lut,f=graph(a,ids)
    g=graph0[ids][:,ids]
    g=g+g.T
    g.data=1./g.data.clip(.9,8.)
    from scipy.sparse import diags,eye
    smooth=diags(1./np.asarray(g.sum(1)).ravel().clip(.01))@g
    return ids,f,weight[ids],lut[seeds],smooth


def mesh(v,f):
    q=torch.from_numpy(v)
    i,j,k=torch.from_numpy(f.T).long()
    T=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
    vert=torch.zeros_like(q)
    for z in (i,j,k):vert.index_add_(1,z,T)
    return norm(vert.numpy()),norm(T.numpy())


def pose(a,ids,f,m,w):
    block=Live(a,ids)
    q=[];R=[]
    for i in range(0,len(m),34):
        z,l=block.pose(m[i:i+34],w[i:i+34],maps=True)
        q.append(z*1000.)
        R.append(l)
    q=np.concatenate(q)
    R=np.concatenate(R)
    G,T=mesh(q,f)
    fields=a.morphs('NORMAL')[:,ids]
    source=a.N[a.first[ids]]+(w.astype('f')@fields.reshape(len(w[0]),-1)).reshape(len(w),len(ids),3)
    N=np.einsum('fijk,fik->fij',R,source)
    return R,source,norm(N),G,T


def cosine(N,T,f):
    i,j,k=f.T
    return (norm(N[:,i]+N[:,j]+N[:,k])*T).sum(-1)


def samples(a,r,t,d):
    rows,_,_,_=stress(a,r,t,'Left','Foot',d,92)
    D=drivers(a,r,d['cols'])
    risk=np.argsort(-np.linalg.norm(D[:,5:7],axis=1))[:110]
    on=np.unique(np.r_[rows,np.arange(15095,15121),np.arange(15421,15431),risk,
                       np.arange(0,len(D),483),diverse(D,118)])
    return on,rows,D


def collect(a,r,opt):
    t=table(a.who)
    d=inspect(a,'Left','Foot','Final')
    for file in folder('Final',a.who).glob('*.npz'):apply_patch(a,file)
    ids,faces,weight,seeds,S=ring(a,opt)
    tri=1000.*a.p[ids[faces]]
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    f=faces[(area>2.5)&(weight[faces].max(1)>.001)]
    rows,stressrows,D=samples(a,r,t,d)
    M,W0,L=take_data(a,'staged34')
    m,w=motion(a,r,rows)
    G=W0[:,d['cols']].astype(float)
    film=diverse(G,54)
    F=np.r_[D[rows],G[film]]
    R,src,N,A,B=pose(a,ids,faces,np.concatenate([m,M[film]]),np.concatenate([w,W0[film]]))
    surfaces=B[:,(area>2.5)&(weight[faces].max(1)>.001)]
    init=cosine(N,surfaces,f)
    labels=np.r_[rows,-1-film]
    use=np.isin(labels,stressrows)
    focus=np.isin(labels,[15100,15101,15102,15103])
    normal=(np.linalg.norm(F[:,5:7],axis=-1)<.18)&~focus
    current=(A*N).sum(-1)
    print('localized',len(ids),'active',int((weight>0).sum()),'faces',len(f),'sample',len(labels),flush=True)
    for row in (15100,15101,15102,15103,15107,15425,17451,18091):
        i=np.flatnonzero(labels==row)
        if not len(i):continue
        i=i[0]
        print(row,'raw length',np.linalg.norm(src[i,seeds],axis=1).round(2),
              'vertex dot',current[i,seeds].round(3),'min face cosine',np.round(init[i].min(),3))
    print('before reversed, >45deg, error, focus >45deg',int((init[use]<0.).sum()),int((init[use]<.7071).sum()),
          round(float((1.-init[use]).sum()),2),int((init[focus]<.7071).sum()),flush=True)
    nrm_matrix=R.transpose(0,1,3,2)
    inv=np.linalg.solve(nrm_matrix@R+np.eye(3)*.001,nrm_matrix)
    geometric=norm(np.einsum('fijk,fik->fij',inv,A))
    goal=geometric*np.linalg.norm(src,axis=2,keepdims=True)-src
    influence=weight[None,:,None]
    def fit(cols,priority):
        fields=F[:,cols]
        measures=np.ones_like(current)
        measures[focus]=priority
        measures[normal]*=.9
        strength=step((.980-current)/.36)*.97
        response=goal*strength[...,None]
        cov=np.einsum('rv,ri,rj->vij',measures,fields,fields,optimize=True)
        anchor=24.*(G[:,cols].T@G[:,cols])
        lhs=cov+anchor[None]+np.eye(len(cols))*.38
        rhs=np.einsum('ri,rv,rvk->vik',fields,measures,response,optimize=True)
        result=np.linalg.solve(lhs,rhs).transpose(1,0,2)
        for _ in range(opt.blur):
            result=np.stack([.55*x+.45*S@x for x in result])
        out=np.zeros((F.shape[1],len(ids),3))
        out[cols]=result*influence
        return out.astype('f')
    def evaluate(dx):
        displacement=response(F,dx)
        n=norm(np.einsum('fijk,fik->fij',R,src+displacement))
        c=cosine(n,surfaces,f)
        angle=np.rad2deg(2.*np.arcsin((np.linalg.norm(n-N,axis=2)*.5).clip(0.,1.)))
        return dict(rev=int((c[use]<0.).sum()),shade=int((c[use]<.7071).sum()),
            loss=round(float((1.-c[use]).sum()),3),focus45=int((c[focus]<.7071).sum()),
            focusMin=round(float(c[focus].min()),4),addedRev=int(((c<0.)&(init>=0.)).sum()),
            added45=int(((c<.7071)&(init>=.7071)).sum()),
            normalPeak=round(float(angle[normal].max()),4),filmPeak=round(float(angle[labels<0].max()),5),
            angularPeak=round(float(angle.max()),3),peakRow=int(labels[angle.max(1).argmax()]))
    target=folder(opt.out,a.who)
    info=[]
    for keycols in opt.include:
        cols=np.array([5,6]if keycols=='toe'else list(range(F.shape[1])))
        for priority in opt.focus:
            raw=fit(cols,priority)
            for gain in opt.gain:
                dx=raw*gain
                metric=evaluate(dx)
                name='legAstraDense'+keycols+str(priority)+'x'+str(gain).replace('.','p')
                used=np.max(abs(dx),axis=(0,2))>.00012
                save=ids[used]
                n=dx[cols][:,used]
                data=dict(ix=save,rawIndex=a.first[save],names=d['names'][cols],p=np.zeros_like(n),n=n)
                np.savez_compressed(target/(name+'.npz'),**data)
                print(name,*metric.values(),flush=True)
                info.append(dict(name=name,**metric))
    (target/'legAstraDenseNormalTrials.json').write_text(json.dumps(info,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--radius',type=float,default=19.)
    parser.add_argument('--blur',type=int,default=2)
    parser.add_argument('--out',default='NormalA')
    parser.add_argument('--include',nargs='+',choices=['toe','all'],default=['toe','all'])
    parser.add_argument('--focus',nargs='+',type=int,default=[1,8,35])
    parser.add_argument('--gain',nargs='+',type=float,default=[.55,1.])
    opt=parser.parse_args()
    a,r=asset('mr-color')
    collect(a,r,opt)
