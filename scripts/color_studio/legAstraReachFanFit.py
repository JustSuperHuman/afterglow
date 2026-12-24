"""Compare a tiny number of pose-local sparse maps against ideal per-frame smoothing."""
from legAstraReachFanCache import *
from scipy.sparse import coo_matrix,csr_matrix,diags
from scipy.sparse.linalg import spsolve


def smooth(x):
    y=np.clip(x,0.,1.)
    return y*y*(3.-2.*y)


def drivers(f,mode=1,settings=None):
    lift=f[:,-4]-f[:,-2]
    x,y,z,b,a0,a1,sp=f[:,[1,2,3,7,14,15,22]].T
    p,q,t,k,u,v,w,g=settings or [285.,185.,.18,.51,.36,.4,.21,1.]
    a=smooth((lift-p)/q)*smooth((t-np.cos(np.deg2rad(b)))/k)*smooth((u+y+v*a0-a1)/w)*g
    if mode==1:return a[:,None]
    if mode==2:r=smooth((x-.185)/.43)
    elif mode==3:r=smooth((f[:,10]-.05)/.56)
    elif mode==4:r=smooth((f[:,8]-.18)/.56)
    elif mode==5:r=smooth((f[:,9]+.1)/.40)
    elif mode==6:r=smooth((f[:,14]-.06)/.27)
    else:raise ValueError(mode)
    return np.column_stack([a*(1.-r),a*r])


def load(who,side,opt):
    src=path(opt.cache,who)/f'legAstraReachFan{side}Data.npz'
    p=NS(**dict(np.load(src)))
    p.who=who;p.side=side
    p.D=drivers(p.gates,opt.mode,opt.settings)
    p.use=np.flatnonzero(p.D.sum(1)>1.e-6)
    raw=np.load(path('FanTrace',who)/f'legAstraReachFields{side}.npz')
    allD=drivers(raw['f'],opt.mode,opt.settings)
    p.allD=allD
    ids=np.flatnonzero(allD.sum(1)>1.e-6)
    untracked=np.setdiff1d(ids,p.rows)
    print(who,side,'use',len(ids),'other',int(np.count_nonzero(raw['ph'][ids]<1.e-6)),'uncached',untracked[:16],flush=True)
    assert not len(untracked)
    p.surface=Surface(p.bind,p.faces)
    e,f=pairs(p.faces)
    p.ridge=e
    p.hinge=f
    p.weight=p.mask[e].mean(1)
    p.flat=p.bind[p.faces]
    p.area=norm1(np.cross(p.flat[:,1]-p.flat[:,0],p.flat[:,2]-p.flat[:,0]))
    p.length=norm1(p.bind[p.edges[:,0]]-p.bind[p.edges[:,1]])
    p.inner=p.mask[p.faces].max(1)>0.
    p.einner=p.mask[p.edges].max(1)>0.
    p.step=smoothing(p,opt)
    return p


def smoothing(p,opt):
    t=p.flat
    u=t[:,[1,2,0]]-t
    v=t[:,[2,0,1]]-t
    cos=((u*v).sum(2)/p.area[:,None].clip(1.e-4)).clip(.04,5.)
    vals=(cos**opt.cot).ravel()
    jj,kk=p.faces[:,[1,2,0]].ravel(),p.faces[:,[2,0,1]].ravel()
    adj=csr_matrix((vals,(jj,kk)),shape=(len(p.local),)*2)
    adj=adj+adj.T
    op=diags(1./np.asarray(adj.sum(1)).ravel().clip(.0001))@adj
    I=sparse.eye(len(p.local))
    return (.47*I+.53*op).astype('f').tocsr()


def soften(p,Q,n):
    b=len(Q)
    src=Q.transpose(1,0,2).reshape(len(p.local),-1).astype('f')
    v=src.copy()
    for _ in range(n):v=p.step@v
    return (v-src).reshape(len(p.local),b,3).transpose(1,0,2)


def clip(d,limit):
    return d/(1.+(norm1(d)[:,:,None]/limit)**4)**.25


def target(p,ids,opt):
    q=p.q[ids]
    width=opt.steps
    d=soften(p,q,width)
    if opt.restore:
        lost=d+soften(p,d,width)
        d=d-opt.restore*lost
    if opt.normal:
        n=np.stack([vertex_normals(t,p.faces)for t in q])
        d=d*(1.-opt.normal)+opt.normal*n*(d*n).sum(2,keepdims=True)
    d*=p.mask[None,:,None]*opt.gain
    return clip(d,opt.bound)


def to_local(p,d,ids):
    R=p.R[ids]
    return np.linalg.solve(R,d[...,None])[...,0]


def pose(p,Z,ids):
    D=p.D[ids]
    d=np.einsum('ik,knj->inj',D,Z,optimize=True)
    return np.einsum('bnij,bnj->bni',p.R[ids],d)


def adapt(p,stencils,ids,power=0.):
    C=p.D[ids]
    h=C.sum(1)
    T=C/h[:,None].clip(1.e-6)
    select=C*(h[:,None]**power)
    inv=np.linalg.solve(select.T@T+np.eye(C.shape[1])*.03,select.T)
    return np.einsum('kb,bvi->kvi',inv,stencils,optimize=True)


def correct(p,opt):
    ids=p.use
    d=target(p,ids,opt)
    local=to_local(p,d,ids)
    v=adapt(p,local,ids,opt.power)
    return v


def shadow(p,v,opt):
    ids=p.use
    before=p.q[ids]
    after=before+pose(p,v,ids)
    delta=np.stack([vertex_normals(z,p.faces)-vertex_normals(q,p.faces)for q,z in zip(before,after)])
    # Preserve authored fine relief. Fit only the change due to the shape.
    nc=to_local(p,delta,ids)
    C=p.D[ids]
    weight=C.sum(1)**opt.power
    inv=np.linalg.solve(C.T@(C*weight[:,None])+np.eye(C.shape[1])*.01,(C*weight[:,None]).T)
    normals=np.einsum('kb,bvi->kvi',inv,nc,optimize=True)
    normals*=smooth(p.mask[None,:,None]/.19)
    return normals


def quality(p,Q,N):
    x=Q[:,p.faces]
    w=np.cross(x[:,:,1]-x[:,:,0],x[:,:,2]-x[:,:,0])
    area=norm1(w)
    nf=w/area[:,:,None].clip(1.e-7)
    cos=(nf*norm(N[:,p.faces].sum(2))).sum(2)
    turn=angle(nf[:,p.hinge])
    ratios=area/p.area[None,:]
    signed=ratios*cos
    ratio=norm1(Q[:,p.edges[:,0]]-Q[:,p.edges[:,1]])/p.length[None]
    el=p.einner
    fa=p.inner
    ri=p.weight>.5
    reports=dict(edge=(ratio[:,el]<.35).sum(1),area=(ratios[:,fa]<.1).sum(1),
        signed=(signed[:,fa]<.13).sum(1),reversed=(cos[:,fa]<=0.).sum(1),
        low=(cos[:,fa]<.60).sum(1),peak=turn[:,ri].max(1),p95=np.percentile(turn[:,ri],95,axis=1),
        strong=(turn[:,ri]>40).sum(1),sharp=(turn[:,ri]>65).sum(1),
        risk=np.sum(np.maximum(turn[:,ri]-32.,0.)**2,axis=1))
    scores=np.column_stack(list(reports.values()))
    return scores


def hits(p,Q):
    mesh=p.surface
    cnt,pairs=record(Q.astype('f'),mesh.edges,mesh.f,mesh.nodes,500)
    assert np.max(cnt)<500
    return cnt


def score(p,v,n,opt,tag):
    ids=p.use
    original=tag=='source'
    dt=pose(p,v,ids)
    n1=norm(p.n[ids]+pose(p,n,ids))
    q=(p.q[ids]+dt).astype('f')
    sections=[]
    for j in range(0,len(q),20):sections.append(quality(p,q[j:j+20],n1[j:j+20]))
    result=np.concatenate(sections)
    cuts=hits(p,q)
    amounts=norm1(dt).max(1)
    result=np.column_stack([result,cuts,amounts])
    if not original:
        severity=np.maximum(result-p.baseline,0.)
        worsened=severity[:,[0,1,2,3,4,10]].sum(0)
    else:
        p.baseline=result
        worsened=np.zeros(6)
    print(tag,'strain',result[:,:5].sum(0).astype(int),'cuts',int(cuts.sum()),'peak/p95',np.round(result[:,5:7].max(0),1),
          '>40/>65/risk',result[:,7:10].sum(0).astype(int),'max',round(float(amounts.max()),2),'worse',worsened.astype(int),flush=True)
    for k in p.pick:
        if k not in p.rows[ids]:continue
        r=np.flatnonzero(p.rows[ids]==k)[0]
        print(' ',int(k),np.round(result[r],2),flush=True)
    return result


def panel(p,columns,opt):
    pages=[]
    for j,k in enumerate(p.pick):
        idx=p.where[j]
        mid,cam,diagonal,up=p.cams[idx]
        view=NS(faces=p.allF)
        tiles=[]
        for label0,v,n in columns:
            pos=p.allQ[j].copy()
            ns=p.allN[j].copy()
            if label0=='Ideal':pos[p.take]+=target(p,[idx],opt)[0]
            else:
                pos[p.take]+=pose(p,v,[idx])[0]
                ns[p.take]+=pose(p,n,[idx])[0]
            title=str(int(k))+' '+label0 if label0=='Source'else label0
            if label0=='Authored':ns=norm(ns)
            else:ns=None
            tiles.append(tile(view,pos,title,mid,cam,up,opt,n=ns))
        pages.append(np.hstack(tiles))
    out=path(opt.out,p.who)
    assert cv2.imwrite(str(out/f'legAstraReachFan{p.side}.png'),np.vstack(pages))


def main(opt):
    for who in opt.who:
        for side in opt.sides:
            p=load(who,side,opt)
            blank=np.zeros((p.D.shape[1],len(p.ix),3))
            score(p,blank,blank,opt,'source')
            v=correct(p,opt)
            n=shadow(p,v,opt)
            result=score(p,v,n,opt,'trial')
            save=path(opt.out,p.who)/f'legAstraReachFan{p.side}.npz'
            np.savez_compressed(save,ix=p.ix,raw=p.raw,v=v,n=n,rows=p.rows[p.use],D=p.D[p.use],source=p.baseline,trial=result)
            if opt.pics:
                panel(p,[('Source',blank,blank),('Ideal',blank,blank),('One map'if opt.mode==1 else 'Two maps',v,n),
                         ('Authored',v,n)],opt)
            del p
            gc.collect()


def parameters():
    p=parser()
    p.add_argument('--sides',nargs='+',default=['Right','Left'])
    p.add_argument('--cache',default='Fan163')
    p.add_argument('--pics',action='store_true')
    p.add_argument('--mode',type=int,default=1)
    p.add_argument('--settings',type=float,nargs=8)
    p.add_argument('--steps',type=int,default=24)
    p.add_argument('--cot',type=float,default=.69)
    p.add_argument('--restore',type=float,default=.10)
    p.add_argument('--gain',type=float,default=1.)
    p.add_argument('--normal',type=float,default=.20)
    p.add_argument('--power',type=float,default=1.)
    p.add_argument('--bound',type=float,default=5.)
    p.set_defaults(who=['ms-color'],size=278,aa=1,out='FanTrial')
    return p


if __name__=='__main__':main(parameters().parse_args())
