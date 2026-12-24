"""Optional very localized restraint on a synthetic reach after the real-cycle fit."""
from astrawaist_densebalance import *
torch.set_num_threads(2)
set_num_threads(2)


def setup(a,r,p,t,cache,o):
    full=archive(path(a.who,o.audit,'library-new.npz'))
    rows=full['which'][full['stats'][:,:5].sum(1)>0.]
    rows=np.union1d(rows,archive(path(a.who,o.focus,'library-new.npz'))['which'])
    rows=np.union1d(rows,[25323,25325,52662,28949])
    local_pose(a,p,cache,r,rows)
    p.nr=len(rows)
    M,C,_=battery(a)
    target=[4993]
    s,base,trial=cache
    m=M[target]
    mats=dual_skin(tensor(m[:,:,:3,:]),tensor(quat(m[:,:,:3,:3])),s.j,s.w,s.d)
    old,_=pose(s,base,tensor(C[target]),mats)
    cur,n=pose(s,trial,tensor(C[target]),mats)
    p.original=np.concatenate([p.original,to_np(old)])
    p.q=np.concatenate([p.q,to_np(cur)])
    p.N=np.concatenate([p.N,to_np(n)])
    p.R=np.concatenate([p.R,to_np(mats[...,:3])])
    F,G=basis(a,r)
    H,inv=kernel(a,r,F,G,p,rows,o)
    mapped=np.vstack((G[rows],C[target][:,t.cols]))@H
    return H,inv,mapped


def focus(p,q,o):
    if not o.restore:return [],0.
    barriers=[]
    def add(ri,ids,g,rhs,slack):
        correction=np.sum((q[ri,ids]-p.q[ri,ids])*g)
        barriers.append((np.array([ri]),np.array([ids]),np.array([g]),np.array([rhs+correction]),np.array([slack])))
    k=np.searchsorted(p.rows,25323)
    tri=p.faces
    a,b,c=q[k,tri].transpose(1,0,2)
    u=b-a;v=c-a
    A=np.cross(u,v)
    l=np.linalg.norm(A,axis=1)
    i=np.argmin(np.where(p.ft,l/p.A.numpy(),1.e9))
    rest=p.A.numpy()[i]
    area=l[i]/rest
    n=p.N[k,tri[i]].sum(0)
    n=n/np.linalg.norm(n)
    orientation=float(A[i]@n/rest)
    for axis,rhs in [(n,.006-orientation),(A[i]/l[i],.115-area)]:
        gj=np.cross(v[i],axis)/rest
        gk=np.cross(axis,u[i])/rest
        add(k,tri[i],[-gj-gk,gj,gk],rhs,.004)
    k=np.searchsorted(p.rows,52662)
    l,h=p.edges.T
    e=q[k,h]-q[k,l]
    length=np.linalg.norm(e,axis=1)
    tiny=length/p.L.numpy()
    i=np.argmin(np.where(p.et,tiny,1.e9))
    g=e[i]/(length[i]*p.L.numpy()[i])
    add(k,[l[i],h[i],l[i]],[-g,g,np.zeros(3)],.358-tiny[i],.003)
    print('  relative area, signed projection, short edge',np.round([area,orientation,tiny[i]],6).tolist(),flush=True)
    loss=max(.111-area,0.)+max(.001-orientation,0.)+max(.354-tiny[i],0.)
    if o.protect:
        # Include a small reserve for the neighboring frames of the same motion.
        for key in [25324,25325,25326,25327]:
            k=np.searchsorted(p.rows,key)
            ids=p.faces
            active=p.ft
            def face_area(src):
                a,b,c=src[k,ids].transpose(1,0,2)
                return np.linalg.norm(np.cross(b-a,c-a),axis=1)/p.A.numpy()
            ref=face_area(p.original)
            d=face_area(q)
            for i in np.flatnonzero((d<.128)&(ref>=.1)&active):
                x,y,z=q[k,ids[i]]
                v=y-x;u=z-x
                n=np.cross(v,u)
                n=n/np.linalg.norm(n)
                rest=p.A.numpy()[i]
                gj=np.cross(u,n)/rest;gk=np.cross(n,v)/rest
                add(k,ids[i],[-gj-gk,gj,gk],.111-d[i],.005)
                loss+=max(.104-d[i],0.)*5.
        k=np.searchsorted(p.rows,28949)
        e=q[k,h]-q[k,l]
        length=np.linalg.norm(e,axis=1)
        tiny=length/p.L.numpy()
        i=np.argmin(np.where(p.et,tiny,1.e9))
        g=e[i]/(length[i]*p.L.numpy()[i])
        add(k,[l[i],h[i],l[i]],[-g,g,np.zeros(3)],.353-tiny[i],.005)
        loss+=max(.351-tiny[i],0.)*5.
    return barriers,loss


def pin(o):
    a,folder=start(o.who,o.reference,o.dest)
    t=stacked(a,[o.layer]);assert not t.added and not np.any(t.n)
    r=Reader(a,o.timeline)
    p=measure_patch(a,t,0.,False)
    cache=target_fields(a,p,t,True)
    H,inv,Y=setup(a,r,p,t,cache,o)
    q=p.q
    add=np.zeros((len(H),p.n,3))
    best=np.inf
    known=set()
    hold=[]
    for n in range(o.rounds+1):
        ri,iv=detect(p,q)
        active=ri<p.nr
        bank=~active
        barrier,score=focus(p,q,o)
        count=active.sum()*10000+bank.sum()*100+score
        print('round',n,'real',active.sum(),'bank',bank.sum(),'score',round(count,6),flush=True)
        if count<best:best=count;delta=add.copy()
        if n==o.rounds or count<=1.e-7:break
        fresh=[]
        for k,row in enumerate(np.c_[ri,iv]):
            if tuple(row) not in known:fresh.append(k)
            known.add(tuple(row))
        if fresh:
            for mode,mask in [(False,bank),(True,active)]:
                take=np.asarray([k for k in fresh if mask[k]],int)
                if not len(take):continue
                o.clear=mode
                o.reserve=.22
                o.opening=o.gap if not mode else .006
                hold.extend(support_planes(p,q,ri[take],iv[take],o))
        assert hold or barrier
        q,add=solve_contact(p,hold+barrier,H,Y,inv,o)
    assert best<1.
    print('selected change',np.linalg.norm(delta,axis=2).max(),'max mm / control',flush=True)
    t.p+=delta[:,p.lut[t.ix]]*.001
    t.p[np.max(abs(t.p),axis=2)<.00000020]=0.
    live=np.any(t.p!=0.,axis=(0,2))
    t.p=t.p[:,live];t.n=t.n[:,live];t.ix=t.ix[live]
    publish_trial(a,t,folder,o.dest)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dest')
    ap.add_argument('--who',default='ms-color')
    ap.add_argument('--reference',default='figure177')
    ap.add_argument('--timeline',default='set178')
    ap.add_argument('--layer',default='waistAstraDenseCrease178k')
    ap.add_argument('--audit',default='Full178k')
    ap.add_argument('--focus',default='Chart178')
    ap.add_argument('--gap',type=float,default=.014)
    ap.add_argument('--restore',action='store_true')
    ap.add_argument('--protect',action='store_true')
    ap.add_argument('--rounds',type=int,default=8)
    ap.add_argument('--limit',type=float,default=.26)
    ap.add_argument('--slack',type=float,default=.00002)
    ap.add_argument('--abs-shape',type=float,default=.00001)
    ap.add_argument('--lap',type=float,default=8.4)
    ap.add_argument('--pin',type=float,default=520.)
    ap.add_argument('--bank-pin',type=float,default=109.)
    ap.add_argument('--hold',type=float,default=370000.)
    ap.add_argument('--ridge',type=float,default=.0012)
    ap.add_argument('--stress',type=float,default=2.8)
    ap.add_argument('--anchors',nargs='+',type=int,default=[5496,5502,5504,5511,9992,26079,26081,
                    25327,25408,30881,30886,30917,37784,61052,60752,62522,60858,61705])
    ap.add_argument('--bank-anchors',nargs='+',type=int,default=[2851,2852,5135,5071,5027,5170,3313,4604])
    pin(ap.parse_args())
