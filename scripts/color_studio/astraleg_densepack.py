"""Batch only the active shape columns and unique skin maps for a material patch."""
from astraleg_densefield import *
from studio import tensor, dual_skin, quat, mul3


class Live:
    def __init__(self,a,ids,normals=False):
        self.a=a
        self.ids=np.asarray(ids)
        raw=a.first[ids]
        j,w,d=a.J[raw],a.W[raw],a.D[raw]
        unique,index,inv=np.unique(np.c_[j,w,d],axis=0,return_index=True,return_inverse=True)
        self.joints,J=np.unique(j[index],return_inverse=True)
        self.J=torch.as_tensor(J.astype(np.int64).reshape(j[index].shape))
        self.W=tensor(w[index])
        self.D=tensor(d[index])
        self.inv=torch.as_tensor(inv.astype(np.int64).ravel())
        self.bind=tensor(a.p[ids])
        self.normal=tensor(a.N[raw])
        fields=[a.morphs('POSITION')[:,ids,:]]
        if normals:fields+=[a.morphs('NORMAL')[:,ids,:]]
        self.active=np.flatnonzero(np.logical_or.reduce([np.any(x!=0.,axis=(1,2))for x in fields]))
        self.fields=[tensor(x[self.active].copy()).view(len(self.active),-1)for x in fields]

    def pose(self,m,w,maps=False):
        m=m[:,self.joints]
        mat=tensor(m[...,:3,:])
        shape=tensor(w[:,self.active])
        R=dual_skin(mat,tensor(quat(m[...,:3,:3])),self.J,self.W,self.D)[:,self.inv]
        v=self.bind+(shape@self.fields[0]).view(len(m),len(self.ids),3)
        q=mul3(R[...,:3],v)+R[...,3]
        if maps:return to_np(q),to_np(R[...,:3])
        if len(self.fields)>1:
            n=self.normal+(shape@self.fields[1]).view(len(m),len(self.ids),3)
            return to_np(q),norm(to_np(mul3(R[...,:3],n)))
        return to_np(q)

    def all(self,m,w,batch=52):
        out=[]
        for i in range(0,len(m),batch):
            out.append(self.pose(m[i:i+batch],w[i:i+batch]))
        return np.concatenate(out)


def area(a,side,group):
    y=a.p[:,1]
    ok=mask(a,side)
    ok&=(y<.231)if group=='Foot'else ((y>.134)&(y<a.hy-.112))
    ids=np.flatnonzero(ok)
    return ids,*graph(a,ids)


def drivers(a,r,cols):
    if max(cols)<len(r.spec['shapes']):
        return r.store[:,np.asarray(cols)+r.num].astype(float)
    return np.vstack([motion(a,r,slice(i,i+1024))[1][:,cols]for i in range(0,len(r.store),1024)]).astype(float)


def report(a,r,t,film,side,group):
    rows,iv,span=groups(t,side,group)
    if not len(rows):return
    ids,lut,f=area(a,side,group)
    contacts=lut[a.welded[iv]]
    assert contacts.min()>=0
    live=Live(a,ids)
    print(a.who,side,group,'vertices',len(ids),'faces',len(f),'transforms',len(live.J),
          'joints',len(live.joints),'keys',[a.names[j].replace(side,'')for j in live.active],flush=True)
    picks,cnt=np.unique(rows,return_counts=True)
    m,w=motion(a,r,picks[:6])
    normal=to_np(Skin(a,ids,normals=False).evaluate(m,w,False)[0])
    alt=live.pose(m,w)
    err=abs(normal-alt).max()*1000.
    print('compressed max error (mm)',err)
    M,F,L=film
    start=time.monotonic()
    body=live.all(M,F)
    t1=time.monotonic()
    surf=Surface(a.p[ids],f)
    surf.count(body[:3])
    t2=time.monotonic()
    count=surf.count(body[:120])
    t3=time.monotonic()
    print('projection sec',round(t1-start,2),'estimated 66k projection+scan sec',round((t1-start)*66106/840+(t3-t2)*66106/120,1),flush=True)
    if group=='Foot':
        verts=np.unique(contacts)
        low=body[:,:,1].min(0)*1.e3
        y=a.p[ids,1]*1.e3
        print('below 1.5mm',np.count_nonzero(low<1.5),np.count_nonzero(low[verts]<1.5),'from',len(verts),
              'bind y',np.percentile(y[verts],[0,5,95,100]).round(2),'shot y',np.percentile(low[verts],[0,5,95,100]).round(2))
        print('active hits fully pinned',np.count_nonzero(np.max(low[contacts],1)<1.5))
    names=control_names(a,'Knee',side)if group=='Knee'else control_names(a,'Ankle',side)+control_names(a,'Toes',side)
    cols=[a.names.index(k)for k in names]
    D=drivers(a,r,cols)
    G=F[:,cols].astype(float)
    cov=D.T@D/len(D)+np.eye(len(cols))*.001
    print('film singular values',np.linalg.svd(G,compute_uv=False).round(5))
    for penalty in [0,400,40000]:
        H=np.linalg.inv(cov+penalty*G.T@G/len(G))
        fit=H@D[picks].T
        fit/=np.sum(D[picks].T*fit,axis=0)
        vis=np.max(abs(G@fit),axis=0)
        overall=np.max(abs(D@fit),axis=0)
        print('penalty',penalty,'sensitivity',np.percentile(vis,[0,50,100]).round(4),'peak',vis[cnt.argmax()].round(4),
              'dense',np.percentile(overall,[0,50,100]).round(3),'peak',overall[cnt.argmax()].round(3),flush=True)


if __name__=='__main__':
    opt=parse().parse_args()
    for who in opt.who:
        a,r=asset(who)
        t=table(who)
        film=take_data(a,'staged34')
        for group in opt.group:
            for side in opt.side:report(a,r,t,film,side,group)
        del a,r,t,film
        gc.collect()
