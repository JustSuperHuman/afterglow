"""Collision screen of hands, limbs and nails against the separate head shells.
Test crossing edges in both directions. Save the two sides of every ring
so that shoulder corrections can be fitted to the actual contact surface.
"""
from arm_envelope import *
from attachments import head
from body_check import Surface,record,set_num_threads,ready
from types import SimpleNamespace

class External:
    def __init__(self,a):
        self.skin=head(a)
        self.groups=[]
        k=self.skin
        self.count=len(k.p)
        self.extra=[]
        for j in np.unique(k.J):
            w=((k.J==j)*k.w).sum(1)
            take=np.flatnonzero(w>1.e-7)
            if not len(take):continue
            p=np.column_stack([k.p[take],np.ones(len(take))])*w[take,None]
            t=torch.as_tensor(take,dtype=torch.long,device=DEFAULT_DEVICE)
            self.groups.append((int(j),t,tensor(p)))
        for node,(lo,hi) in k.offsets.items():
            self.extra.append(np.full(hi-lo,node,dtype='<U16'))
        self.nodes=np.concatenate(self.extra)
    def positions(self,m):
        out=torch.zeros((len(m),self.count,3),dtype=torch.float32,device=DEFAULT_DEVICE)
        t=tensor(m)
        for j,ids,w in self.groups:
            v=w@t[:,j,:3,:].transpose(1,2)
            out[:,ids]+=v
        return out

def combine(a,o):
    k=External(a)
    mark=sources(a)
    # Stay out of the collar and welded neck. Include the fingernail
    # shells, which are separate islands on each hand and foot.
    x=a.p[:,0];y=a.p[:,1]
    nails=(a.first>=a.offsets[4])&(a.first<a.offsets[5])
    for side,sign in enumerate([1.,-1.]):
        use=nails&(x*sign>=0.)
        mark[use&(y>a.hy)]=8+side
        mark[use&(y<=a.hy)]=1+side
    ids=np.flatnonzero((mark>=4)|((mark>0)&(mark<3)))
    p=np.vstack([a.p[ids],k.skin.p])
    rel=np.full(len(a.p),-1,int)
    rel[ids]=np.arange(len(ids))
    f=rel[a.f];f=f[(f>=0).all(1)]
    face=k.skin.f+len(ids)
    arms=Surface(p,f)
    skull=Surface(p,face)
    # Each box tree is looked up using edges of the other mesh.
    arms.edges,skull.edges=skull.edges,arms.edges
    return ids,mark[ids],k,[arms,skull]

def clock_poses(a,reader,o,rows):
    m=reader.matrices(rows)
    if o.nape:
        from astraskin_dense_mslimit import apply
        m=apply(a,m)
    w=complete_weights(a,m,reader.coefs(rows),reader.spec['shapes'])
    return m,w

def scan(a,o):
    ids,names,k,surfs=combine(a,o)
    R=Reader(a,o.bank)
    rows=np.arange(len(R.store))
    if o.focus:
        shared=np.load(W/'skinAstraDenseQA'/'studio47-nape-trial2-clock.npz')
        rows=np.flatnonzero(shared['summary'][:,7]>1.e-9)
    if o.pick:rows=np.array(o.pick)
    if o.limit:rows=rows[:o.limit]
    body=Skin(a,ids,normals=False)
    print('shell',a.who,len(rows),'poses','body',len(ids),'external',k.count,'bones',len(k.groups),flush=True)
    parts=np.r_[np.array([TAGS[i]for i in names]),k.nodes]
    fast=[]
    if o.fast:
        from gpu_crossings import FastSurface
        fast=[FastSurface(s) for s in surfs]
    hits=[];start=time.monotonic()
    for j in range(0,len(rows),o.batch):
        m,w=clock_poses(a,R,o,rows[j:j+o.batch])
        ext=k.positions(m)
        if not j:
            err=float(abs(to_np(ext[:3])-k.skin.evaluate(m[:3])).max())
            print('attachment projection error mm',err*1000.,flush=True)
            assert err<2.5e-6
        loc=torch.cat([body.evaluate(m,w,False)[0],ext],1).contiguous()
        if o.fast and o.verify and not j:
            for kernel in fast:kernel.verify(loc)
        for order,s in enumerate(surfs):
            if o.fast:c,ix=fast[order].record(loc)
            else:c,ix=record(to_np(loc),s.edges,s.f,s.nodes,4096)
            for n in np.flatnonzero(c):
                if not o.fast and c[n]>4096:
                    e,f=s.pairs(to_np(loc[n]))
                else:
                    ei,fi=ix[n,:c[n]].T
                    e,f=s.edges[ei],s.f[fi]
                left,right=(f[:,0],e[:,0]) if not order else (e[:,0],f[:,0])
                assert np.max(left)<len(ids)and np.min(right)>=len(ids)
                hits.append(np.c_[np.full(len(e),rows[j+n]),left,right])
        if j%(o.batch*120)==0:
            print(j,'events',len(hits),round(time.monotonic()-start,2),flush=True)
    raw=np.concatenate(hits) if hits else np.empty((0,3),int)
    r,b,h=raw.T
    path=W/'metrics'/(a.who+'-'+o.dest+'-external.npz')
    np.savez(path,rows=r,body=ids[b],head=h-len(ids),limb=names[b],node=parts[h],checked=rows)
    frames,ct=np.unique(r,return_counts=True)
    print(len(frames),'frames',len(r),'hits',Counter(u+'/'+v for u,v in zip(parts[b],parts[h])).most_common(14),flush=True)
    print('peaks',[(int(frames[i]),R.name(frames[i]),int(ct[i]))for i in np.argsort(-ct)[:11]],flush=True)
    return len(frames)

def normals(x,f):
    a,b,c=x[f].transpose(1,0,2)
    v=np.cross(b-a,c-a)
    n=np.zeros_like(x,dtype=float)
    for j in range(3):
        h=np.repeat(v[:,j],3)
        n[:,j]=np.bincount(f.ravel(),h,minlength=len(x))
    return unitv(n)

def support(a,bank,o):
    d=np.load(W/'metrics'/(a.who+'-'+o.dest+'-external.npz'))
    r,b,h,names=[d[k]for k in ['rows','body','head','limb']]
    ids,code,k,surfs=combine(a,o)
    pap=np.r_[a.p[ids],k.skin.p]*1000.
    ids1=np.full(len(a.p),-1,int);ids1[ids]=np.arange(len(ids))
    b=ids1[b];h=h+len(ids)
    active=np.unique(r[names>=4])
    net=Skin(a,ids)
    loads=node_weights(a,ids)
    hand=cKDTree(pap[:len(ids)]);face=cKDTree(pap[len(ids):])
    result=[]
    for i in range(0,len(active),10):
        rows=active[i:i+10]
        M,C=clock_poses(a,bank,o,rows)
        x,u=net.evaluate(M,C)
        Q=np.concatenate([to_np(x),k.skin.evaluate(M)],1)*1000.
        U=to_np(u)
        for j,row in enumerate(rows):
            q=Q[j]
            n=np.vstack([U[j],normals(q[len(ids):],k.skin.f)])
            for idx in np.unique(names[r==row]):
                if idx<4:continue
                part=(r==row)&(names==idx)
                B=np.unique(b[part]);H=np.unique(h[part])
                c=(q[B].mean(0)+q[H].mean(0))*.5
                samples=[c]
                for _ in range(2):
                    dist=np.sum((q[B,None]-samples)**2,2).min(1)
                    if dist.max()<31.**2:break
                    samples.append(q[B[dist.argmax()]])
                for c in samples:
                    i1=B[np.linalg.norm(q[B]-c,axis=1).argmin()]
                    i2=H[np.linalg.norm(q[H]-c,axis=1).argmin()]
                    s=np.array(hand.query_ball_point(pap[i1],121.))
                    s=s[code[s]==idx]
                    t=np.array(face.query_ball_point(pap[i2],129.))+len(ids)
                    wall=plane(q,n,c,s,t,B,H,48.)
                    if wall is None:continue
                    first,other,axis,depth,w=wall
                    if k.nodes[other-len(ids)]=='Hair':w*=.36
                    result.append([row,int(idx),3,q[first],q[other],axis,depth,w,[loads[first],np.zeros((2,2))]])
    return [np.array(z)for z in zip(*result)]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest')
    p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    p.add_argument('--tag')
    p.add_argument('--bank',default='set133');p.add_argument('--source',default='march128')
    p.add_argument('--field',default='reach133')
    p.add_argument('--batch',type=int,default=12)
    p.add_argument('--pick',nargs='+',type=int);p.add_argument('--limit',type=int)
    for key in ['fast','nape','verify','focus','support','rescore']:
        p.add_argument('--'+key,action='store_true')
    o=p.parse_args()
    torch.set_num_threads(2);set_num_threads(2)
    for who in o.who:
        with threadpool_limits(limits=1,user_api='blas'):
            a=ready(who,o.tag or ('sleeveM103' if who==PAIR[0] else 'sleeveF104'))
            count=1 if o.rescore else scan(a,o)
            if o.support and count:
                values=support(a,Reader(a,o.bank),o)
                if values:build(a,o,lambda *_:values)
            del a

