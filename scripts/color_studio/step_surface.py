"""Audit opposing legs against the actual skinned geometry.

Each reported event stores a handful of support planes, with contact points
expressed on their moving leg segments. A later fit can bind these planes
to the geometric controller. Bones and clocks play no part in their identity.
"""
from step_cases import *
from body_check import Surface,Skin,record,to_np,torch,set_num_threads,ready,classify
from motion import helper_rotations
from batched_response import coefficients
from arm_envelope import plane
from collections import Counter
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

def code(a,p):
    return np.where(p[:,1]<.156,2,np.where(p[:,1]<a.knee,1,0))

def patches(a,db,rows,dials,q,n,E,F,parts,o):
    # Work only on opposite sides. Group by side and neighbouring segments.
    st=parts['material'];segment=parts['seg']
    u=E[:,0];v=F[:,0]
    left=np.where(st[u,0]>0,u,v)
    right=np.where(st[u,0]>0,v,u)
    P=db['P'][rows];B=db['B'][rows]
    local=[]
    for i in range(2):
        raw=P[:,i].transpose(1,0,2)
        h,k,f=raw
        move,K,T,S,R=lift(raw,B,i,dials[:,i])
        local.append((np.stack([h,K,f+move],1)[0],np.stack([T,S,R],1)[0]))
    def reference(s,i):
        k=segment[i];C,R=local[s]
        offset=(q[i]-C[k])@R[k]
        assert np.linalg.norm(C[k]+offset@R[k].T-q[i])<.0001
        return k,offset
    groups=3*segment[left]+segment[right]
    result=[]
    for group in np.unique(groups):
        ids=groups==group
        x=np.unique(left[ids]);y=np.unique(right[ids])
        mid=(q[x].mean(0)+q[y].mean(0))*.5
        radius=39. if group==8 else 52.
        centers=[mid]
        for _ in range(3):
            e=np.sum((q[x,None]-np.array(centers))**2,axis=2).min(1)
            if e.max()<(radius*.94)**2:break
            centers.append(q[x[e.argmax()]])
        for c in centers:
            # Focus on the skin near this intersection ring.
            take=[]
            for s,ix in enumerate([x,y]):
                chosen=ix[np.linalg.norm(q[ix]-c,axis=1).argmin()]
                a1,tree=parts['sets'][s]
                take.append(a1[tree.query_ball_point(st[chosen],radius*2.7)])
            r=plane(q,n,c,*take,x,y,radius)
            if r is None:continue
            i,j,axis,depth,w=r
            m,X=reference(0,i)
            z,Y=reference(1,j)
            goal=depth+np.dot(q[i]-q[j],axis)
            # A dominant thigh proxy does not describe the lower pelvis.
            margin=a.hy*1000.-max(st[i,1],st[j,1])
            if margin<29.:continue
            w*=float(np.clip((margin-21.)/64.,.09,1.))
            result.append((int(rows[0]),m,z,X,Y,axis,goal,depth,w))
    return result

def probe(a,o):
    reader=Reader(a,o.source)
    with np.load(W/'work'/o.data/(a.who+'-footwork.npz'))as file:
        D={k:file[k]for k in ['hits','gap','B','P','prev']}
    action=np.zeros((len(reader.store),2,5))
    old=np.flatnonzero(D['hits']>0)
    steps=D['prev']
    live=np.unique(np.r_[old,steps[old],np.argsort(steps)[old]])
    live=np.union1d(live,np.flatnonzero(D['gap'].min(1)<o.expand))
    if o.field:
        with np.load(W/'work'/o.field/(a.who+'-step.npz'))as file:
            action[file['rows']]=file['action']
            delta=np.linalg.norm(file['shift'][:,:,:12].reshape(len(file['rows']),2,4,3),axis=3)
            focus=np.flatnonzero((delta.max((1,2))>o.distance)&(D['gap'].min(1)[file['rows']]<o.affected))
            live=np.union1d(live,file['rows'][focus])
    if o.pick:live=np.asarray(o.pick)
    if o.refit:
        live=np.unique(np.load(W/'work'/o.refit/(a.who+'-step-check.npz'))['rows'])
    ids=np.flatnonzero((a.p[:,1]<a.hy+.084)&(a.first>=a.offsets[1])&(a.first<a.offsets[4]))
    material=a.p[ids].astype(float)*1000.
    table=[]
    for x in [1,-1]:
        sel=np.flatnonzero(material[:,0]*x>0.)
        table.append((sel,cKDTree(material[sel])))
    parts=dict(material=material,seg=code(a,a.p[ids]),sets=table)
    lut=np.full(len(a.p),-1);lut[ids]=np.arange(len(ids))
    f=lut[a.f];f=f[(f>=0).all(1)]
    surf=Surface(a.p[ids],f)
    fast=None
    if o.fast:
        from gpu_crossings import FastSurface
        fast=FastSurface(surf)
    nv=Skin(a,ids);cap=9600
    labels,tag=classify(a,ids)
    name=[reader.name(i)for i in live]
    seen=[];pairs=[];hits=[];walls=[];carry=[]
    tic=time.monotonic()
    print(a.who,'audit',len(live),'prior',len(old),len(ids),'points',flush=True)
    rule=read(a,o.field)['cross']if o.field else None
    for b in range(0,len(live),19):
        rows=live[b:b+19]
        origin=reader.matrices(rows)
        act=out(a,origin,rule) if rule else action[rows]
        m=place(a,origin,act)
        m=helper_rotations(a,m,{k:v for k,v in a.profile.items() if k!='Thumb'},copy=False)
        w=coefficients(a,m,2)
        q,n=nv.evaluate(m,w)
        if fast:h,index=fast.record(q)
        q=to_np(q)
        if not fast:h,index=record(q,surf.edges,surf.f,surf.nodes,cap)
        n=to_np(n)
        for j in np.flatnonzero(h):
            row=rows[j]
            if not fast and h[j]>cap:E,F=surf.pairs(q[j])
            else:
                e,t=index[j,:h[j]].T
                E=surf.edges[e];F=surf.f[t]
            keep=material[E[:,0],0]*material[F[:,0],0]<0.
            if np.sum(~keep):carry.append([row,(~keep).sum()])
            E,F=E[keep],F[keep]
            if not len(E):continue
            seen.append(np.full(len(E),row))
            pairs.append(np.sort(np.column_stack([tag[E[:,0]],tag[F[:,0]]]),1))
            hits.append(a.first[ids[np.column_stack([E,F])]])
            entries=patches(a,D,rows[j:j+1],act[j:j+1],q[j]*1000.,n[j],E,F,parts,o)
            walls.extend(entries)
        if b%190==0:print(b,len(seen),'contacts',len(walls),'planes',round(time.monotonic()-tic,1),flush=True)
    folder=W/'work'/o.dest
    folder.mkdir(exist_ok=True,parents=True)
    target=folder/(a.who+'-step-plane.npz')
    assert not target.exists()
    if walls:
        values=dict(zip(['rows','leg','other','x','y','axis','goal','depth','weight'],[np.asarray(c)for c in zip(*walls)]))
        np.savez(target,**values)
    key=np.concatenate(seen) if seen else np.empty(0,int)
    ix=np.concatenate(pairs) if pairs else np.empty((0,2),int)
    iv=np.concatenate(hits) if hits else np.empty((0,5),int)
    np.savez(folder/(a.who+'-step-check.npz'),sel=live,rows=key,iv=iv,pair=ix,parts=labels,other=np.array(carry))
    extra=np.setdiff1d(key,old);unique,count=np.unique(key,return_counts=True)
    print('result',len(unique),'frames',len(key),'hits',len(extra),'new worst',extra[:13],flush=True)
    print('worst',[(int(unique[j]),reader.name(unique[j]),int(count[j]))for j in np.argsort(-count)[:10]],flush=True)
    print('by part',Counter('/'.join(r)for r in labels[ix]).most_common(9),flush=True)
    if walls:print('depth',np.percentile(values['depth'],[0,50,85,99,100]).round(2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest');p.add_argument('--field')
    p.add_argument('--source',default='march128');p.add_argument('--data',default='step134')
    p.add_argument('--refit');p.add_argument('--tag');p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    p.add_argument('--fast',action='store_true');p.add_argument('--pick',nargs='+',type=int)
    p.add_argument('--expand',type=float,default=2.7)
    p.add_argument('--affected',type=float,default=39.)
    p.add_argument('--distance',type=float,default=9.)
    p.add_argument('--threads',type=int,default=2)
    o=p.parse_args()
    torch.set_num_threads(o.threads);set_num_threads(o.threads)
    for who in o.who:
        with threadpool_limits(limits=1,user_api='blas'):
            probe(ready(who,o.tag or ('sleeveM103'if who==PAIR[0]else 'sleeveF104')),o)
