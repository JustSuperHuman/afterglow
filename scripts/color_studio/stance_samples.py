"""Measure lower-limb clearances in actual poses and nearby IK variations."""
from stance import *
from pressure import Surface,Skin,evaluate,record,to_np,set_num_threads
from batched_response import coefficients
import argparse,torch,time

def turned(a,M,dl,dr):
    out=M.copy()
    for side,u in zip(SIDES,(dl,dr)):
        ids=np.array(subtree(a,side+'UpLeg'))
        mid=position(M[:,a.idx[side+'UpLeg']],a.head(side+'UpLeg'))
        R=rotvec(u)
        out[:,ids,:3,:3]=R[:,None]@M[:,ids,:3,:3]
        out[...,:3,3][:,ids]=mid[:,None]+np.einsum('nij,nkj->nki',R,M[...,:3,3][:,ids]-mid[:,None])
    return helper_rotations(a,out,{k:v for k,v in a.profile.items()if k!='Thumb'},copy=False)

def measure(a,M,X,exact=True,stride=1):
    ids=np.flatnonzero((a.p[:,1]<a.hy-.069)&(a.first>=a.offsets[1])&(a.first<a.offsets[4]))
    p=a.p[ids]*1000.
    lut=np.full(len(a.p),-1);lut[ids]=np.arange(len(ids))
    f=lut[a.f];f=f[(f>=0).all(1)]
    surf=Surface(p,f)
    z=a.hy*1000.-p[:,1]
    knee=(a.hy-a.knee)*1000.
    groups=np.searchsorted([knee-117.,knee+117.,a.hy*1000.-149.],z)
    cloud=[]
    for sign in [1,-1]:
        wall=Surface(p,f[(p[f,0]*sign>1.).all(1)])
        probe=np.flatnonzero((p[:,0]*sign<0.)&(z>108.))[::stride]
        cloud.append((wall,probe))
    skin=Skin(a,ids,normals=False)
    output=[];actual=[]
    for j in range(0,len(M),24):
        sel=slice(j,j+24)
        q=1000.*to_np(skin.evaluate(M[sel],X[sel],False)[0])
        data=[];near=[]
        if exact:
            counts,index=record(q,surf.edges,surf.f,surf.nodes,4800)
            for t,n in enumerate(counts):
                if n>4800:E,F=surf.pairs(q[t])
                else:
                    left,right=index[t,:n].T
                    E=surf.edges[left];F=surf.f[right]
                pair=p[E[:,0],0]*p[F[:,0],0]<0.
                outputgs=np.maximum(groups[E[pair,0]],groups[F[pair,0]])
                actual.append(np.bincount(outputgs,minlength=4))
        for wall,probe in cloud:
            v=evaluate(q,wall.f,wall.nodes,q[:,probe])
            d=v[:,:,0].copy()
            # Ignore false negative distances across an unsealed proximal rim.
            sel=np.where(d<0.)
            if len(sel[0]):
                a0=probe[sel[1]]
                pts=q[sel[0],a0]-v[sel][:,:1]*v[sel][:,1:]
                H=position(M[j+sel[0],a.idx['Hips']],a.head('Hips'))*1000.
                rim=((size(pts-H)<162.)&(z[a0]<140.))|(-d[sel]>97.)
                d[sel]=np.where(rim,-d[sel],d[sel])
            data.append(np.column_stack([d[:,groups[probe]==k].min(1)for k in range(4)]))
        output.append(np.minimum(*data))
    return np.vstack(output),np.asarray(actual)

def gather(o,who):
    t=time.monotonic()
    a=Model(who,o.tag)
    m,x,rows=live(o.cap,who)
    rng=np.random.default_rng(5515)
    g=gaps(a,m)[0].min(1)
    initial=(g<o.near)|(truth(a,rows).sum(1)>0)
    M=m[initial];X=x[initial]
    saved=[]
    print(who,len(M),'active',flush=True)
    for i in range(o.reps+1):
        H=M[:,a.idx['Hips'],:3,:3]
        if i==0:
            poses=M;weights=X
        else:
            # Randomize stance opening, swivel, stagger, and foot separation.
            correction=np.deg2rad(rng.normal(-g[initial]*.062,3.15))
            twists=[]
            for side,sgn in zip(SIDES,(1.,-1.)):
                P,R=joints(a,M,side)
                src=np.deg2rad(rng.normal(0.,2.48,(len(M),3)))
                src[:,2]+=correction*sgn
                twists.append(multiply(H,src)+norm(P[2]-P[0])*np.deg2rad(rng.normal(0.,9.,(len(M),1))))
            poses=turned(a,M,*twists)
            weights=coefficients(a,poses,10)
        S,T=measure(a,poses,weights,True,o.stride)
        # Each open shell is tested against exact crossings as well. Orient
        # the closest distance by the actual presence of an opposing side.
        S=np.where(T==0,np.abs(S),np.minimum(S,0.))
        pts=np.array([joints(a,poses,s)[0] for s in SIDES]).transpose(2,0,1,3)
        rot=np.array([joints(a,poses,s)[1] for s in SIDES]).transpose(2,0,1,3,4)
        saved.append((pts,rot,S,T,np.where(i,-1,rows[initial])))
        np.savez(W/'metrics'/f'{who}-{o.dest}-stance.npz',**{k:np.vstack(x)if j<4 else np.concatenate(x)for j,(k,x) in enumerate(zip(['p','r','gap','hit','rows'],zip(*saved)))})
        print(who,'batch',i,len(poses),'collisions',np.sum(T.sum(1)>0),'quantiles',np.percentile(S.min(1),[0,10,50,90,100]).round(1),'sec',round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest');p.add_argument('--tag',default='motion35');p.add_argument('--cap',default='wrist37')
    p.add_argument('--near',type=float,default=32.);p.add_argument('--stride',type=int,default=2)
    p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    p.add_argument('--reps',type=int,default=4)
    o=p.parse_args()
    torch.set_num_threads(4);set_num_threads(6)
    for who in o.who:gather(o,who)
