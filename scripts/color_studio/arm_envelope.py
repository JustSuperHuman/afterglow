"""Derive rigid-arm separation constraints from actual mesh intersections.
The planes are evaluated offline. The playback rig only needs two rotations.
"""
from studio import *
from cycle_eval import Reader
from touch_samples import scatter,regions
from arm_costs import left_jacobian
from arm_field import controls,response,read
from grounded import subtree
from collections import Counter
from scipy.spatial import cKDTree
import time,argparse,torch
from threadpoolctl import threadpool_limits

TAGS=['trunk','Lleg','Rleg','head','Lupper','Rupper','Lforearm','Rforearm','Lhand','Rhand']
def sources(a):
    names=regions(a)
    x,y,z=a.p.T
    leg=names=='leg'
    for k,s in enumerate('LR'):
        sign=1.-2.*k
        names[leg&(sign*x>=0)]=s+'leg'
        names[(names==s+'upper')&(abs(x)<.213)]='trunk'
    codes=np.full(len(a.p),-1,np.int32)
    for i,name in enumerate(TAGS):codes[names==name]=i
    return codes

def node_weights(a,ids):
    result=np.zeros((len(ids),2,2),np.float32)
    raw=a.first[ids]
    for i,s in enumerate(SIDES):
        for k,b in enumerate(['Arm','ForeArm']):
            use=np.isin(a.J[raw],subtree(a,s+b))
            result[:,i,k]=(a.W[raw]*use).sum(-1)
    return result

def observations(a,path):
    # Build contact patches in material space. Sides of a pair follow one
    # convention even if the order was inverted by edge/triangle traversal.
    d=np.load(path)
    lut=np.full(len(a.P),-1);lut[a.first]=np.arange(len(a.p))
    raw=d['iv'];cl=lut[raw];r=d['rows'];span=d['span']
    assert cl.min()>=0
    names=sources(a)
    ix,iy=cl[:,0],cl[:,2]
    m=names[ix];n=names[iy]
    swap=(m<n)
    x,y=np.where(swap,iy,ix),np.where(swap,ix,iy)
    f=names[x];g=names[y]
    active=(f>=4)&(g>=0)&(f!=g)&(span>108.)
    other=(g>=4)&((f%2)==(g%2))
    active&=(~other)|((span>231.)&(f>=6)&(g<6))
    active&=~((f<6)&(g==0)&(span<156.))
    choose=np.flatnonzero(active)
    label=(r*10+f)*10+g
    order=choose[np.argsort(label[choose],kind='stable')]
    keys,starts=np.unique(label[order],return_index=True)
    pairs={}
    centers=[]
    for group in np.split(order,starts[1:]):
        if not len(group):continue
        i=group[0]
        s,t=int(f[i]),int(g[i])
        j=int(r[i])
        u=np.unique(x[group]);v=np.unique(y[group])
        # Keep a uniformly sampled ring in each material region. Three
        # neighbouring fingers may all enter the same thigh at once.
        pairs.setdefault(j,[]).append((s,t,u,v))
        centers.extend([u,v])
    if not centers:raise ValueError('no crossed arm surfaces found')
    ids=[]
    for index,zone in enumerate(TAGS):
        density=(10.4 if index<=2 else 8.6 if index<8 else 5.1)
        group=np.flatnonzero(names==index)
        if len(group):ids.append(group[scatter(1000.*a.p[group],density)])
    ids=np.unique(np.concatenate(ids+centers))
    rel=np.full(len(a.p),-1);rel[ids]=np.arange(len(ids))
    print('contact sources',len(pairs),'poses',len(keys),'regions',len(ids),'surface points',flush=True)
    for j,groups in pairs.items():
        pairs[j]=[(s,t,rel[u],rel[v])for s,t,u,v in groups]
    return ids,names[ids],pairs

def unitv(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-7)
def frames(a,bank,o):
    items=observations(a,W/'metrics'/(a.who+'-'+o.study+'.npz'))
    ids,names,pairs=items
    rows=np.sort(list(pairs))
    if o.limit:rows=rows[:o.limit]
    if o.pick:rows=np.intersect1d(rows,o.pick)
    if not len(rows):raise ValueError('no active frames selected')
    skin=Skin(a,ids)
    zones=[np.flatnonzero(names==j) for j in range(10)]
    material=1000.*a.p[ids].astype(float)
    cloud=[cKDTree(material[ii]) if len(ii) else None for ii in zones]
    def which(tag,v,radius):
        ix=zones[tag];tree=cloud[tag]
        center=material[v].mean(0)
        radius+=np.linalg.norm(material[v]-center,axis=1).max()
        return ix[tree.query_ball_point(center,radius)]
    R=node_weights(a,ids)
    t=time.monotonic()
    entries=[]
    for k in range(0,len(rows),32):
        idx=rows[k:k+32]
        M=bank.matrices(idx)
        C=complete_weights(a,M,bank.coefs(idx),bank.spec['shapes'])
        q,n=skin.evaluate(M,C)
        q=to_np(q)*1000.;n=to_np(n)
        for j,row in enumerate(idx):
            for f,g,u,v in pairs[row]:
                radius=35. if f>=8 else 52.
                source=which(f,u,radius*1.55)
                target=which(g,v,1.87*radius)
                # Impose separation over the whole contact first. Also cover
                # remote fingers in case the primary normal misses them.
                mid=(q[j,u].mean(0)+q[j,v].mean(0))*.5
                tiles=[mid]
                pts=q[j,u]
                for _ in range(3):
                    dist=np.sum((pts[:,None]-np.array(tiles)[None])**2,axis=-1).min(1)
                    if dist.max()<(radius*.86)**2:break
                    tiles.append(pts[dist.argmax()])
                for c in tiles:
                    local=plane(q[j],n[j],c,source,target,u,v,radius)
                    if local is None:continue
                    i,b,axis,depth,quality=local
                    weights=R[[i,b]]
                    if np.max(abs(weights[0]-weights[1]))<.24:continue
                    entries.append((row,f,g,q[j,i],q[j,b],axis,depth,quality,weights))
        if k%320==0:print(k,'/',len(rows),'planes',len(entries),'sec',round(time.monotonic()-t,1),flush=True)
    return [np.asarray(col) for col in zip(*entries)]

def plane(q,n,c,x,y,i,j,radius):
    # Estimate the separating direction of the intersecting surfaces. Search
    # the neighbourhood of both surface normals to avoid tangent-only nudges.
    a=q[x]-c;b=q[y]-c
    da=np.linalg.norm(a,axis=1);db=np.linalg.norm(b,axis=1)
    x=x[da<radius];y=y[db<radius*1.22]
    if len(x)<2 or len(y)<2:return None
    def normal(ii):
        w=np.exp(-np.sum((q[ii]-c)**2,axis=-1)/(radius*.71)**2)
        return np.average(n[ii],0,weights=w)
    U=-normal(i);V=normal(j)
    m=np.linalg.norm(U+V)
    if m<.13:return None
    t=unitv(U+V)
    # On a sharp surface another side of the geometry may be just as
    # close. Do not separate along the reverse of a measured skin normal.
    angles=np.arange(8)*np.pi/4.
    p=unitv(np.cross(t,np.eye(3)[abs(t).argmin()]))
    r=np.cross(t,p)
    tangent=np.cos(angles)[:,None]*p+np.sin(angles)[:,None]*r
    directions=unitv(np.vstack([U+V,U,V,t+tangent*.33,t+tangent*.64,t+tangent*1.12]))
    directions=directions[(directions@t)>.46]
    quality=1.
    for step in [0,1]:
        A=(q[x]-c)@directions.T;B=(q[y]-c)@directions.T
        lo=A.argmin(0);hi=B.argmax(0)
        k=np.arange(len(lo));depth=B[hi,k]-A[lo,k]
        favor=5.*(1.-directions@t)
        cost=depth+favor
        best=cost.argmin()
        a=x[lo[best]];b=y[hi[best]]
        axis=directions[best];loss=depth[best]
        if step==0:
            p=unitv(np.cross(axis,np.eye(3)[abs(axis).argmin()]))
            r=np.cross(axis,p)
            tangent=np.cos(angles)[:,None]*p+np.sin(angles)[:,None]*r
            directions=unitv(np.vstack([axis,axis+.139*tangent]))
    if loss<-.2:return None
    quality*=min(1.,.5*m+.26)*max(.4,float(axis@t))
    return a,b,axis,max(0.,float(loss)),quality

def build(a,o,fn=frames,bank=None):
    dst=W/'work'/o.dest;dst.mkdir(parents=True,exist_ok=True)
    src=Reader(a,o.source)
    if bank is None:bank=Reader(a,o.bank)
    if getattr(o,'motion_layer',False):
        from motion_replay import Preview
        bank=Preview(a.who,o.source,o.field)
    raw=fn(a,bank,o)
    row,f,g,p,q,n,depth,wt,loads=raw
    X=src.matrices(row)
    x,gate,A,E,_,_,hinge,R=controls(a,X)
    y=response(x,gate,read(a,o.field))
    sign=np.array([1.,-1.])[None,:,None,None]
    theta=(R@y[:,:,:3,None])[...,0]*sign[...,0]
    U=rotvec(theta)
    E=A+(U@(E-A)[...,None])[...,0]
    hinge=(U@hinge[...,None])[...,0]
    B=left_jacobian(theta)@R*sign
    def derivative(P,loads):
        a=np.cross(P[:,None,:]-A,n[:,None,:])[:,:,None,:]@B
        b=np.sum(np.cross(P[:,None,:]-E,n[:,None,:])*hinge,-1)
        return np.concatenate([a[:,:,0,:]*loads[:,:,:1],(b*loads[:,:,1])[...,None]],2)
    J=derivative(p,loads[:,0])-derivative(q,loads[:,1])
    # A small gradient cannot repair a large gap. Report these explicitly.
    strength=np.linalg.norm(J*gate[:,:,None],axis=(1,2))
    labels=np.array([TAGS[u]+'/'+TAGS[v]for u,v in zip(f,g)])
    print('gradients',np.percentile(strength,[0,10,50,90,100]).round(1),
          'missing poses',len(np.unique(row[strength<25.])),flush=True)
    print('by region (planes,frames,depth p90 mm, peak mm, underactuated)',flush=True)
    for name in sorted(set(labels)):
        use=labels==name
        print(name,int(use.sum()),len(np.unique(row[use])),np.percentile(depth[use],[90,100]).round(1),int((strength[use]<25.).sum()),flush=True)
    for i in np.argsort(-depth)[:8]:
        print('high',row[i],labels[i],round(depth[i],1),round(strength[i]),bank.name(row[i]),flush=True)
    path=dst/(a.who+'-envelope.npz')
    np.savez(path,rows=row,role=labels,guide=y,J=J,gate=gate,depth=depth,wt=wt,p=p,q=q,axis=n,loads=loads,f=f,g=g)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dest')
    p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    p.add_argument('--source',default='march66')
    p.add_argument('--bank',default='set100');p.add_argument('--field',default='soft100')
    p.add_argument('--tag',default='trial52');p.add_argument('--study')
    p.add_argument('--motion-layer',action='store_true')
    p.add_argument('--pick',type=int,nargs='+');p.add_argument('--limit',type=int)
    o=p.parse_args();torch.set_num_threads(3)
    study=o.study
    for who in o.who:
        o.study=study or 'trial52-set100-'+('through100' if who=='mr-color' else 'full100b')
        with threadpool_limits(limits=1,user_api='blas'):
            from bend_view import ready
            build(ready(who,o.tag),o)
