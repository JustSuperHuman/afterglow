"""Sample tangent spheres on the posed skin. The probes use the same roll,
skinning, corrective shapes and normal response as the production mesh.
Distances are millimetres. These samples are only used when fitting motion.
"""
from studio import *
from body_proxies import stationary
from scipy.spatial import cKDTree
import torch
from collections import Counter

def scatter(P,space):
    if not len(P):return np.empty(0,int)
    _,z=np.unique(np.floor(P/space).astype(int),axis=0,return_inverse=True)
    z=z.ravel();n=np.bincount(z)
    center=np.stack([np.bincount(z,w)/n for w in P.T],1)
    return np.unique(cKDTree(P).query(center)[1])

def regions(a):
    x,y,z=a.p.T
    names=np.full(len(x),'out',dtype='<U16')
    b=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
    names[b]='trunk'
    names[b&(y<a.hy-.055)]='leg'
    # Include the lateral chest even where the surface extends past the
    # clavicle endpoint. Use the dominant segment to separate axillary skin.
    idx=np.argmax(a.W[a.first],1)
    dom=np.array(a.joints)[a.J[a.first,idx]]
    for s,sgn in zip(SIDES,[1,-1]):
        u=sgn*x
        arm=b&(y>a.hh-.234)&(u>.147)&((np.char.find(dom,'Upperarm')>=0)|(dom==s+'Arm')|(u>.29))
        names[arm]=s[0]+'upper'
        names[arm&(u>a.elbow-.022)]=s[0]+'forearm'
        names[arm&(u>a.hand-.022)]=s[0]+'hand'
    names[(a.first<a.offsets[1])&(y>a.hh+.03)]='head'
    return names

def stations(a,dense=1.):
    x,y,z=a.p.T
    part=regions(a)
    front=y>a.knee-.134
    store=[(part=='trunk',25.,39.),((part=='leg')&front,26.,43.),
        ((part=='leg')&~front&(y>.12),35.,28.)]
    if a.who=='mr-color':store.append(((part=='head')&(y>a.hh+.067),22.,25.))
    for s in 'LR':
        u=(1 if s=='L' else -1)*x
        store.extend([(part==s+'upper',26.,34.),
            ((part==s+'forearm')&(u<a.hand-.105),22.,29.),
            ((part==s+'forearm')&(u>=a.hand-.105),18.,20.),
            ((part==s+'hand')&(u<a.hand+.073),14.,14.),
            ((part==s+'hand')&(u>=a.hand+.073),10.,7.6)])
    ids=[];radii=[];n=a.N[a.first]
    for mask,space,r in store:
        k=np.flatnonzero(mask)[scatter(a.p[mask]*1000.,space*dense)]
        ids.append(k);radii.append(np.full(len(k),r))
    ids=np.concatenate(ids);r=np.concatenate(radii)
    tree=cKDTree(a.p[part!='out']*1000.)
    Q=a.p[ids]*1000.-r[:,None]*n[ids]
    d=tree.query(Q)[0]
    r=np.minimum(r,np.maximum(.60*r,(r+d)*.5+1.7))
    return ids,r,part[ids]

class Samples:
    def __init__(self,a,density=1.):
        self.a=a;self.device=DEFAULT_DEVICE
        ids,r,names=stations(a,density)
        self.ids=ids;self.r0=tensor(r)
        self.core=Skin(a,ids)
        head=stationary(a,False)
        chosen=head.names=='head'
        self.j=head.idx[chosen]
        self.head=tensor(head.p[chosen])
        self.r=np.r_[r,head.r[chosen]]
        self.names=np.r_[names,head.names[chosen]]
        self.sections={k:np.flatnonzero(self.names==k)for k in np.unique(self.names)}
        self.s=tensor(self.r)
        print(a.who,'probes',len(self.r),Counter(self.names.tolist()),flush=True)
    def xyz(self,m,w,raw=False):
        p,n=self.core.evaluate(m,w)
        centers=p*1000.-n*self.r0[None,:,None]
        h=tensor(m[:,self.j,:3,:])
        q=mul3(h[...,:3],self.head[None])+h[...,3]*1000.
        result=torch.cat([centers,q],1)
        if raw:return result,torch.cat([n,torch.zeros_like(q)],1)
        return result
    def gap(self,c,group1,group2):
        i=self.sections[group1];j=self.sections[group2]
        x=torch.cdist(c[:,i],c[:,j],compute_mode='use_mm_for_euclid_dist')
        x-=self.s[i][None,:,None]
        x-=self.s[j][None,None,:]
        return x.amin((1,2))
    def report(self,m,w):
        values=[];cells=[]
        for s,other in [('L','R'),('R','L')]:
            for name in ('forearm','hand'):
                for item in ('trunk','leg','head',other+'upper',other+'forearm',other+'hand'):
                    cells.append((s+name,item))
                if name=='hand':cells.append((s+name,s+'upper'))
        for j in range(0,len(m),16):
            step=slice(j,j+16)
            c=self.xyz(m[step],w[step])
            values.append(to_np(torch.stack([self.gap(c,l,r)for l,r in cells],1)))
        return cells,np.concatenate(values,0)
