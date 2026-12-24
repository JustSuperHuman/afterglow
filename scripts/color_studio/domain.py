"""Select welded patches and representative poses for a multiscale corrective fit."""
import numpy as np
from scipy import sparse
from studio import norm,step,relative
from rig import control_names

# Distances in metres, soft transition to two pinned rings.
def influence(a,group,side):
    x,y,z=a.p.T
    u=x if side=='Left' else -x
    def band(value,extent,feather):return step((extent-np.abs(value))/feather)
    if group=='Shoulder':
        val=step((u-.030)/.087)*step((.398-u)/.118)*band(y-a.hh+.038,.235,.09)
        val*=1-step((y-a.hh-.037)/.051)*step((.174-u)/.060)
    elif group=='Elbow':
        val=band(u-a.elbow,.271,.076)*band(y-a.hh,.170,.062)
    elif group=='Wrist':
        val=band(u-a.hand,.137,.070)*step((a.hand+.087-u)/.053)
    elif group=='Digits':
        from scipy.spatial import cKDTree
        val=step((u-a.hand+.016)/.056)
        near=np.flatnonzero(val>0)
        nail=a.p[(a.first>=a.offsets[4])&(a.first<a.offsets[5])&(u>a.hand)]
        distance=cKDTree(nail).query(a.p[near])[0]
        val[near]*=step((distance-.001)/.0055)
    elif group=='Hip':
        val=band(y-a.hy,.291,.104)*step((a.hy+.247-y)/.088)*step((u+.038)/.085)
    elif group=='Pelvis':
        val=band(y-a.hy,.293,.112)*step((a.hy+.225-y)/.095)
    elif group=='Knee':
        val=band(y-a.knee,.338,.11)*step(u/.026)
    elif group=='Ankle':
        val=step((y-.006)/.033)*step((.222-y)/.105)*step(u/.026)
    elif group=='Toes':
        toe=a.head(side+'ToeBase')[2]
        val=band(z-toe,.089,.047)*step((.096-y)/.051)*step(u/.026)
        from scipy.spatial import cKDTree
        near=np.flatnonzero(val>0)
        nail=a.p[(a.first>=a.offsets[4])&(a.first<a.offsets[5])&(y<.1)&(u>0)]
        distance=cKDTree(nail).query(a.p[near])[0]
        val[near]*=step((distance-.003)/.008)
    elif group=='Waist':
        val=step((y-a.hy+.087)/.148)*step((a.hh-.100-y)/.148)
    else:
        raise ValueError(group)
    # Keep head, face controls, nails and neck attachment immobile.
    val[a.first>=a.offsets[4]]=0.
    if hasattr(a,'detail_mask'):val*=1.-a.detail_mask
    return val

def group_bones(group,side):
    return {
        'Shoulder':('Spine2',side+'Shoulder',side+'Arm',side+'ForeArm'),
        'Elbow':(side+'Shoulder',side+'Arm',side+'ForeArm',side+'Hand'),
        'Wrist':(side+'Arm',side+'ForeArm',side+'Hand',side+'HandMiddle1'),
        'Digits':(side+'ForeArm',side+'Hand',side+'HandIndex1',side+'HandIndex2'),
        'Hip':('Spine2','Hips',side+'UpLeg',side+'Leg'),
        'Pelvis':('Spine2','Hips','LeftUpLeg','RightUpLeg'),
        'Knee':('Hips',side+'UpLeg',side+'Leg',side+'Foot'),
        'Ankle':(side+'UpLeg',side+'Leg',side+'Foot',side+'ToeBase'),
        'Toes':(side+'Leg',side+'Foot',side+'ToeBase','CC_Base_'+(side[:1] or 'L')+'_BigToe1'),
        'Waist':('Hips','Spine','Spine1','Spine2')
    }[group]


class Patch:
    def __init__(self,a,group,side):
        self.group=group
        self.side=side
        self.names=control_names(a,group,side)
        self.cols=[a.names.index(k) for k in self.names]
        self.bones=group_bones(group,side)
        mask=influence(a,group,side)
        region=mask>0
        for _ in range(2):
            region[np.unique(a.edges[region[a.edges].any(1)])]=True
        self.ix=np.nonzero(region)[0]
        self.vertices=a.first[self.ix]
        ix=np.full(len(a.p),-1)
        ix[self.ix]=np.arange(len(self.ix))
        self.edges=ix[a.edges[region[a.edges].all(1)]]
        self.faces=ix[a.f[region[a.f].all(1)]]
        self.mask=mask[self.ix]
        self.p=a.p[self.ix]*1000
        self.ref=a.N[self.vertices]
        self.rest=np.linalg.norm(self.p[self.edges[:,0]]-self.p[self.edges[:,1]],axis=1)
        self.n=len(self.ix)
        self.id=side+group

    def selection(self,a,limit=48):
        m=a.m
        n=len(m)
        parent,start,mid,end=(a.idx[k] for k in self.bones)
        weights=a.coefs[:,self.cols]
        relevant=np.max(np.abs(weights),axis=1)>.02
        rotation=np.concatenate([relative(m,j,i).reshape(n,9)*w for i,j,w in (
               (parent,start,.24),(start,mid,.57),(mid,end,.18 if self.group in ('Elbow','Knee') else .065))],axis=1)
        X=np.c_[weights,rotation]
        # Start at the extremes of all active channels, including independent pure hinges.
        keys=[]
        for j,col in enumerate(weights.T):
            if col.max()>.05: keys.append(col.argmax())
            if col.min()<-.05:keys.append(col.argmin())
        if self.group in ('Elbow','Knee'):
            keys+=list(range(a.n_original,getattr(a,'n_hinge',len(m))))
        elif self.group=='Digits':
            keys+=list(range(a.n_hinge,a.n_grip))
            relevant[a.n_grip:]=False
        elif self.group in ('Shoulder','Hip','Pelvis','Waist','Wrist','Ankle','Toes'):
            keys+=list(range(a.n_dance+4,a.n_original,10))
            relevant[a.n_original:]=False
            if self.group in ('Shoulder','Pelvis','Hip'):
                relevant[a.n_grip:]=True
        if self.group in ('Elbow','Knee'):
            relevant[a.n_hinge:]=False
        chosen=list(dict.fromkeys(int(i) for i in keys if relevant[i]))
        diff=np.full(n,1.e5)
        for i in range(limit):
            if i==len(chosen):chosen.append(int(diff.argmax()))
            diff=np.minimum(diff,np.sum((X-X[chosen[i]])**2,axis=1))
            diff[~relevant]=-1.
            if diff.max()<.001:break
        return np.array(chosen[:limit],int)

    def smooth_operator(self):
        l,r=self.edges.T
        n=len(self.ix)
        val=1/np.maximum(self.rest,.65)
        mat=sparse.csr_matrix((val,(l,r)),shape=(n,n))
        mat+=mat.T
        mat=sparse.diags(1./np.maximum(mat.sum(axis=1).A1,1.e-8))@mat
        return mat.tocsr()

    def cage(self,scale):
        # A trilinear control lattice carries large-scale shape changes while
        # a full-resolution residual still keeps creases and bony landmarks.
        coords=self.p/scale
        corner=np.floor(coords)
        offset=coords-corner
        ids=np.indices([2,2,2]).reshape(3,-1).T
        nodes,inv=np.unique((corner[:,None]+ids[None]).reshape(-1,3).astype(int),axis=0,return_inverse=True)
        dist=np.where(ids[None],offset[:,None],1-offset[:,None]).prod(-1)
        op=sparse.csr_matrix((dist.ravel(),(np.repeat(np.arange(self.n),8),inv.ravel())),shape=(self.n,len(nodes)))
        magnitude=np.maximum(np.sqrt(op.power(2).sum(0).A1),1.)
        return (op@sparse.diags(1/magnitude)).tocsr()
