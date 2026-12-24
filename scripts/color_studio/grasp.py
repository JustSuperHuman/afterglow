"""Measure the actual animated skin against each equipment handle, end plate and floor."""
from movement import *
from scipy.optimize import minimize
from hands import joint_ids,inputs,articulate
from studio import Skin

def sets(a,side):
    direction=1 if side=='Left' else -1
    ids=np.flatnonzero((a.p[:,0]*direction>a.hand-.02)&(a.first<a.offsets[5]))
    v=a.first[ids]
    J=a.J[v][np.arange(len(v)),a.W[v].argmax(1)]
    membership=np.array([[a.idx[side+'Hand'+d+str(k)] for k in range(1,4)]for d in ['Index','Middle','Ring','Pinky','Thumb']])
    grp=np.argmax(np.c_[np.stack([np.isin(J,d)for d in membership],1),(J==a.idx[side+'Hand'])],axis=1)
    grp[~np.isin(J,membership)]=5
    return ids,grp

def distance(a,q,cent,axis):
    y=q-cent[:,None]
    height=np.sum(y*axis[:,None],axis=-1)
    radial=np.linalg.norm(y-height[:,:,None]*axis[:,None],axis=-1)
    return radial,height

def check(a,name,count=10):
    m,p,info=course(a,name,count)
    w,m=pose(a,m)
    print(a.who,name,'bar',info['diameter'],flush=True)
    for index,side in enumerate(SIDES):
        ids,grp=sets(a,side)
        q=to_np(Skin(a,ids,device='cpu',normals=False).evaluate(m,w,False)[0])*1000
        bar=int(info['prop']=='barbell')
        g=info['hardware'][0 if bar else index]
        handle=g[0][0]*1000
        axis=p[:,0 if bar else index,:3,1]
        center=p[:,0 if bar else index,:3,3]*1000
        v,t=distance(a,q,center,axis)
        values=[v[:,grp==j].min(1) for j in range(6)]
        profile=np.array(values)-handle
        print(side,'radius',round(handle,1),'mm low gaps',profile.min(1).round(1),'median',np.median(profile,axis=1).round(1),'passing through',int((v<handle-2).sum()/count),flush=True)

def pose(a,m):
    if a.profile:m=helper_rotations(a,m,a.profile)
    return np.stack([a.weights(x)for x in m]),m
if __name__=='__main__':
    import torch
    torch.set_num_threads(4)
    for who in PAIR:
        for tag in sys.argv[1:]:
            a=Model(who,tag)
            for name in ['curl','press','squat','row','deadlift']:check(a,name,6)
            del a
