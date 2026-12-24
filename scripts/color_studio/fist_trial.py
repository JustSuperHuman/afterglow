"""Evaluate PIP-faithful closure against full skin before fitting new correctives."""
from studio import *
from hands import *
from surface_test import region,Surface,set_num_threads
from motion import helper_rotations
from intersections import contacts
import torch

def closed(a,side):
    n0=a.n_dance
    inp=inputs(a,a.m,side)
    how=np.max(-inp[:,:4,1,2],axis=1)>.68
    unique=np.unique(np.round(inp.reshape(len(inp),-1)*32),axis=0,return_index=True)[1]
    rows=np.intersect1d(unique,np.flatnonzero(how))
    rows=np.union1d(rows,np.arange(n0,len(a.m),4))
    master=a.m[rows]
    print(a.who,side,len(master),'closed poses')
    a.labels=[a.labels[i]for i in rows]
    ids,f=region(a,'Hand',1 if side=='Left' else -1)
    group=Surface(a.p[ids],f)
    body=Skin(a,ids,normals=False)
    def curls(m):
        idx=joint_ids(a,side)[:4]
        p=position(m[:,idx],a.jp[idx])
        x=norm(p[:,:,1]-p[:,:,0]);y=norm(p[:,:,2]-p[:,:,1])
        return np.rad2deg(np.arccos((x*y).sum(-1).clip(-1,1)))
    orig=curls(master)
    for alpha,beta in [(0.,0.),(.2,.4),(.6,.3),(.4,.8),(.77,.56),(1.,.2),(.9,.85),(1.25,.58),(1.35,.02),(1.6,.3)]:
        a.profile['Grip']=[[.666,.951,.485,alpha,beta]]
        a.m=helper_rotations(a,master,a.profile)
        a.set_weights()
        counts=[]
        for start in range(0,len(a.m),36):
            ix=slice(start,start+36)
            v,_=body.evaluate(a.m[ix],a.coefs[ix],False)
            counts.extend(group.count(to_np(v)))
        counts=np.array(counts)
        print(alpha,beta,'hits',np.count_nonzero(counts),'total',counts.sum(),'max',counts.max(),a.labels[np.argmax(counts)],'curl change',round(abs(curls(a.m)-orig).max(),2),flush=True)
        if alpha==.77:contacts(a,np.arange(len(master)),side=side)
if __name__=='__main__':
    set_num_threads(11)
    for who in PAIR:
        a=Model(who,'body_c')
        a.m,a.labels=a.load_capture()
        for name,x in a.exercise_clips().items():
            a.labels.extend([name+'@'+str(j)for j in range(len(x))]);a.m=np.concatenate((a.m,x))
        closed(a,'Left')
