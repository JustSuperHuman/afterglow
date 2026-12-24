"""Contact-aware stance for imported clips. Work in model-space millimetres.
Take up separation on the free knee swivel before moving a loaded ankle.
Joint lengths and the original world orientation of each shoe are preserved.
"""
import numpy as np
from studio import SIDES,PAIR,W,Model,position,norm,relative,rotvec,orient
from shoulder_path import shortest,dot,size,multiply
from grounded import subtree
from motion import helper_rotations
import json

# Segment, distance down the shaft, lateral shift, anterior shift and radius.
# These are per-character starting envelopes in the respective bind frames.
def guides(who):
    if who=='mr-color':
        return [
         [0,132, -1,6,88],[0,180,-1,14,91],[0,222,-2,20,88.5],[0,276,-3,25,81.5],
         [0,330,-4,29,73],[0,381,-6,29,64.5],[0,423,-5,34,59],
         [1,22,-2,27,54],[1,77,-3,7,60],[1,131,-3,-5,66],[1,192,-2,-5,65],
         [1,248,-1,-3,52],[1,307,0,3,39],[1,363,0,4,34],[1,422,0,0,32],
         [2,17,-9,-19,34],[2,19,-11,39,41],[2,21,-11,97,45],[2,32,-16,151,48],[2,41,-33,191,34]]
    return [
         [0,129,5,10,98],[0,177,3,7,92],[0,225,1,4,87],[0,275,-4,0,77],
         [0,327,-8,-2,70],[0,369,-9,-6,65],[0,405,-6,-10,63],
         [1,28,2,-24,58],[1,76,6,-30,63],[1,130,7,-31,66],[1,185,8,-24,60],
         [1,239,6,-15,46],[1,297,4,-4,34],[1,350,3,-2,32],[1,408,0,0,32],
         [2,16,2,-17,34],[2,13,0,33,42],[2,19,-7,96,45],[2,32,-12,153,50],[2,40,-24,195,42]]
def live(cap,who):
    d=np.load(W/'perform'/'battery'/cap/(who+'-long.npz'))
    l=d['labels'];ix=np.flatnonzero([s.startswith(('test/holdout/','secondary/capture/'))for s in l])
    return d['mat'][ix].astype(float),d['w'][ix],ix
def joints(a,m,side):
    ii=[a.idx[side+p] for p in ('UpLeg','Leg','Foot','ToeBase')]
    p=position(m[:,ii],a.jp[ii])*1000.
    return np.swapaxes(p,0,1)[:3],np.swapaxes(m[:,ii,:3,:3],0,1)[:3]

def samples(P,R,sgn,G):
    X=np.asarray(G)
    result=np.empty((P.shape[1],len(G),3))
    for i in range(3):
        sel=X[:,0]==i
        delta=X[sel][:,[2,1,3]]*[sgn,-1.,1.]
        result[:,sel]=P[i,:,None]+delta@R[i].transpose(0,2,1)
    return result
def cross_id(G):
    # Only compare anatomically neighbouring samples along the chains.
    x=np.asarray(G)
    t=x[:,1]+430*x[:,0]+x[:,3]*(x[:,0]==2)
    return np.where(abs(t[:,None]-t[None,:])<165.)

def gaps(a,m,G=None):
    if G is None:G=guides(a.who)
    U,V=[samples(*joints(a,m,s),sgn,G)for s,sgn in zip(SIDES,(1,-1))]
    I,J=cross_id(G)
    r=np.array(G)[:,4]
    return size(U[:,I]-V[:,J])-r[I]-r[J],I,J

def truth(a,idx,orig='studio32-pathTrialJ-total32'):
    d=np.load(W/'metrics'/f'{a.who}-{orig}.npz')
    R=d['rows'];P=d['pair'];parts=d['parts']
    nm=['hip','thigh','knee','shin','ankle','toes']
    def group(k):
        return np.where(np.isin(parts[P[:,0]],['L'+p for p in nm[:k]])&
            np.isin(parts[P[:,1]],['R'+p for p in nm[:k]]))[0]
    def total(k):return np.bincount(R[group(k)],minlength=len(d['labels']))[idx]
    x=total(3);y=total(4)-x;z=total(6)-x-y
    return np.c_[x,y,z]

def assess(a,m,idx,G=None,orig='studio32-pathTrialJ-total32',deep=False):
    cnt=truth(a,idx,orig)
    v,i,j=gaps(a,m,G)
    g=np.maximum(i,j)
    for col,(lo,hi)in enumerate([(0,8),(9,13),(14,19),(-1,20)]):
        mask=(g>=lo)&(g<=hi)
        near=v[:,mask].min(1)
        contacts=cnt[:,col]if col<3 else cnt.sum(1)
        active=contacts>0
        if not active.any():continue
        print(a.who,col,'cases',active.sum(),'in',idx.shape,'gaps',np.round(np.percentile(near[active],[0,50,90,98,100]),1),'FP/FN for gaps -8/0/6/12',[(int(sum((near<t)&~active)),int(sum((near>=t)&active)))for t in (-8,0,6,12)])
        if deep:
            I=np.where(mask)[0][np.argmin(v[:,mask],1)]
            for sel in [active& (near>0),~active&(near<-8),active&(near<-35)]:
                u=np.flatnonzero(sel)
                if not len(u):continue
                u=u[np.argsort(-abs(near[u]))[:8]]
                print(', '.join(f'{idx[k]} ({contacts[k]}): {near[k]:.0f} {i[I[k]]}.{j[I[k]]}'for k in u))
if __name__=='__main__':
    for who in PAIR:
        a=Model(who,'motion35',weld=False)
        M,W0,rows=live('wrist37',who)
        assess(a,M,rows,deep=True)
