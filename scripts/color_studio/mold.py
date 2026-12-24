"""Match sculpted views of the source without changing the animation.
Regress a smooth, angle-conditioned surface offset in each skinned tangent frame.
"""
import sys
from studio import *
from rig import control_names,write
from motion import hinges,helper_rotations
from domain import Patch
from fit import Linear
from scipy import sparse
import torch

def samples(a,b):
    A=[];B=[];names=[];weights=[]
    for slug,ids,wt in [('squat',[0,4,8,11,14,17,21,25,29,33,37,41,45,48,56,65,76,84],1.4),
                         ('lunge',[1,9,18,25,36,48,64,75],1.02)]:
        new=np.load(W/'perform'/'cut96'/a.who/(slug+'.npz'))
        old=np.load(W/'perform'/'src96'/a.who/(slug+'.npz'))
        A.extend(new['mat'][ids]);B.extend(old['mat'][ids]);weights.extend([wt]*len(ids))
        names.extend(slug+str(k)for k in ids)
    pure=hinges(a,[15,26,39,45,50,55,65,73,85,95,105,115,125,135,146,155,158])
    A.extend(helper_rotations(a,pure,a.profile));B.extend(pure)
    names.extend('bend'+str(i) for i in range(len(pure)));weights.extend([.6]*len(pure))
    raw,labels=b.load_capture(False)
    j=np.arange(0,len(raw),12)
    A.extend(helper_rotations(a,raw[j],a.profile));B.extend(raw[j])
    names.extend(labels[i] for i in j);weights.extend([.185]*len(j))
    for actor,m in [(a,A),(b,B)]:
        actor.m=np.array(m)
        actor.labels=names
        actor.set_weights()
    return np.array(weights)

def pose(a,ids,names=None):
    j=torch.as_tensor(a.J[ids].astype(np.int64),device='cpu')
    w=tensor(a.W[ids],'cpu')
    d=tensor(a.D[ids],'cpu')
    ax=dual_skin(tensor(a.m[:,:,:3],'cpu'),tensor(quat(a.m[:,:,:3,:3]),'cpu'),j,w,d)
    rows=np.where(np.abs(a.coefs).max(0)>.000001)[0]
    c=tensor(a.coefs[:,rows],'cpu')
    block=tensor(a.morphs()[:,a.welded[ids]][rows],'cpu')
    P=tensor(a.P[ids],'cpu')+(c@block.reshape(len(rows),-1)).view(len(c),-1,3)
    v=mul3(ax[...,:3],P)+ax[...,3]
    return ax[...,:3],v

def smooth(s,q,rounds):
    avg=s.smooth_operator()
    u=q.transpose(1,0,2).reshape(len(s.ix),-1)
    for t in range(rounds):u+=.632*(avg@u-u)
    return u.reshape(len(s.ix),-1,3).transpose(1,0,2)

def trial(a,b,p,wt,knee):
    # Use the original pivots for the reference, the new support fields for
    # inversion. A simultaneous weighted regression retains all hand and foot poses.
    ix=p.vertices
    R,q=pose(a,ix)
    _,goal=pose(b,ix)
    rt=R.transpose(-1,-2)
    inv=torch.linalg.inv(rt@R+torch.eye(3)*.009)@rt
    target=mul3(inv,goal-q).numpy()
    xyz=a.p[p.ix]
    x,y,z=xyz.T
    if knee:
        env=step((.252-abs(y-a.knee))/.108)*step((abs(x)-.003)/.021)
        back=step(((.065 if a.who=='ms-color'else .025)-z+.02)/.066)
        env*=.38+.62*back
        cap=.024
    else:
        # Recover the round insertion of the hamstrings into the gluteal fold
        # and soften the waistband. Keep the newer inner-thigh separation.
        env=step((a.hy+.103-y)/.129)*step((y-(a.hy-.312))/.114)
        env*=step((.106-z)/.137)
        env*=.7+.3*step((abs(x)-.015)/.055)
        cap=.031
    target=target*np.minimum(1.,cap/np.maximum(np.linalg.norm(target,axis=-1,keepdims=True),.000001))
    target=smooth(p,target,3 if knee else 9)
    F=a.coefs[:,p.cols]
    bind=np.array([.26 if n.startswith('Response') else .015 for n in p.names])
    # Oblique poses demand a stronger anchor on the contact than near extension.
    ds=np.array([.172 if i.startswith('bend') else 1. if 'squat' in i or 'lunge' in i else .066 for i in a.labels])
    Wt=wt*ds
    left=F.T*Wt[None]
    reg=np.linalg.solve(left@F+np.diag(bind),left)
    dv=(reg@target.reshape(len(F),-1)).reshape(len(p.cols),len(ix),3)
    dv*=env[None,:,None]*p.mask[None,:,None]
    # Normals for the real-time engines are solved separately from positions.
    # Keep existing authored normals and add the difference to the new surface.
    active=tensor(F,'cpu')
    moved=q+mul3(R,(active@tensor(dv.reshape(len(p.cols),-1),'cpu')).view(len(q),len(ix),3))
    i,j,k=p.faces.T
    def normals(v):
        n=torch.linalg.cross(v[:,j]-v[:,i],v[:,k]-v[:,i])
        o=torch.zeros_like(v)
        for idx in (i,j,k):o.index_add_(1,torch.as_tensor(idx,dtype=torch.int64),n)
        return unit(mul3(inv,unit(o)))
    dn=(reg@(normals(moved)-normals(q)).numpy().reshape(len(F),-1)).reshape(dv.shape)
    print(a.who,p.id,'peak',round(np.max(np.linalg.norm(dv,axis=-1))*1e3,2),'mm',flush=True)
    return np.array(p.cols),np.array(p.ix),dv.astype('f'),dn.astype('f')

def save(a,b,name):
    folder=W/'work'/name/a.who
    folder.mkdir(exist_ok=True,parents=True)
    wt=samples(a,b)
    for group,side in [('Pelvis',''),('Knee','Left'),('Knee','Right')]:
        patch=Patch(a,group,side)
        if group=='Pelvis':
            # Solve paired hip keys directly, retaining the fixed neutral anchors.
            pass
        cols,ix,dv,dn=trial(a,b,patch,wt,group=='Knee')
        np.savez(folder/(patch.id+'.npz'),names=patch.names,cols=cols,ix=ix,p=dv,n=dn)
    np.save(folder/'basis.npy',a.p)

def update(a,name,amounts):
    folder=W/'work'/name/a.who
    for file in folder.glob('*.npz'):
        patch=np.load(file)
        wt=amounts[0]if file.stem=='Pelvis' else amounts[1]
        if not wt:continue
        for key,attribute in [('p','POSITION'),('n','NORMAL')]:
            a.morphs(attribute)[np.ix_(patch['cols'],patch['ix'])]+=patch[key]*wt
    return a

if __name__=='__main__':
    torch.set_num_threads(6)
    fn,src,folder,*rest=sys.argv[1:]
    for who in PAIR:
        a=Model(who,src)
        if fn=='make':
            b=Model(who,'original')
            save(a,b,folder)
            del b
        if fn=='export':
            out,mh,mk,fh,fk=rest
            update(a,folder,[float(q)for q in ([mh,mk] if who==PAIR[0] else [fh,fk])])
            write(a,out)
        del a

