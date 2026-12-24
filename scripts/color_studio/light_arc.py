"""Small response-space corrections to shallow shading creases.
Leave the artist's bind normals, positions and response drivers untouched.
Keep skinned light directions inside a cone around the geometric face normal.
"""
import argparse
from types import SimpleNamespace
import numpy as np
import torch
from studio import W,PAIR,SIDES,Skin,tensor,to_np,unit,DEFAULT_DEVICE
from light_direction import take_data,geo
from elastic import start,bank,maps
from rig import control_names
from fit import apply_patch
from scipy.optimize import minimize
def controls(a,part,side):
    sets={'shoulder':('Shoulder','Elbow'),'elbow':('Elbow','Shoulder','Wrist'),
          'wrist':('Wrist','Elbow','Digits'),'fingers':('Digits','Wrist'),
          'hip':('Pelvis','Waist'),'knee':('Knee','Hip'),'ankle':('Ankle','Toes')}
    names=[]
    for g in sets[part]:
        for key in control_names(a,g,'' if g=='Waist' else side):
            if key not in names:names.append(key)
    return names
def data(a,sites,f,m,w):
    ids,ix=np.unique(f,return_inverse=True)
    idx=np.searchsorted(ids,sites)
    inverse=np.full(len(ids),-1)
    inverse[idx]=np.arange(len(idx))
    vi=inverse[ix.reshape(-1,3)]
    tri=torch.as_tensor(ix.reshape(-1,3).astype('int64'),device=DEFAULT_DEVICE)
    skin=Skin(a,ids)
    parts=[]
    for start in range(0,len(m),296):
        s=slice(start,start+296)
        q,n=skin.evaluate(m[s],w[s])
        i,j,k=tri.T
        y=unit(torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i]))
        total=n[:,i]+n[:,j]+n[:,k]
        raw=skin.n[None]+(tensor(w[s])@skin.fields[1]).view(len(q),-1,3)
        R=maps(a,m[s],sites)
        parts.append([total,y,raw[:,idx],R,n[:,idx]])
    return (torch.as_tensor(vi,device=DEFAULT_DEVICE),*[torch.cat(seq)for seq in zip(*parts)])
def direct(a,ids,f,m,w,film,names,opt):
    channel=np.array([a.names.index(n) for n in names])
    key=w[:,channel].astype(float)
    cov=key.T@key/len(w)+np.eye(len(channel))*opt.ridge
    # Work in a whitened basis. A small displacement then means a small
    # expected change in light across the full validation set.
    U=tensor(np.linalg.inv(np.linalg.cholesky(cov)).T)
    F=tensor(key)@U
    vi,total,face,raw,R,old=data(a,ids,f,m,w)
    initial=(unit(total)*face).sum(-1)
    boundary=np.cos(np.deg2rad(opt.goal))
    # Increase the safety margin at once-visible misses. In other poses
    # avoid creating new shading errors or chasing unrelated old ones.
    target=torch.minimum(torch.full_like(initial,boundary),initial-.002)
    target[:film]=boundary
    ii,jj=torch.where(initial<.87)
    adj=vi[jj]
    c=total[ii,jj]
    normal=face[ii,jj]
    limit=target[ii,jj]
    ext=torch.where(ii<film,1.,.48)
    relevant=np.unique(to_np(ii))
    # Keep at most three contributions per face. A fixed neighbouring
    # vertex contributes exactly zero difference.
    touched=torch.unique(ii[:,None]*len(ids)+adj.masked_fill(adj<0,0))
    b=torch.div(touched,len(ids),rounding_mode='floor');v=touched%len(ids)
    lut=torch.searchsorted(touched,ii[:,None]*len(ids)+adj.masked_fill(adj<0,0))
    kernel=R[b,v]
    low=raw[b,v]
    first=old[b,v]
    gate=(adj>=0).float()[...,None]
    def measure(x):
        d=(F@x.reshape(len(channel),-1)).reshape(len(m),len(ids),3)
        dr=(kernel@(low+d[b,v])[...,None])[...,0]
        delta=unit(dr)-first
        view=c+(gate*delta[lut]).sum(1)
        score=(unit(view)*normal).sum(-1)
        return d,score,dr
    def objective(vec):
        t=tensor(vec.reshape(len(channel),len(ids),3)).requires_grad_(True)
        d,y,g=measure(t)
        error=(limit-y).clamp_min(0.)
        penalty=(error.square()*ext).sum()
        repair=t.square().sum()+opt.strong*penalty
        # Broadly distributed changes are fine. Excessively large changes
        # and near-zero pre-normalization vectors are unreliable in motion.
        repair=repair+2.45*(d.square().sum(-1)-.095).clamp_min(0).square().sum()
        repair=repair+.42*(.41-g.norm(dim=-1)).clamp_min(0).square().sum()
        repair.backward()
        return float(repair.detach()),to_np(t.grad).reshape(-1).astype(float)
    sol=minimize(objective,np.zeros(len(ids)*len(channel)*3),method='L-BFGS-B',jac=True,options={'ftol':2.e-10,'maxiter':opt.iters,'gtol':.00005,'maxcor':24})
    x=tensor(sol.x.reshape(len(channel),len(ids),3))
    change=to_np((U@x.view(len(channel),-1)).reshape(x.shape))
    d,y,g=measure(x)
    live=ii<film
    def stats(score):
        def group(i):
            s=score[i]
            return [int((s<.7071068).sum()),round(float(torch.rad2deg(torch.acos(s.min().clip(-1,1)))),2)] if len(s) else [0,0]
        return group(live),group(~live)
    print('sites',len(ids),len(f),'controls',len(channel),'steps',sol.nit,'samples',len(relevant),
          stats(initial[ii,jj]),'to',stats(y),'peak coefficient',round(float(np.linalg.norm(change,axis=2).max()),4),
          'change',np.round(np.percentile(to_np(d.norm(dim=-1)),[95,100]),3),flush=True)
    return change

def run(o):
    torch.set_num_threads(4)
    a,folder=start(o.who,o.src,o.dest)
    m,w,labels=take_data(a,o.cap)
    film=len(m)
    B,F,_=bank(a,o.bank)
    m=np.concatenate([m,B[::o.step]])
    w=np.concatenate([w,F[::o.step]])
    del B,F
    file=W/'metrics'/(o.study+'-'+o.who+'-'+o.probe+'-lighting.npz')
    base=np.load(file)
    f,z,area,names=geo(a)
    hot=base['faces'][base['peak']>o.threshold]
    x=a.p[f[hot],0].mean(1)
    for part in o.groups:
      for d,side in zip([1,-1],SIDES):
        use=f[hot[(z[hot]==names.index(part)+1)&(d*x>0)]]
        if not len(use):continue
        print(part,side,len(use),flush=True)
        ids=np.unique(use)
        controls_here=controls(a,part,side)
        faces=f[np.isin(f,ids).any(1)&(area>2.47e-6)]
        dn=direct(a,ids,faces,m,w,film,controls_here,o)
        assert np.isfinite(dn).all()
        dn[np.abs(dn).max(2)<.00015]=0.
        file=folder/(o.dest+'-'+part+side+'.npz')
        np.savez(file,ix=ids,rawIndex=a.first[ids],names=controls_here,n=dn,p=np.zeros_like(dn))
        apply_patch(a,file)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['who','src','dest','study']:p.add_argument(k)
    p.add_argument('--probe',default='staged19')
    p.add_argument('--cap',default='staged29')
    p.add_argument('--bank',default='pathTrialJ')
    p.add_argument('--groups',nargs='+',default=['wrist','fingers','shoulder','elbow','knee','ankle','hip'])
    p.add_argument('--iters',type=int,default=136)
    p.add_argument('--step',type=int,default=2)
    for k,v in [('goal',42.1),('threshold',43.3),('ridge',.004),('strong',22.)]:
        p.add_argument('--'+k,type=float,default=v)
    run(p.parse_args())

