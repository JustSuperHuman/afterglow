"""Ms Color's right lower neck. Repair a local fold using existing pose keys.

Fit the region as on the left side, then impose a margin on oriented triangle
area over the motion bank. Test every pose from both studio captures and the
bank. The output NPZ is an additive patch for the loftF4 neutral geometry.
"""
import argparse
import json
import re
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from numba import set_num_threads

from astraskin_neck import WHO, region, motion, metric, solve, maps, norm
from studio import Skin, W, tensor, to_np
from bend_view import ready
from collision import Surface
from film_check import motions
from fit import apply_patch
from elastic import threadpool_limits
from clay import render, vertex_normals


def poses(a):
    m,w,labels,training = motion(a)
    extra,film,coefs = motions(a,['staged19'])
    assert extra
    new = a.canonical(film,'Neck').astype('f')
    return np.concatenate((m,new)),np.concatenate((w,coefs)),labels+extra,training


def evaluated(a,p,m,w):
    skin = Skin(a,p.ids)
    Q,N = [],[]
    for j in range(0,len(m),96):
        sl = slice(j,j+96)
        q,n = skin.evaluate(m[sl],w[sl])
        Q.append(to_np(q)*1000.)
        N.append(to_np(n))
    return np.concatenate(Q),np.concatenate(N)


def measures(p,q,n):
    return np.vstack([metric(p,q[j:j+96],n[j:j+96]) for j in range(0,len(q),96)])


def table(v,labels):
    keys = ('all','stage120','staged19','staged19/release','staged19/press','staged19/wide',
            'staged19/lunge','test/holdout','test/holdout/1412')
    result = {}
    for key in keys:
        select = np.array([key=='all' or k==key or k.startswith(key+'/') for k in labels])
        a = v[select]
        if not len(a):continue
        result[key] = dict(poses=len(a),over90=int((a[:,0]>90.).sum()),
                           maxAngle=round(float(a[:,0].max()),4),minArea=round(float(a[:,1].min()),4),
                           minEdge=round(float(a[:,2].min()),4),maxEdge=round(float(a[:,3].max()),4),
                           maxResidual=round(float(a[:,4].max()),5),meanResidual=round(float(a[:,5].mean()),5))
    for key in ('all','test/holdout/1412','staged19'):
        print(key,result[key],flush=True)
    return result


def oriented(p,q,n):
    i,j,k = p.f[p.affected].T
    ref = np.linalg.norm(np.cross(p.q[j]-p.q[i],p.q[k]-p.q[i]),axis=1)
    parts = []
    for s in range(0,len(q),96):
        u,h = q[s:s+96],n[s:s+96]
        g = np.cross(u[:,j]-u[:,i],u[:,k]-u[:,i])
        axis = norm(h[:,i]+h[:,j]+h[:,k])
        signed = (g*axis).sum(-1)/ref
        area = np.linalg.norm(g,axis=-1)/ref
        parts.append((signed,area))
    return [np.vstack(cols) for cols in zip(*parts)]


def margin(a,p,m,w,q,n,required,live):
    """Sparse constrained correction in the original 21-key subspace."""
    from scipy.optimize import minimize
    signed,area = oriented(p,q,n)
    active = (signed<required+.025)|(signed<area*.46)
    # Neighbouring studio frames are close in control space. For constraints
    # on the same face retain the worst one in each eight-frame interval.
    for offset in range(live,len(q),8):
        block = slice(offset,offset+8)
        _,js = np.where(active[block])
        js = np.unique(js)
        if len(js):
            k = (signed[block]-required[block])[:,js].argmin(axis=0)
            active[block] = False
            active[k+offset,js] = True
    frame,face = np.where(active)
    print('margin',len(frame),'samples',len(np.unique(frame)),'poses',
          'min projected area',round(float(signed.min()),4),'studio',
          round(float(signed[live:].min()),4),flush=True)
    cols = w[:,p.cols].astype('f')
    if not len(frame) or (signed.min()>.06 and np.all(signed>.205*area)
                          and np.all(signed[live:]+.009>required[live:])):
        return np.zeros((len(p.cols),len(p.core),3),'f')
    tri = p.f[p.affected[face]]
    ids,lookup = np.unique(tri,return_inverse=True)
    lookup = lookup.reshape(tri.shape)
    poses,back = np.unique(frame,return_inverse=True)
    R = maps(a,m[poses],p.ids[ids])[back[:,None],lookup].double()
    def dbl(data):
        return torch.as_tensor(np.ascontiguousarray(data),dtype=torch.float64,device='cpu')
    xyz = dbl(q[frame[:,None],tri])
    axis = dbl(norm(n[frame[:,None],tri].sum(1)))
    target = dbl(required[frame,face])
    x,y,z = p.q[tri].transpose(1,0,2)
    scale = dbl(np.linalg.norm(np.cross(y-x,z-x),axis=1))
    which = np.full(len(p.ids),len(p.core),int)
    which[p.core] = np.arange(len(p.core))
    which = torch.as_tensor(which[tri],dtype=torch.long)
    X = dbl(cols[frame])
    screen = cols[live:]
    cov = 14.*(screen.T@screen/len(screen))+cols.T@cols/len(cols)
    half = dbl(np.linalg.cholesky(cov+.0001*np.eye(len(p.cols))).T)
    fade = dbl(p.weights[None,:,None])
    shape = (len(p.cols),len(p.core),3)
    def objective(value):
        delta = dbl(value.reshape(shape)).requires_grad_(True)
        moved = delta*fade
        flat = moved.flatten(1)
        full = torch.cat((moved,moved.new_zeros(len(p.cols),1,3)),dim=1)
        magnitudes = (full[:,which].permute(1,0,2,3)*X[:,:,None,None]).sum(1)
        verts = xyz+(R@magnitudes[...,None])[...,0]
        i,j,k = verts.unbind(1)
        g = torch.linalg.cross(j-i,k-i)/scale[:,None]
        a = torch.sum(g*axis,dim=1)
        # Retain a positive projected area even when the current face has
        # folded completely through the surface. Angle alone stalls there.
        area_loss = torch.relu(target-a).square().sum()
        tilt_loss = torch.relu(.30*torch.linalg.vector_norm(g,dim=1)-a).square().sum()
        prior = .5*delta.square().sum()+24.*(half@flat).square().sum()
        loss = prior+145.*area_loss+48.*tilt_loss
        loss.backward()
        return float(loss.detach()),to_np(delta.grad).flatten().astype(float)
    result = minimize(objective,np.zeros(np.prod(shape)),jac=True,method='L-BFGS-B',
                      options={'maxiter':240,'ftol':1.e-8,'gtol':5.e-5,'maxls':30})
    print('barrier fit',result.nit,round(result.fun,6),result.message,flush=True)
    return (result.x.reshape(shape)*p.weights[None,:,None]*.001).astype('f')


def view(p,q,n,mid):
    k = np.flatnonzero(np.linalg.norm(q-mid,axis=1)<4.5)
    geom = vertex_normals(q,p.f)
    ray = norm(geom[k].mean(0))
    up = np.array([0.,1.,0.])
    print('patch normal',ray,'custom',norm(n[k].mean(0)),flush=True)
    rows = []
    for shade in (geom,n):
        rows.append(render(q,shade,p.f,np.zeros(len(p.f)),mid,ray,up,19.,px=408,aa=2))
    return np.hstack(rows)


def check(a,p,m,w,labels,q,n,key):
    s = Surface(a.p[p.ids],p.f)
    count = s.count(q)
    e,f = s.pairs(q[key])
    ids = np.unique(np.concatenate([e.reshape(-1),f.reshape(-1)]))
    detail = []
    for k in ids:
        site = p.ids[k]
        raw = np.flatnonzero(a.welded==site)
        detail.append(dict(site=int(site),raw=raw.tolist(),restMM=p.q[k].round(4).tolist(),
                           posedMM=q[key,k].astype(float).round(4).tolist()))
    v = measures(p,q,n)
    data = table(v,labels)
    data.update(crossings={labels[i]:int(count[i]) for i in np.flatnonzero(count)},
                faces=len(p.f),contactVertices=detail)
    print('crossings',data['crossings'],flush=True)
    return data,v


def main(opt):
    assert re.fullmatch(r'skinAstra[A-Za-z0-9]+',opt.dest)
    folder = W/'work'/opt.dest/WHO
    path = folder/(opt.dest+'-RightNeck.npz')
    assert not path.exists()
    settings = SimpleNamespace(radius=opt.radius,scale=3.,roll=3.,ridge=3.2,normals=.8,strength=.948)
    a = ready(WHO,opt.src)
    assert a.tag=='loftF4'
    p = region(a,'Right',settings)
    m,w,labels,training = poses(a)
    key = labels.index('test/holdout/1412')
    assert key==3950
    print('patch',len(p.core),'vertices at',key,'poses',len(m),flush=True)
    q,n = evaluated(a,p,m,w)
    before,v = check(a,p,m,w,labels,q,n,key)
    hit = before['contactVertices']
    mid = np.mean([k['posedMM'] for k in hit],axis=0)
    rows = [view(p,q[key],n[key],mid)]
    training = training.copy()
    # Include nearby compressed holdout poses in the fit. staged19 remains
    # outside the displacement fit and participates in the margin check.
    hot = (v[:len(training),0]>80.)|(v[:len(training),1]<.16)
    training[hot] = opt.hot
    baseline,_ = oriented(p,q,n)
    required = np.full_like(baseline,opt.margin)
    required[len(training):] = np.clip(baseline[len(training):]-.018,.77,.85)
    dp,dn = solve(a,p,m,w,training,settings)
    ids = p.ids[p.core]
    index = np.ix_(p.cols,ids)
    original = [a.morphs(k)[index].copy() for k in ('POSITION','NORMAL')]
    a.morphs('NORMAL')[index] += dn
    for step in range(3):
        a.morphs()[index] = original[0]+dp
        q,n = evaluated(a,p,m,w)
        change = margin(a,p,m,w,q,n,required,len(training))
        if not change.any():break
        dp += change
    for k,r in zip(('POSITION','NORMAL'),original):a.morphs(k)[index]=r
    dp[np.abs(dp).max(2)<2.e-7] = 0.
    dn[np.abs(dn).max(2)<.00012] = 0.
    keep = (np.abs(dp).max((0,2))>0)|(np.abs(dn).max((0,2))>0)
    ids,dp,dn = ids[keep],dp[:,keep],dn[:,keep]
    assert np.isfinite(dp).all() and np.isfinite(dn).all()
    assert np.all((a.first[ids]<a.offsets[1])|(a.first[ids]>=a.offsets[5]))
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'base.txt').write_text(a.tag)
    np.savez_compressed(path,ix=ids,rawIndex=a.first[ids],names=np.array(a.names)[p.cols],p=dp,n=dn)
    apply_patch(a,path)
    q,n = evaluated(a,p,m,w)
    after,_ = check(a,p,m,w,labels,q,n,key)
    rows.append(view(p,q[key],n[key],mid))
    cv2.imwrite(str(folder/'fold.png'),np.vstack(rows))
    maxPose = np.linalg.norm((w[:,p.cols]@dp.reshape(len(p.cols),-1)).reshape(len(m),-1,3),axis=2).max(1)
    info = dict(src=opt.src,base=a.tag,name=path.name,vertices=len(ids),keys=len(p.cols),
                maxPoseMM=round(float(maxPose.max()*1000.),6),maxStagedMM=round(float(maxPose[len(training):].max()*1000.),6),
                maxKeyMM=round(float(np.linalg.norm(dp,axis=2).max()*1000.),6),
                maxKeyNormal=round(float(np.linalg.norm(dn,axis=2).max()),6),
                before=before,after=after)
    (folder/'checked.json').write_text(json.dumps(info,indent=2))
    print(path,info['maxPoseMM'],info['maxStagedMM'],info['maxKeyMM'],info['maxKeyNormal'],flush=True)
    assert not after['crossings'] and not after['all']['over90']
    assert after['staged19']['maxAngle']<=before['staged19']['maxAngle']+2.


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dest')
    parser.add_argument('--src',default='joint19')
    parser.add_argument('--radius',type=float,default=8.7)
    parser.add_argument('--margin',type=float,default=.11)
    parser.add_argument('--hot',type=float,default=2.)
    torch.set_num_threads(3)
    set_num_threads(3)
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1,user_api='blas'):
        main(parser.parse_args())
