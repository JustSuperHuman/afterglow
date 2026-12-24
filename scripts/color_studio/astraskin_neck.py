"""Local rig repair on Ms Color's lower neck.

Fit the motion of a small, tightly sampled patch to its surrounding skin in
each pose, preserving second-order curvature. Regress only the high-frequency
residual back through the skin maps into existing corrective keys.
"""
import argparse
import json
import re
from types import SimpleNamespace

import numpy as np
import torch

from studio import PAIR, W, Model, Skin, tensor, to_np, norm, step
from rig import control_names, write
from bend_view import ready
from touch_up import start
from fit import apply_patch
from pose_bank import bank
from film_check import motions
from elastic import maps, threadpool_limits
from smooth_light import face_normal

WHO = PAIR[1]


def motion(a):
    assert (W/'perform/battery/pathTrialJ/ms-color-long.npz').exists()
    study,keys,labels = bank(a,'pathTrialJ')
    ids = np.arange(len(study))
    n = len(ids)
    names,film,coefs = motions(a,['stage120','handsPlaced3'])
    labels = [labels[i] for i in ids]+names
    posed = np.concatenate([study[ids],film]).astype('f')
    m = a.canonical(posed,'Neck').astype('f')
    w = np.concatenate([keys[ids],coefs]).astype('f')
    # The moving camera frames outside every fourth stage120 frame and the
    # entire handsPlaced3 set are held aside during regression.
    training = np.zeros(len(m),'f')
    training[:n:5] = 1.
    training[n:] = np.asarray([5. if k.startswith('stage120/') and int(k.rsplit('/',1)[1])%4==0 else 0.
                               for k in names],'f')
    return m,w,labels,training


def region(a,side,opt):
    q = a.p*1.e3
    center = np.array([65.61 if side=='Left' else -65.61,1514.33,63.36])
    axis = np.array([.35 if side=='Left' else -.35,.24,-1.])
    distance = ((q-center)@axis/(axis@axis)).clip(0.,opt.roll)
    radius = np.linalg.norm(q-center-distance[:,None]*axis,axis=1)
    ids = np.flatnonzero(radius < opt.radius+3.2*opt.scale+4.)
    local = np.full(len(q),-1,'i')
    local[ids] = np.arange(len(ids))
    f = local[a.f]
    f = f[(f>=0).all(1)]
    e = local[a.edges]
    e = e[(e>=0).all(1)]
    near = radius[ids]
    active = near<opt.radius
    core = np.flatnonzero(active)
    used = np.flatnonzero(active[f].any(1))
    P = q[ids]
    N = a.N[a.first[ids]]
    # Area compensation prevents closely bunched topology from dominating
    # the regression. Tangent coordinates are local to each sample.
    face = np.cross(P[f[:,1]]-P[f[:,0]],P[f[:,2]]-P[f[:,0]])
    area = np.bincount(f.ravel(),np.repeat(np.linalg.norm(face,axis=1),3),minlength=len(ids))
    stencils = np.zeros((len(core),len(ids)))
    for row,i in enumerate(core):
        u = norm(np.cross(N[i],[0.,1.,0.]))
        v = np.cross(N[i],u)
        d = (P-P[i])/opt.scale
        x,y = d@u,d@v
        r = np.linalg.norm(d,axis=1)
        weight = np.exp(-.5*r*r)*step((3.05-r)/.45)*area.clip(.5,49.)
        basis = np.column_stack((np.ones_like(x),x,y,x*x,x*y,y*y))
        rhs = basis.T*weight
        stencils[row] = np.linalg.solve(rhs@basis+np.eye(6)*1.e-7,rhs)[0]
    base = np.array([k for k,name in enumerate(a.names) if name in control_names(a,'Shoulder',side)])
    fade = step((opt.radius-near[core])/(opt.radius*.57))
    return SimpleNamespace(ids=ids,q=P,n=N,f=f,e=e,core=core,affected=used,
                           op=stencils.astype('f'),cols=base,weights=fade.astype('f'),side=side)


def angles(n,m):
    c = np.einsum('...i,...i->...',n,m)
    return np.degrees(np.arccos(c.clip(-1.,1.)))


def metric(p,q,n):
    i,j,k = p.f[p.affected].T
    g = np.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
    g0 = np.cross(p.q[j]-p.q[i],p.q[k]-p.q[i])
    area = np.linalg.norm(g,axis=-1)/np.linalg.norm(g0,axis=-1)
    deg = angles(norm(g),norm(n[:,i]+n[:,j]+n[:,k]))
    first,second = p.e[np.isin(p.e,p.core).any(axis=1)].T
    length = np.linalg.norm(q[:,first]-q[:,second],axis=-1)/np.linalg.norm(p.q[first]-p.q[second],axis=-1)
    d = q-p.q.astype('f')
    gap = np.linalg.norm(p.op@d - d[:,p.core],axis=-1)
    return np.column_stack((deg.max(1),area.min(1),length.min(1),length.max(1),gap.max(1),gap.mean(1)))


def evaluate(a,p,m,w):
    skin = Skin(a,p.ids)
    values = []
    for i in range(0,len(m),80):
        s = slice(i,i+80)
        q,n = skin.evaluate(m[s],w[s])
        values.append(metric(p,to_np(q)*1000.,to_np(n)))
    return np.vstack(values)


def summary(metrics,labels):
    result = {}
    for key in ('all','handsPlaced3','stage120','stage120/lunge','stage120/press','stage120/wide','stage120/arnold'):
        hit = np.array([key=='all' or label.startswith(key+'/') for label in labels])
        if not hit.any():continue
        d = metrics[hit]
        result[key] = dict(poses=int(hit.sum()),over90=int((d[:,0]>90.).sum()),maxDeg=round(float(d[:,0].max()),3),
                           minArea=round(float(d[:,1].min()),3),minEdge=round(float(d[:,2].min()),3),
                           maxEdge=round(float(d[:,3].max()),3),maxResidual=round(float(d[:,4].max()),5),
                           meanResidual=round(float(d[:,5].mean()),5))
    print(result,flush=True)
    return result


def solve(a,p,m,w,training,opt):
    ids = p.ids
    core = p.core
    skin = Skin(a,ids)
    op = tensor(p.op)
    train = np.flatnonzero(training>0)
    X = w[train][:,p.cols].astype(float)
    lhs = X.T*training[train]
    rec = np.linalg.solve(lhs@X+np.eye(len(p.cols))*opt.ridge,lhs)
    # R is the true blended skinning map of each vertex in each pose.
    residual = []
    for j in range(0,len(train),80):
        rows = train[j:j+80]
        q = skin.evaluate(m[rows],w[rows],False)[0]*1000.
        d = q-skin.p[None]*1000.
        smooth = op@d - d[:,core]
        R = maps(a,m[rows],ids[core])
        residual.append(to_np(torch.linalg.solve(R,smooth[...,None])[...,0]))
    delta = (rec@np.concatenate(residual).reshape(len(train),-1)).reshape(len(rec),len(core),3)
    dp = delta*opt.strength*p.weights[None,:,None]*.001
    dp[np.abs(dp).max(2)<2.e-7] = 0.
    selection = np.ix_(p.cols,ids[core])
    old = a.morphs()[selection].copy()
    a.morphs()[selection] += dp
    skin = Skin(a,ids)
    # Preserve the neutral custom-normal offset while fitting to the revised
    # angle-weighted surface in poses. This uses no novel animation controls.
    f = torch.as_tensor(p.f,dtype=torch.long,device=skin.device)
    offset = skin.n-face_normal(skin.p[None]*1000.,f)[0]
    normal_target = []
    for j in range(0,len(train),56):
        rows = train[j:j+56]
        q = skin.evaluate(m[rows],w[rows],False)[0]*1000.
        n = face_normal(q,f)[:,core]
        R = maps(a,m[rows],ids[core])
        goal = torch.linalg.solve(R,n[...,None])[...,0]+offset[core]
        goal = torch.nn.functional.normalize(goal,dim=2)
        before = (skin.n+(tensor(w[rows])@skin.fields[1]).view(len(rows),len(ids),3))[:,core]
        target = goal*(goal*before).sum(2,keepdim=True).clip(.85,1.15)-before
        normal_target.append(to_np(target))
    stable = np.linalg.solve(lhs@X+np.eye(len(p.cols))*25.,lhs)
    dn = (stable@np.concatenate(normal_target).reshape(len(train),-1)).reshape(len(rec),len(core),3)
    dn *= p.weights[None,:,None]*opt.normals
    dn *= np.minimum(1.,.085/np.maximum(1.e-8,np.linalg.norm(dn,axis=2).max(axis=0)))[None,:,None]
    dn[np.abs(dn).max(2)<.00012] = 0.
    a.morphs()[selection] = old
    return dp.astype('f'),dn.astype('f')


def validate(opt):
    """Round trip both split streams and check collisions in the local mesh."""
    from collision import Surface,set_num_threads
    set_num_threads(3)
    assert re.fullmatch(r'skinAstra[A-Za-z0-9]+',opt.dest)
    assert opt.sides==['Left']
    a = ready(WHO,opt.src)
    p = region(a,'Left',opt)
    folder = W/'work'/opt.dest/WHO
    path = folder/f'{opt.dest}-LeftNeck.npz'
    patch = dict(np.load(path))
    assert np.array_equal(patch['rawIndex'],a.first[patch['ix']])
    assert np.isin(patch['ix'],p.ids[p.core]).all()
    raw = np.flatnonzero(np.isin(a.welded,patch['ix']))
    slots,counts = np.unique(np.searchsorted(a.offsets[1:],raw,side='right'),return_counts=True)
    stream = {str(a.ps[i]['material']):int(n) for i,n in zip(slots,counts)}
    assert set(stream)=={'0','10'}
    result = dict(raw=len(raw),welded=len(patch['ix']),keys=len(patch['names']),slotCounts=stream)
    m,w,labels,_ = motion(a)
    surf = Surface(a.p[p.ids],p.f)
    for first,tag in enumerate(opt.validate):
        if first:
            apply_patch(a,path)
        b = Model(WHO,tag,weld=False)
        for k in ('J','W','N','P','D'):
            assert np.array_equal(getattr(a,k)[raw],getattr(b,k)[raw]),k
        report = {}
        for kind,eps in [('POSITION',2.01e-7),('NORMAL',.000121)]:
            err = 0.
            for name in patch['names']:
                expected = a.morphs(kind)[a.names.index(name),a.welded[raw]]
                err = max(err,np.abs(expected-b.morph(name,kind)[raw]).max())
            report[kind] = float(err)
            assert err<eps,(kind,err)
        del b
        skin = Skin(a,p.ids,normals=False)
        hits = []
        for i in range(0,len(m),80):
            sl = slice(i,i+80)
            q = skin.evaluate(m[sl],w[sl],False)[0]
            hits.extend(surf.count(to_np(q)))
        report.update(poses=len(hits),localFaces=len(p.f),intersections=int(np.sum(hits)),
                      crossings=[labels[i] for i in np.flatnonzero(hits)])
        print(tag,report,flush=True)
        result[tag] = report
    check = W/'skinAstraCheck'
    check.mkdir(exist_ok=True)
    (check/f'{opt.dest}-validation.json').write_text(json.dumps(result,indent=2))
    assert result[opt.validate[1]]['intersections']==0


def build(opt):
    assert re.fullmatch(r'skinAstra[A-Za-z0-9]+',opt.dest)
    folder = W/'work'/opt.dest/WHO
    if opt.audit:
        a = ready(WHO,opt.src)
    else:
        a,folder = start(WHO,opt.src,opt.dest)
    m,w,labels,training = motion(a)
    print('neck audit',a.tag,'poses',len(m),'train',int((training>0).sum()),flush=True)
    log = {}
    for side in opt.sides:
        p = region(a,side,opt)
        print(side,'sites',len(p.core),'source',a.first[p.ids[p.core]].min(),flush=True)
        before = evaluate(a,p,m,w)
        log[side] = data = dict(before=summary(before,labels))
        for j in np.argsort(-before[:,0])[:3]:
            print('peak',labels[j],before[j],flush=True)
        for key in ('stage120/lunge/12','handsPlaced3/lunge/12','stage120/press/52','stage120/wide/0'):
            if key in labels:print('reference',key,before[labels.index(key)],flush=True)
        if opt.audit:continue
        dp,dn = solve(a,p,m,w,training,opt)
        ids = p.ids[p.core]
        keep = (np.abs(dp).max((0,2))>0.)|(np.abs(dn).max((0,2))>0.)
        ids,dp,dn = ids[keep],dp[:,keep],dn[:,keep]
        names = np.array(a.names)[p.cols]
        assert np.isfinite(dp).all() and np.isfinite(dn).all()
        assert np.all((a.first[ids]<a.offsets[1])|(a.first[ids]>=a.offsets[5]))
        path = folder/f'{opt.dest}-{side}Neck.npz'
        np.savez_compressed(path,ix=ids,rawIndex=a.first[ids],names=names,p=dp,n=dn)
        apply_patch(a,path)
        after = evaluate(a,p,m,w)
        data['after'] = summary(after,labels)
        data['vertices'] = len(ids)
        data['maxKeyMM'] = float(np.linalg.norm(dp,axis=2).max()*1000.)
        data['maxKeyNormal'] = float(np.linalg.norm(dn,axis=2).max())
        shift = w[:,p.cols]@dp.reshape(len(dp),-1)
        data['maxPoseMM'] = float(np.linalg.norm(shift.reshape(len(w),-1,3),axis=2).max()*1000.)
        print('patch',path.name,len(ids),data['maxKeyMM'],data['maxKeyNormal'],data['maxPoseMM'],flush=True)
        for key in ('stage120/lunge/12','handsPlaced3/lunge/12','stage120/press/52','stage120/wide/0'):
            if key in labels:print('after',key,after[labels.index(key)],flush=True)
    if not opt.audit:
        (folder/'skinAstraNeck.json').write_text(json.dumps(log,indent=2))
        if opt.proof:
            assert not (W/opt.dest/(WHO+'.glb')).exists()
            write(a,opt.dest)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dest')
    parser.add_argument('--src',default='lineF11')
    parser.add_argument('--radius',type=float,default=13.8)
    parser.add_argument('--roll',type=float,default=25.)
    parser.add_argument('--scale',type=float,default=3.2)
    parser.add_argument('--sides',nargs='+',choices=('Left','Right'),default=['Left'])
    parser.add_argument('--ridge',type=float,default=3.2)
    parser.add_argument('--strength',type=float,default=.948)
    parser.add_argument('--normals',type=float,default=.8)
    parser.add_argument('--audit',action='store_true')
    parser.add_argument('--proof',action='store_true')
    parser.add_argument('--validate',nargs=2,metavar=('BEFORE','AFTER'),
                        help='Read-only pose and collision checks against exported GLBs')
    torch.set_num_threads(3)
    with threadpool_limits(limits=1,user_api='blas'):
        opt = parser.parse_args()
        if opt.validate:
            validate(opt)
        else:
            build(opt)
