"""Diagnose residual pressure in unusually oblique, non-exercise toe bends.

The optional second pass aligns the crease with its own skinned normals.
It only uses the two non-sagittal toe controls. An exercise response above
one micron, a change at the plantar guard, or a new intersection rejects it.
"""
import argparse
import gc
import json
import numpy as np
import torch
from collision import Surface,set_num_threads
from domain import Patch
from elastic import diverse
from studio import PAIR,Skin,mul3,tensor,to_np,unit
from astraleg_views import BASE,CAP,SOURCES,clips,ready
from astraleg_audit import load,bank
from astraleg_sculpt import Leg,mapping,pose_map
from astraleg_toes import toe_cases


def work(a,opt):
    side='Left'
    source=load(a,opt.tag,side)
    b=Leg(a,side)
    part=Patch(a,'Toes',side)
    j=mapping(b.ids,len(a.p))[part.ix]
    assert np.min(j)>=0
    edits=mapping(source['ix'],len(a.p))[part.ix]
    valid=(edits>=0)&(b.fade[j]>0.)
    support=part.mask*b.fade[j]*valid*(part.p[:,1]<95.)
    names=[b.gain('ToesSide'),b.gain('ToesRoll')]
    cols=[a.names.index(k)for k in names]
    m,w,labels=bank(a,'pathTrialJ')
    exercise=np.concatenate([c[:,cols]for t in sorted(set(('stage120',CAP[a.who])))
                                for _,_,c in clips(a,t)])
    stress=[i for i,key in enumerate(labels)if key in {
            'test/holdout/'+str(n) for n in (624,626,633,636)}]
    oblique,_=toe_cases(a,side,w)
    others=oblique[diverse(w[oblique][:,part.cols],16)]
    rows=np.asarray([*stress,*[k for k in others if k not in stress]])
    m1,w1=a.canonical(m[rows],side+'Foot'),w[rows]
    R,q=pose_map(a,part.ix,m1,w1)
    normals=Skin(a,part.ix).evaluate(m1,w1)[1]
    F=tensor(w1[:,cols])
    p=tensor(part.p)
    q=tensor(q)
    R=tensor(R)
    e=torch.as_tensor(part.edges[part.rest>1.5],dtype=torch.int64)
    i,j=e.T
    length=(p[i]-p[j]).norm(dim=-1)
    f=torch.as_tensor(part.faces,dtype=torch.int64)
    l,r,s=f.T
    area=torch.linalg.cross(p[r]-p[l],p[s]-p[l]).norm(dim=-1)
    nz=area>2.5
    f=f[nz];area=area[nz]
    l,r,s=f.T
    normal=unit(normals[:,l]+normals[:,r]+normals[:,s])

    def assess(x):
        ratio=(x[:,i]-x[:,j]).norm(dim=-1)/length
        cross=torch.linalg.cross(x[:,r]-x[:,l],x[:,s]-x[:,l])/area[None,:,None]
        size=cross.norm(dim=-1)
        signed=(cross*normal).sum(dim=-1)
        align=signed/size.clamp_min(.003)
        return ratio,size,signed,align

    def metrics(x,ct=4):
        stretch,size,signed,cosine=assess(x)
        return dict(above2=int((stretch[:ct]>2.).sum()),below035=int((stretch[:ct]<.35).sum()),
                    above45deg=int((cosine[:ct]<.7071).sum()),above90deg=int((signed[:ct]<0).sum()),
                    collapsed=int((size[:ct]<.10).sum()),peak=float(stretch[:ct].max()))

    ratio,size,signed,align=assess(q)
    mask=np.zeros(part.n,bool)
    tri=f[((align<.53)|(size<.21)).any(0)]
    pairs=e[((ratio>1.87)|(ratio<.41)).any(0)]
    mask[np.unique(np.r_[to_np(tri).ravel(),to_np(pairs).ravel()])]=True
    for _ in range(3):
        mask[np.unique(part.faces[mask[part.faces].any(1)])]=True
    use=np.where(mask&(support>0.))[0]
    initial=metrics(q)
    print(a.who,'candidates',len(use),initial,'exercise range',
          np.abs(exercise).max(0).round(7),flush=True)
    for label,problem in [('reversed',f[(align[:4]<0.).any(0)]),
          ('collapsed',f[(size[:4]<.1).any(0)]),('stretch',e[(ratio[:4]>2.).any(0)])]:
        if not len(problem):continue
        x=to_np(problem)
        loc=part.p[x].mean(1)-b.toe
        print(label,len(x),'blocked',int((support[x].max(1)<.001).sum()),
             'bounds',loc.min(0).round(1),loc.max(0).round(1),flush=True)
    if not len(use) or not opt.iters:return
    weight=tensor(support[use][None,:,None])
    params=torch.zeros((2,len(use),3),requires_grad=True)
    def response():
        d=torch.zeros((2,part.n,3),dtype=q.dtype)
        d[:,use]=params*weight
        return d
    def pose(d):
        dw=(F@d.reshape(2,-1)).reshape(q.shape)
        return q+mul3(R,dw)
    def loss():
        d=response()
        x=pose(d)
        stretch,_,dot,c=assess(x)
        angle=.37*(.5-c).relu().square()+3.2*(.23-dot).relu().square()
        strain=(stretch-1.79).relu().square()+(.48-stretch).relu().square()
        shift=x-q
        hold=.015*shift.square().sum()+.007*d.square().sum()
        hold+=.75*(shift.norm(dim=-1)-.56).relu().square().sum()
        shear=(d[:,i]-d[:,j]).square().sum(-1)/length[None].clamp_min(2.)**2
        return angle.sum()+1.51*strain.sum()+hold+.13*shear.sum()
    solver=torch.optim.LBFGS([params],lr=1.,max_iter=opt.iters,
            history_size=8,line_search_fn='strong_wolfe')
    def closure():
        solver.zero_grad(set_to_none=True)
        value=loss()
        value.backward()
        return value
    start=float(solver.step(closure).detach())
    surf=Surface(part.p,part.faces)
    with torch.no_grad():
        print('loss',round(start,3),round(float(loss()),3),flush=True)
        d=response()
        d[d.norm(dim=-1)<.0004]=0.
        best=None
        for k in [1.,.91,.8,.67,.50,.40,.25,.15]:
            v=pose(k*d)
            score=metrics(v)
            peak=float((v-q).norm(dim=-1).max())
            hits=int(surf.count(to_np(v)).sum())
            print(a.who,k,'crossings',hits,'shift',round(peak,4),score,flush=True)
            if hits or peak>1.:continue
            if score['above90deg']>initial['above90deg'] or score['collapsed']>initial['collapsed']:continue
            if score['above45deg']>initial['above45deg']:continue
            best=k,score,peak
            break
        if best is None:return
        k,final,peak=best
        d=to_np(d)*k
    assert np.all(d[:,~valid]==0)
    moved=np.where(np.any(d!=0.,axis=(0,2)))[0]
    active=(exercise@d[:,moved].reshape(2,-1)).reshape(len(exercise),-1,3)
    clip_shift=float(np.linalg.norm(active,axis=-1).max())
    if clip_shift>.001:
        print(a.who,'rejected clip shift',clip_shift)
        return
    assert part.p[moved,1].max()<95.
    keys=[source['names'].tolist().index(k) for k in names]
    source['p'][np.ix_(keys,edits[moved])]+=d[:,moved]*.001
    out=BASE/opt.dest/a.who
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'legAstra-Left.npz',**source)
    info=dict(source=opt.tag,controls=names,sites=len(moved),before=initial,after=final,
              finalScale=k,maxShift=peak,clipShift=clip_shift)
    (out/'legAstraPressure.json').write_text(json.dumps(info,indent=2))
    print(a.who,'exercise peak',clip_shift,'mm',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('dest')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--iters',type=int,default=38)
    opt=p.parse_args()
    assert opt.dest.isalnum()and opt.dest.startswith('legAstra')
    torch.set_num_threads(3)
    set_num_threads(3)
    for who in ([opt.who] if opt.who else PAIR):
        a=ready(who,SOURCES[who])
        work(a,opt)
        del a
        gc.collect()
