"""Preserve muscle diameters under loaded rotation with smooth, distributed corrections.
Optimize only the missing cross-sectional support away from the flexion crease.
"""
from studio import *
from motion import synthetic,helper_rotations
from volume import stations,measure
from clay import vertex_normals
from rig import control_names,write
def indices(field):return torch.as_tensor(np.asarray(field,dtype=np.int64),device=DEFAULT_DEVICE)
import torch
import argparse

def compression(a,side,part):
    start,end,final=[a.idx[side+k]for k in ('Arm','ForeArm','Hand')]
    i,j=(start,end)if not part else(end,final)
    k=a.head(side+'Arm')
    length=np.linalg.norm(a.jp[j]-a.jp[i])
    axis=(a.jp[j]-a.jp[i])/length
    radius=norm(np.cross(axis,[0,0,1.]))
    rz=norm(np.cross(axis,radius))
    direction=1 if side=='Left' else -1
    # Both the authored hanging section and neutral bind serve as references.
    hang=min(k['elevation']for k in a.arm[side.lower()])
    rest=synthetic(a,{side+'Arm':orient(np.array([0.,0.,1.]),np.deg2rad([hang*direction]))})
    rest=helper_rotations(a,rest,a.profile)
    m=np.concatenate([a.bind(),rest,a.m])
    coef=np.concatenate([[a.weights(row) for row in m[:2]],a.coefs])
    bones=position(m,a.jp)
    av=norm(bones[:,j]-bones[:,i])
    u=norm(np.cross(av,np.where(abs(av[:,1:2])<.9,np.array([0,1,0.]),np.array([0,0,1.]))))
    v=np.cross(av,u)
    bases=tensor(np.stack([u,v],-1))
    flex=np.arccos(np.sum(norm(bones[:,end]-bones[:,start])*norm(bones[:,final]-bones[:,end]),1).clip(-1,1))
    places=[q for q in stations(a,side,True,dense=True) if q[0]==part and q[1] in ((.4,.5,.6,.7,.78) if part else (.3,.4,.5,.6,.7))]
    all_ids=np.unique(np.concatenate([r[-1] for r in places]))
    lut=np.zeros(len(a.p),int);lut[all_ids]=np.arange(len(all_ids))
    limb=Skin(a,all_ids,normals=False)
    q=torch.cat([limb.evaluate(m[t:t+128],coef[t:t+128],False)[0] for t in range(0,len(m),128)])*1000.
    conditions=[]
    for _,station,_,_,_,ids in places:
        local=lut[ids]
        area,ratio=measure(to_np(q[:,local]),av)
        if not part and station==.3 and (ratio[0]<.6 or area[1]<area[0]*.8):continue
        floor=min(area[:2]);roundness=min(.7,*ratio[:2])
        reach=1.15*np.sqrt(2*floor)/np.tan(np.maximum((np.pi-flex)/2,.05))+40
        active=~(((1.-station if not part else station)*length*1.e3<reach)&(flex>np.pi*.25))
        active[:2]=False
        limits=np.array([.925,1.014])
        if station==.3 and not part:limits[0]=.89
        actual=np.column_stack([area/floor,ratio/roundness])
        low=actual[active].min(0)
        # Distal stations enter the wrist. Do not force the naturally oval
        # wrist cross-section toward a circular one, especially in a closed grip.
        if part and station>.74 and low[0]>.946 and low[1]>.97:continue
        if np.all(low>limits+.016):continue
        print(a.who,side,'distal'if part else'proximal',station,'start',np.round(low,3),flush=True)
        conditions.append((indices(local),tensor([floor,roundness]),tensor(limits),tensor(active.astype(float)),station))
    if not conditions:return
    # Bounded, smooth modes across the muscle belly, with zero ends and no
    # wholesale displacement of either the insertion or the tendon.
    p=a.p-a.jp[i]
    d=(p@axis)/length
    rad=np.c_[p@radius,p@rz]
    if part:
        win=step((d-.18)/.33)*step((.975-d)/.192)
        stations_t=[.44,.70,.81]
    else:
        win=step((d-.167)/.232)*step((.902-d)/.233)
        stations_t=[.37,.51,.67]
    win*=step((.138-np.linalg.norm(rad,axis=1))/.043)
    ids=np.flatnonzero(win>1.e-5)
    def modes(ix):
        a,b=(rad[ix]/(.045 if part else .064)).T
        field=win[ix,None]*np.exp(-((d[ix,None]-stations_t)/.154)**2)
        # Decouple the two transverse directions and the rotated ellipse.
        xx=a[:,None]*radius;yy=b[:,None]*rz;xy=a[:,None]*rz+b[:,None]*radius
        return (field.T[:,None,:,None]*np.stack([xx,yy,xy])[None]).reshape(-1,len(ix),3)
    mode=tensor(modes(all_ids))
    cols=[j for j,name in enumerate(a.names)if name.startswith(tuple('Response'+side+k for k in (('Wrist','Elbow') if part else ('Shoulder','Elbow'))))]
    keys=tensor(coef[:,cols])
    at=dual_skin(tensor(m[:,:,:3,:]),tensor(quat(m[:,:,:3,:3])),limb.j,limb.w,limb.d)[...,:3]
    base=q@bases
    forward=at.swapaxes(-1,-2)@bases[:,None]
    params=torch.zeros((len(cols),len(mode)),device=DEFAULT_DEVICE,requires_grad=True)
    count=0
    def criterion(show=False):
        strength=keys@params
        delta=(strength@mode.reshape(len(mode),-1)).view(len(m),-1,3)
        target=base+(delta[...,None]*forward).sum(2)
        energy=0.
        for index,bound,goal,active,t in conditions:
            x=target[:,index]
            x=x-x.mean(1,keepdim=True)
            cov=x.transpose(1,2)@x/len(index)
            xx,yy,xy=cov[:,0,0],cov[:,1,1],cov[:,0,1]
            mean=xx+yy
            diff=((xx-yy)**2+4*xy**2+.0001).sqrt()
            metric=torch.stack([(xx*yy-xy**2).clamp_min(.002).sqrt(),
                            ((mean-diff).clamp_min(.001)/(mean+diff).clamp_min(.002)).sqrt()],1)/bound
            missing=(goal-metric).relu()*active[:,None]
            energy=energy+missing.square().sum()+missing.square().amax()*2.
            if show:print(' ',t,'end',to_np(metric[active>.5].amin(0)).round(4),flush=True)
        return energy*3.e4+params.square().sum()*.14+strength.square().mean()*.8+.025*strength[1].square().sum()+.17*(delta.abs()-2.6).relu().square().mean()
    opt=torch.optim.LBFGS([params],lr=1.,max_iter=164,line_search_fn='strong_wolfe',history_size=17,tolerance_change=1.e-8)
    def closure():
        opt.zero_grad(set_to_none=True)
        E=criterion()
        E.backward()
        return E
    opt.step(closure)
    with torch.no_grad():
        criterion(True)
        change=np.einsum('km,mni->kni',to_np(params),modes(ids))*.001
        movement=np.linalg.norm(change,axis=-1).max()*1.e3
        print('diameter correction mm',round(movement,2),flush=True)
        if movement>3.5:raise ValueError('Corrective response beyond surface support')
    pos=a.morphs('POSITION')
    normals=a.morphs('NORMAL')
    ok=np.zeros(len(a.p),bool);ok[ids]=True
    tri=a.f[ok[a.f].any(axis=1)]
    before=vertex_normals(a.p,tri)
    for j,d in zip(cols,change):
        new=a.p.copy()
        new[ids]+=d
        pos[j,ids]+=d
        normals[j,ids]+=(vertex_normals(new,tri)-before)[ids]

def fit(a):
    a.load().set_weights()
    for side in SIDES:
        for part in (0,1):compression(a,side,part)
    return a

if __name__=='__main__':
    torch.set_num_threads(6)
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('out',nargs='?')
    p.add_argument('--who',choices=PAIR)
    args=p.parse_args()
    for who in ([args.who]if args.who else PAIR):
        a=fit(Model(who,args.tag))
        if args.out:write(a,args.out)
        del a
