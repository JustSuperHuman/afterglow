"""Grip a cylindrical handle with the actual DQ surface. Hand-space solve, reused throughout a lift."""
from grasp import *
import torch
from studio import DEFAULT_DEVICE,tensor,tqrot,tqmul,dual_skin,unit,to_np,mul3
from scipy.spatial import cKDTree

def local(a,m,gear,side):
    i=a.idx[side+'Hand']
    h=np.linalg.inv(m[:,i])
    return h[:,None]@m,h@gear

def rows(a,bar,side):
    data=[];props=[]
    for name in (['row','deadlift','overhead'] if bar else ['curl','wide','raise','press','squat','arnold']):
        m,g,info=course(a,name,5)
        if a.profile:m=helper_rotations(a,m,a.profile)
        x,y=local(a,m,g[:,0 if bar else SIDES.index(side)],side)
        data.append(x);props.append(y)
    return np.concatenate(data),np.concatenate(props),info

def hand_model(a,side,ids,m):
    # One full hand, left/right symmetrized in its reference basis.
    sign=1 if side=='Left' else -1
    basis=tensor([1,sign,sign])
    pivot=tensor(a.head(side+'Hand')*1000)
    vtx=a.first[ids]
    skin=Skin(a,ids,normals=False)
    fids=joint_ids(a,side)
    names=set(fids.ravel().tolist())
    idx=torch.as_tensor(fids.ravel().astype('int64'),device=DEFAULT_DEVICE)
    jp=tensor(a.jp[fids]*1000)-pivot
    mats=tensor(m[0,:,:3,:])
    mats[:,:,3]=mats[:,:,3]*1000+mats[:,:,:3]@pivot-pivot
    q0=tensor(quat(m[0,:,:3,:3]))
    w=tensor(a.weights(m[0]))
    features=[]
    for row in a.features:
        j=a.idx[row['joint']]
        if j in names:
            i=a.names.index(row['shape'])
            el=np.where(fids.ravel()==j)[0][0]
            features.append((i,el,row['to'],row['axis'],'gate' in row))
    cols,el,r,c,mask=np.array(features).T
    cols,el,r,c=[torch.as_tensor(k,dtype=torch.int64,device=DEFAULT_DEVICE)for k in (cols,el,r,c)]
    den=tensor(mask)
    deltas=skin.fields[0][cols]*1000
    w[cols]=0.
    base=(w@(skin.fields[0]*1000)).view(-1,3)+(skin.p*1000-pivot)
    def forward(v):
        vec=v*basis
        local_q=unit(torch.cat([(1.-vec.square().sum(-1,keepdim=True)).clamp_min(.001).sqrt(),vec],-1))
        a0=local_q[:,0];a1=tqmul(a0,local_q[:,1]);a2=tqmul(a1,local_q[:,2])
        q=torch.stack([a0,a1,a2],dim=1)
        rot=tqrot(q)
        h0=jp[:,0]-mul3(rot[:,0],jp[:,0])
        h1=h0+mul3(rot[:,0]-rot[:,1],jp[:,1])
        h2=h1+mul3(rot[:,1]-rot[:,2],jp[:,2])
        t=torch.stack([h0,h1,h2],1)
        J=torch.index_copy(mats,0,idx,torch.cat([rot,t[...,None]],-1).reshape(-1,3,4))
        Q=torch.index_copy(q0,0,idx,q.reshape(-1,4))
        aff=dual_skin(J[None],Q[None],skin.j,skin.w,skin.d)[0]
        R=tqrot(local_q).reshape(-1,3,3)
        s=R[el,r,c]
        s=torch.where(c==r,.5*(1.-s),s)
        gate=.5*(1.-R[el,0,0])
        s=s*(1.-den+den*gate.square())
        x=base+(s@deltas).view(-1,3)
        return mul3(aff[:,:,:3],x)+aff[:,:,3]
    return forward,skin,pivot

def solve(a,bar,side):
    group=0 if bar else SIDES.index(side)
    full,gear,info=rows(a,bar,side)
    m=full[:1]
    v=inputs(a,m,side)[0]
    ids,cat=sets(a,side)
    ids=ids[::2];cat=cat[::2]
    forward,skin,pivot=hand_model(a,side,ids,m)
    vtx=a.first[ids]
    axis=tensor(gear[0,:3,1])
    center=tensor(gear[0,:3,3]*1000)-pivot
    offset=(center*axis).sum()
    center=center-offset*axis
    radius=info['hardware'][group][0][0]*1000
    R=radius*.965
    def dist(q,shift):
        p=q-center-shift
        return (p-axis*(p*axis).sum(-1,keepdim=True)).norm(dim=-1)-R
    init=tensor(v)
    initial=forward(init)
    # Verify the differentiation path against the generic skin evaluator.
    reference=skin.evaluate(m,a.weights(m[0])[None],False)[0][0]*1000-pivot
    print(a.who,bar,side,'radius',round(R,2),'surface agreement',round(float((initial-reference).abs().max()),4),flush=True)
    control=torch.zeros((5,3,3),device=DEFAULT_DEVICE,requires_grad=True)
    centers=torch.zeros(3,device=DEFAULT_DEVICE,requires_grad=True)
    limit=tensor([[[.045,.071,.11],[.024,.019,.112],[.018,.018,.15]]]*4+[[[.085,.07,.070],[.062,.074,.058],[.040,.067,.046]]])
    mask=torch.as_tensor(cat.astype('int64'),device=DEFAULT_DEVICE)
    offset_index=torch.as_tensor(a.J[vtx][np.arange(len(vtx)),np.argmax(a.W[vtx],axis=1)],device=DEFAULT_DEVICE)
    pads=[torch.nonzero(offset_index==a.idx[f'{side}Hand{digit}{j}']).view(-1) for digit in ['Index','Middle','Ring','Pinky','Thumb'] for j in [2,3]]
    def read():
        dv=control*limit
        q=forward(init+dv)
        shift=centers*5.
        shift=shift-axis*(shift*axis).sum()
        d=dist(q,shift)
        return q,d,dv,shift
    def report(q,d,shift):
        gaps=[round(float(d[mask==k].min().detach()),2)for k in range(6)]
        gaps2=[round(float(d[i].min().detach()),2)for i in pads]
        print('gap mm',gaps,'pads',gaps2,'offset',to_np(shift).round(2),'in',int((d<-1).sum()),flush=True)
    report(initial,dist(initial,0),centers)
    opt=torch.optim.LBFGS([control,centers],lr=.54,max_iter=210,history_size=28,line_search_fn='strong_wolfe',tolerance_change=1.e-7)
    def closure():
        opt.zero_grad()
        q,d,dv,shift=read()
        inside=(-d-.34).relu().square()
        need=torch.stack([torch.topk(d[i],k=10,largest=False).values.mean()for i in pads])
        loss=1.41*inside.sum()+3.9*(need-.26).square().sum()+.31*control.square().sum()+.185*shift.square().sum()
        loss=loss+control.abs().sub(1.35).relu().square().sum()*11.
        loss.backward()
        return loss
    opt.step(closure)
    q,d,dv,shift=read()
    report(q,d,shift)
    result=to_np(init+dv)
    # Hardware moves with the local hand in a single-arm exercise.
    # A shared bar needs a fixed centre. The forearm solve then brings each palm
    # to a matching contact along the bar without displacing either shoulder.
    return result,to_np(shift)*.001,R*.001

def path(a):return W/'work'/a.tag/a.who/'grips.npz'
def fit(who,tag):
    a=Model(who,tag)
    shifts=[];values=[];radii=[]
    for bar in (False,True):
        for side in SIDES:
            q,s,r=solve(a,bar,side)
            shifts.append(s);values.append(q);radii.append(r)
    dest=path(a)
    dest.parent.mkdir(exist_ok=True,parents=True)
    np.savez(dest,shift=shifts,values=values,radius=radii)
if __name__=='__main__':
    torch.set_num_threads(3)
    for who in PAIR if sys.argv[1]=='pair' else (sys.argv[1],):fit(who,sys.argv[2])
