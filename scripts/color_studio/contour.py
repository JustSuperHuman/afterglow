"""A positive-area constraint for tiny crease triangles at the inner elbow.

The obstacle is a microfold caused by combined axial roll and flexion.
Use the motion of an intact wider ring as the tangent reference, and
penalize orientation loss over the complete response basis.
"""
from microdif import *
import math

def refine(a,p,keep,M,w,d,steps=84):
    core=np.where(p.mask>.00001)[0]
    assert np.array_equal(core,keep)
    use=np.where((p.mask[p.faces].max(1)>.005))[0]
    tri=p.faces[use]
    area=np.linalg.norm(np.cross(p.p[tri[:,1]]-p.p[tri[:,0]],p.p[tri[:,2]]-p.p[tri[:,0]]),axis=-1)
    ix=np.where(area>.036)[0]
    tri=tri[ix]
    point,lut=np.unique(tri,return_inverse=True)
    tri=lut.reshape(-1,3)
    ar=tensor(area[ix])
    mask=tensor(p.mask[point])
    ids=p.ix[point]
    idx=torch.as_tensor(tri.astype(np.int64),device=DEFAULT_DEVICE)
    i,j,k=idx.T
    base=Skin(a,ids)
    samples=[];normals=[];rotations=[]
    for j0 in range(0,len(M),200):
        ss=slice(j0,j0+200)
        q,n=base.evaluate(M[ss],w[ss])
        samples.append(q*1000.);normals.append(n)
        rotations.append(maps(a,M[ss],ids))
    R=torch.cat(rotations)
    Q=torch.cat(samples)
    N=torch.cat(normals)
    F=tensor(w[:,p.cols])
    # Whitening keeps low amplitude hinge keys from being overwhelmed by roll.
    t,u=torch.linalg.eigh(F.T@F/len(F))
    H=u@torch.diag((t.clamp_min(0.)+.0007).rsqrt())
    B=F@H
    pred=tensor(d[:,point])
    def vpos(x):
        y=(F@x.flatten(1)).view(len(F),len(point),3)
        return Q+mul3(R,y)
    T=unit(N[:,i]+N[:,j]+N[:,k])
    def metrics(q):
        tri=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
        count=tri.norm(dim=-1).clamp_min(.0001)
        dot=(tri*T).sum(2)
        return dot/ar,dot/count
    def active_set(current):
        with torch.no_grad():
            A,C=metrics(vpos(current))
            risk=(.248-A).relu()+.54*(.7-C).relu()
            loss=risk.max(1).values
            top=loss.topk(min(185,len(loss))).indices
            indiv=risk.topk(min(4,len(loss)),dim=0).indices.ravel()
            extra=torch.arange(0,len(F),max(1,len(F)//64),device=F.device)
            size=int((A<0.).sum().item())
            print('area',round(A.min().item(),4),'alignment',round(C.min().item(),3),
                  'flips',size,'weak samples',int((loss>.02).sum()),flush=True)
            return torch.unique(torch.cat([top,indiv,extra]))
    params=torch.nn.Parameter(torch.zeros(len(t),len(point),3,device=F.device))
    def correction():
        return (H@params.flatten(1)).view(params.shape)*mask[:,None]
    sel=active_set(pred)
    for _ in range(3):
        # Re-evaluate active constraints on all samples after each solve.
        g=B[sel]
        ref=vpos(pred)[sel]
        S=R[sel]
        K=T[sel]
        optim=torch.optim.LBFGS([params],lr=.84,max_iter=steps,line_search_fn='strong_wolfe',history_size=14,tolerance_change=1.e-7)
        def cost():
            optim.zero_grad(set_to_none=True)
            y=(g@params.flatten(1)).view(len(g),len(point),3)*mask[:,None]
            q=ref+mul3(S,y)
            cross=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
            dot=(cross*K).sum(-1)
            A=dot/ar;C=dot/cross.norm(dim=-1).clamp_min(.0001)
            energy=(5.*(.193-A).relu().square()+.45*(.55-C).relu().square()+.04*(.72-C).relu().square()).sum()
            energy+=.036*y.square().sum()+.34*params.square().sum()
            energy.backward()
            return energy
        optim.step(cost)
        sel=active_set(pred+correction().detach())
    result=d.copy()
    result[:,point]=to_np(pred+correction().detach())
    return result

