"""Pose-space sculpture in the local moving frame of the knee and elbow.
All dimensions of the marks and offsets below are millimetres. No keyed animation.
"""
from studio import *
from domain import Patch
from mold import pose
from bend_view import ready
from section import project
from motion import helper_rotations,hinges
from rig import write
import torch,argparse,time

def G(*parts):
    return np.exp(-sum(v*v for v in parts)).astype('f')

def band(x,radius,edge):
    return step((radius-np.abs(x))/edge)

def vector(u,v,w):
    return np.stack(np.broadcast_arrays(u,v,w),axis=-1)

def average(p,q,iters):
    A=p.smooth_operator().astype('f')
    u=np.ascontiguousarray(q.transpose(1,0,2)).reshape(len(p.ix),-1)
    for i in range(iters):u=u+.71*(A@u-u)
    return u.reshape(len(p.ix),-1,3).transpose(1,0,2)

def gather(a,group):
    poses=[a.bind()]
    imp=[[1.]]
    axis=[5,16,26,35,41,45,48,53,57,60,65,70,74,77,80,85,90,95,100,105,110,115,119,123,127,130,135,140,145,150,155,158]
    poses.append(helper_rotations(a,hinges(a,axis),a.profile))
    imp.append([.93]*len(axis))
    primary=['squat','lunge','switch','deadlift'] if group=='Knee' else ['curl','wide','row','press','arnold']
    for slug in primary:
        with np.load(W/'perform'/'show120'/a.who/(slug+'.npz')) as clip:
            count=list(range(0,61,4 if slug in ['squat','curl','wide'] else 7))
            if 60 not in count:count.append(60)
            poses.append(clip['mat'][count])
            imp.append([1.37 if slug in ['squat','curl','row','wide'] else .84]*len(count))
    raw,labels=a.load_capture(False)
    # Incorporate oblique directions, twist and roll away from the studio poses.
    rows=raw[4::19]
    poses.append(helper_rotations(a,rows,a.profile));imp.append([.29]*len(rows))
    a.m=np.concatenate(poses)
    a.set_weights()
    return np.concatenate(imp).astype('f')

def geometric_normals(q,faces):
    i,j,k=[torch.as_tensor(h,dtype=torch.long) for h in faces.T]
    n=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
    result=torch.zeros_like(q)
    for r in (i,j,k):result.index_add_(1,r,n)
    return unit(result)

def sculpt(a,p,wt,opt):
    t=time.monotonic()
    R,q=pose(a,p.vertices)
    q*=1000
    b,T,degree=project(a,p,a.m)
    T=T.astype('f')
    local=(q.numpy()-b.astype('f')[:,None])@T
    gn=geometric_normals(q,p.faces).numpy()@T
    smooth_normal=norm(average(p,gn,5))
    rel=(p.p-1000*a.head(p.bones[2])).astype('f')
    x,y,z=rel.T
    side=1 if p.side=='Left' else -1
    knee=p.group=='Knee'
    rest=vector(x*side,y,z) if knee else vector(-y,-x*side,-z)
    angle=degree.astype('f')[:,None]
    # Curvature residual relative to the lower frequencies of each posed mesh.
    # Dampen high frequencies without erasing the long planes of muscle.
    lo=average(p,local,8)
    mid=average(p,lo,14)
    high=(lo-local)-.48*(mid-lo)
    male=a.who==PAIR[0]
    from anatomy_marks import kneecap,olecranon
    fn=kneecap if knee else olecranon
    dv=fn(rest,local,smooth_normal,high,angle,male,opt)
    dv*=p.mask.astype('f')[None,:,None]
    # Map the carved result to the original controls. Never change the skeleton
    # or add a time-dependent correction.
    Rt=R.transpose(-1,-2)
    inverse=torch.linalg.inv(Rt@R+.0035*torch.eye(3))@Rt
    vec=tensor(dv@T.transpose(0,2,1),'cpu')
    goal=mul3(inverse,vec).numpy()
    goal=.78*goal+.22*average(p,goal,2)
    F=np.asarray(a.coefs[:,p.cols],dtype='f')
    reg=np.array([.071 if n.startswith('Response') else .003 for n in p.names],dtype='f')
    left=F.T*wt[None]
    S=np.linalg.solve(left@F+np.diag(reg),left)
    def fit(data):
        base=data[0]
        fields=(S@(data-base[None]).reshape(len(F),-1)).reshape(len(p.cols),p.n,3)
        return base,fields
    base,du=fit(goal)
    # Areas between contact patches should be stable under reuse of these keys.
    moved=q+mul3(R,tensor(base+(F@du.reshape(len(du),-1)).reshape(len(q),p.n,3),'cpu'))
    n0=unit(mul3(inverse,tensor(gn@T.transpose(0,2,1),'cpu')))
    n1=unit(mul3(inverse,geometric_normals(moved,p.faces)))
    baseN,dn=fit((n1-n0).numpy())
    shift=(moved-q).norm(dim=-1).numpy()
    residual=(moved-q-vec).norm(dim=-1).numpy()
    check=np.any(shift>.3,axis=0)
    print(a.who,p.id,'n',p.n,'moved',sum(check),'rest max',round(float(np.linalg.norm(base,axis=-1).max()),2),
        'posed max',round(float(shift.max()),2),'fit p96',round(float(np.percentile(residual[:,check],96)),3),
        'time',round(time.monotonic()-t,1),flush=True)
    folder=W/'work'/opt.dest/a.who
    folder.mkdir(parents=True,exist_ok=True)
    assert not (W/opt.dest/(a.who+'.glb')).exists()
    np.savez(folder/(p.id+'.npz'),ix=p.ix,names=p.names,p=du*.001,n=dn,baseP=base*.001,baseN=baseN)
    (folder/'base.txt').write_text(opt.src)

def run(opt):
    for who in ([opt.who] if opt.who else PAIR):
        a=Model(who,opt.src)
        for group in opt.groups:
            weights=gather(a,group)
            for side in ([opt.side]if opt.side else SIDES):
                p=Patch(a,group,side)
                sculpt(a,p,weights,opt)
        del a
        if opt.export:
            a=ready(who,opt.dest)
            write(a,opt.dest)
            del a

if __name__=='__main__':
    torch.set_num_threads(6)
    p=argparse.ArgumentParser()
    p.add_argument('dest')
    p.add_argument('--src',default='master')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--side',choices=SIDES)
    p.add_argument('--groups',nargs='+',default=['Knee','Elbow'])
    p.add_argument('--export',action='store_true')
    p.add_argument('--depth',default=1.,type=float)
    p.add_argument('--contact',default=1.,type=float)
    p.add_argument('--plane',default=1.,type=float)
    p.add_argument('--fair',default=1.,type=float)
    run(p.parse_args())
