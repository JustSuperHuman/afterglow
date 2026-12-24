"""Maintain a light palm contact on the waist during each split squat.
Use the moving torso surface to solve a small rigid palm rotation and reach
offset. Smooth around the entire cycle before the two-link arm solve.
"""
from studio import *
from cycle import segment,rotate_at,subtree,reach,cyclic_filter
from hands import inputs,articulate
from grasp import sets
from motion import helper_rotations
from scipy.spatial import cKDTree
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from clay import vertex_normals
from bend_view import ready
import time,torch,shutil,argparse

def skin(a,ids,data,rows):
    body=Skin(a,ids,device='cpu',normals=False)
    parts=[]
    for j in range(0,len(rows),12):
        ix=rows[j:j+12]
        q=body.evaluate(data['mat'][ix],data['w'][ix],False)[0]
        parts.append(to_np(q)*1000.)
    return np.concatenate(parts)

def refresh(a,data):
    data['mat']=helper_rotations(a,data['mat'],{k:v for k,v in a.profile.items() if k!='Thumb'})
    data['w']=np.array([a.weights(m)for m in data['mat']])

def relax(a,data):
    m=data['mat']
    for s in SIDES:
        v=inputs(a,m,s)
        v[:,4,0]=np.array([.036,.007,-.063])+.08*(v[:,4,0]-[.126,.011,-.135])
        v[:,4,1]=np.array([.016,.054,-.013])
        v[:,4,2]=np.array([-.011,.088,.024])
        # Relax the two distal knuckles. The index and middle finger lean
        # around the leading edge of the hip.
        v[:,:4,1:,2]*=.89
        articulate(a,m,s,v)
    refresh(a,data)

def fields(a,data,rows):
    x,y,z=a.p.T
    keep=(abs(x)<.29)&(y>a.hy-.328)&(y<a.hy+.353)&(a.first<a.offsets[4])
    ids=np.flatnonzero(keep)
    lut=np.full(len(a.p),-1);lut[ids]=np.arange(len(ids))
    f=lut[a.f[keep[a.f].all(1)]]
    clouds=skin(a,ids,data,rows)
    return [(cKDTree(v),v,vertex_normals(v,f))for v in clouds]

def signed(field,v,k=3):
    tree,q,N=field
    dist,idx=tree.query(v,k)
    local=q[idx];face=N[idx]
    weight=1./(dist+.95)**2
    weight/=weight.sum(1,keepdims=True)
    n=norm((face*weight[...,None]).sum(1))
    ref=(local*weight[...,None]).sum(1)
    gap=((v-ref)*n).sum(-1)
    # A point far outside a convex shoulder of the hip has a valid unsigned
    # separation even if its nearest triangle lies in a sharp cloth fold.
    gap=np.where((abs(gap)<dist[:,0]*.5)&(dist[:,0]>8.),dist[:,0],gap)
    return gap,n

def solve(field,v,classes,root,axis,opt):
    # Linearize the small motion at the current contact points and alternate
    # surface correspondences with a damped six-dimensional least-squares fit.
    center=v.mean(0)
    X=np.zeros(6)
    base=(v-center)
    for i in range(6):
        R=rotvec(X[3:]/99.)
        current=base@R.T+center+X[:3]
        dist,n=signed(field,current)
        active=np.where(dist<opt.gap+2.)[0]
        groups=[]
        for c in (0,1,2,3,4,5):
            region=np.flatnonzero(classes==c)
            groups.extend(region[np.argsort(dist[region])[:6]])
        prefer=np.array(groups)
        ref=dist[prefer]
        minimum=ref.min()
        J=np.c_[n,np.cross(current-(center+X[:3]),n)/99.]
        strength=np.array([.025,.087,.023,.071,.059,.064])
        target=np.zeros_like(X)
        def terms(y):
            d=y-X
            peak=(J[active]@d+dist[active]-opt.gap)
            contact=(J[prefer]@d+ref)
            # Avoid a hard positional lock at the base of the thumb.
            return np.r_[np.minimum(peak,0)*.93,
                (contact-3.1)*np.exp(-np.maximum(ref-10.-minimum,0.)/12.)*.069,
                (y-target)*strength,.86*np.maximum(abs(y)-[24.,12.,20.,15.,15.,15.],0.)]
        dest=least_squares(terms,X,max_nfev=12).x
        X=.24*X+.76*dest
    turn=rotvec(X[3:]/99.)
    shift=(turn-np.eye(3))@(root-center)+X[:3]
    return np.r_[shift,X[3:]/99.]

def apply(a,data,side,X):
    m=data['mat']
    root=segment(a,m,side+'Hand')
    R=rotvec(X[:,3:])
    rotate_at(m,subtree(a,side+'Hand'),R,root)
    error=reach(a,m,side,X[:,:3]*.001)
    assert np.max(np.linalg.norm(error,axis=1))<.0001

def press_pad(values,normals,n):
    # Find the smallest periodic palm translation that clears all active
    # points, with velocity, acceleration and jerk regularization. Filtering
    # individual collision responses can re-open them between the key poses.
    from scipy import sparse
    sys.path.insert(0,str(W/'tools'))
    import clarabel
    I=sparse.eye(n,format='csr')
    D=I-I[np.roll(np.arange(n),1)]
    A=D@D;J=D@A
    H=sparse.kron(I+19.*(D.T@D)+228.*(A.T@A)+2060.*(J.T@J),sparse.eye(3))
    H=sparse.triu(H).tocsc()
    size=sum(len(k)for k in values)
    if not size:return np.zeros((n+1,3))
    rows=np.repeat(np.arange(n),[len(k)for k in values])
    M=sparse.csr_matrix((np.vstack(normals).ravel(),(3*rows[:,None]+np.arange(3)).ravel(),3*np.arange(size+1)),shape=(size,n*3))
    b=np.concatenate(values)
    opt=clarabel.DefaultSettings();opt.verbose=False
    solver=clarabel.DefaultSolver(H,np.zeros(n*3),-M.tocsc(),-b,[clarabel.NonnegativeConeT(size)],opt)
    result=solver.solve()
    assert max(b-M@np.asarray(result.x))<.01,result.status
    shift=np.asarray(result.x).reshape(-1,3)
    return np.concatenate([shift,shift[:1]])

def seat(a,data,opt):
    rows=np.arange(len(data['mat'])-1)
    space=fields(a,data,rows)
    for it in range(3):
        done=True
        for s in SIDES:
            ids,c=sets(a,s)
            trials=skin(a,ids,data,rows)
            bounds=[];normals=[];low=[]
            for v,field in zip(trials,space):
                d,nrm=signed(field,v,k=5)
                low.append(d.min())
                floor=opt.stand-(.15 if it else 0.)
                active=np.where(d<floor+1.9)[0]
                if len(active)>36:active=active[np.argsort(d[active])[:36]]
                bounds.append(floor-d[active]);normals.append(nrm[active])
            print('seating',s,it,'mm',np.round(np.percentile(low,[0,10,50,90,100]),3),flush=True)
            if min(low)>opt.stand-.3:continue
            pad=press_pad(bounds,normals,len(rows))
            print('pad',np.round(np.linalg.norm(pad,axis=1).max(),3),'accel',np.round(np.linalg.norm(np.diff(pad,n=2,axis=0),axis=1).max(),3),flush=True)
            apply(a,data,s,np.c_[pad,np.zeros_like(pad)])
            done=False
        if done:break
        refresh(a,data)

def fit(a,data,opt):
    relax(a,data)
    m=data['mat'];n=len(m)
    rows=np.arange(0,n-1,opt.step)
    space=fields(a,data,rows)
    for s in SIDES:
        ids,c=sets(a,s)
        h=segment(a,m,s+'Hand')[rows]*1000.
        axis=m[rows,a.idx[s+'Hand'],:3,1]
        ix=np.arange(0,len(ids),opt.stride)
        trials=skin(a,ids[ix],data,rows)
        values=np.array([solve(field,v,c[ix],root,ray,opt) for field,v,root,ray in zip(space,trials,h,axis)])
        result=CubicSpline(np.r_[rows,n-1],np.concatenate((values,values[:1])),axis=0,bc_type='periodic')(np.arange(n))
        X=cyclic_filter(result,opt.sigma)
        print('palm',s,'travel mm',np.percentile(np.linalg.norm(X[:,:3],axis=1),[0,50,100]).round(2),'turn',np.rad2deg(np.linalg.norm(X[:,3:],axis=1)).max().round(2),flush=True)
        apply(a,data,s,X)
    refresh(a,data)
    if opt.precise:
        seat(a,data,opt)
        return data
    # Final contact check with unthinned palms. Correct residuals with a
    # broad outward adjustment, then solve the entire arm again.
    rows=np.arange(0,n-1,2)
    space=fields(a,data,rows)
    for s in SIDES:
        ids,c=sets(a,s)
        ix=np.arange(len(ids))
        trials=skin(a,ids[ix],data,rows)
        gap=[];normal=[]
        for v,field in zip(trials,space):
            d,normals=signed(field,v)
            first=d.argmin()
            gap.append(d[first])
            closest=d<=d.min()+1.65
            normal.append(norm(normals[closest].mean(0)))
        weights=np.asarray(gap)
        ray=norm(np.asarray(normal))
        raw=ray*(opt.stand-weights).clip(min=0.)[:,None]
        pad=CubicSpline(np.r_[rows,n-1],np.concatenate((raw,raw[:1])),axis=0,bc_type='periodic')(np.arange(n))
        pad=cyclic_filter(pad,2.1)
        apply(a,data,s,np.c_[pad,np.zeros_like(pad)])
        print('pre-polish distance',s,np.percentile(weights,[0,15,50,100]).round(2),
            'max adjustment',np.linalg.norm(pad,axis=1).max().round(2),flush=True)
    refresh(a,data)
    return data

def run(opt):
    for who in ([opt.who]if opt.who else PAIR):
        a=ready(who,opt.tag)
        src=W/'perform'/opt.base/who
        dst=W/'perform'/opt.dest/who
        assert src!=dst
        dst.mkdir(exist_ok=True,parents=True)
        for file in sorted(src.iterdir()):
            if file.name in ('lunge.npz','switch.npz'):
                t=time.monotonic()
                data=fit(a,dict(np.load(file)),opt)
                np.savez(dst/file.name,**data)
                print(who,file.stem,'elapsed',round(time.monotonic()-t,2),flush=True)
            elif file.suffix in ('.glb','.npz'):shutil.copyfile(file,dst/file.name)
        del a

if __name__=='__main__':
    torch.set_num_threads(4)
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('dest')
    p.add_argument('--base',default='tempo2')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--step',type=int,default=5)
    p.add_argument('--stride',type=int,default=12)
    p.add_argument('--gap',type=float,default=2.08)
    p.add_argument('--stand',type=float,default=1.79)
    p.add_argument('--sigma',type=float,default=2.07)
    p.add_argument('--precise',action='store_true')
    run(p.parse_args())
