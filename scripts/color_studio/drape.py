"""Wrap rigid links around the actual moving upper body, maintaining authored lengths."""
from chain import *
from color_finish import put
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from scipy import sparse
from numba import njit
import copy,os

def sw(n):
    t=np.clip(n,0,1)
    return t*t*(3.-2*t)

def shortest(a,b):
    u=norm(a);v=norm(b)
    c=np.cross(u,v)
    angle=np.arctan2(np.linalg.norm(c,axis=-1),(u*v).sum(-1))
    return rotvec(c*(angle/np.maximum(1.e-12,np.linalg.norm(c,axis=-1)))[...,None])

def connector():
    # Polished oval bail welded to the jump tab. Match the warm gold
    # alloy of the charm. Use real cross-sections even in profile.
    top=np.array([-2.26,1373.55,160.38])
    bottom=np.array([-5.6,1365.12,168.35])
    mid=(top+bottom)*.5
    ax=(top-bottom)*.5
    tangent=norm(np.cross(ax,np.array([1.,.04,.13])))
    radial=norm(np.cross(tangent,ax))
    w=radial*3.16
    num,height=48,16
    s=np.linspace(0.,2.*np.pi,num,endpoint=False)
    t=np.linspace(0.,2.*np.pi,height,endpoint=False)
    rings=mid+np.cos(s)[:,None]*ax+np.sin(s)[:,None]*w
    bend=norm(np.cos(s)[:,None]*ax/np.sum(ax*ax)+np.sin(s)[:,None]*w/np.sum(w*w))
    normal=bend[:,None,:]*np.cos(t)[None,:,None]+tangent*np.sin(t)[:,None]
    vertices=rings[:,None]+1.14*normal
    i=np.arange(num*height).reshape(num,height)
    j=np.roll(i,-1,axis=0);k=np.roll(j,-1,axis=1);l=np.roll(i,-1,axis=1)
    tris=np.stack((np.stack((i,j,k),2),np.stack((k,l,i),2))).reshape(-1,3)
    vertices=vertices.reshape(-1,3);normal=normal.reshape(-1,3)
    x,y,z=vertices[tris[1]]
    if normal[tris[1,0]]@np.cross(y-x,z-x)<0:tris=tris[:,::-1]
    return vertices,normal,tris

# The last joint is at the bail. It follows the terminal two links.
lhs=np.r_[np.arange(41),0,0,41]
rhs=np.r_[np.arange(1,42),41,42,42]
stepmap=(np.eye(43)[rhs]-np.eye(43)[lhs])
# Endpoints of the V are adjacent crosswise rather than tangent along the strand.
def directions(p):
    return p[:,np.r_[np.arange(1,42),41]]-p[:,np.r_[0,np.arange(41)]]

def rotations(bind,positions,charm):
    return np.concatenate([shortest(directions(bind[None]),directions(positions)),charm[:,None]],1)

def sample_bank(bind,points):
    dense=[]
    for i,(link,base) in enumerate(zip(points,bind)):
        pt=link-base
        # Sample evenly through each link, including the extremes of
        # both the outside curve and the side facing the skin.
        if i<42:
            ind=np.unique(np.r_[np.arange(0,len(pt),5),np.argmax(pt,axis=0),np.argmin(pt,axis=0)])
        else:
            ind=np.unique(np.r_[np.arange(0,len(pt),6),np.argmax(pt,axis=0),np.argmin(pt,axis=0)])
        dense.append(pt[ind])
    return dense

def contact(q,surf,points,p,R):
    starts=np.cumsum([0]+[len(v)for v in points])
    result=[]
    # Gather the minimum of every part in every frame for the active plane.
    for t in range(0,len(q),10):
        sel=slice(t,t+10)
        pos=p[sel] if len(p)>1 else p
        rot=R[sel] if len(R)>1 else R
        pts=np.concatenate([x@rot[:,i].swapaxes(-1,-2)+pos[:,i,None] for i,x in enumerate(points)],axis=1)
        if len(pts)!=len(q[sel]):pts=np.broadcast_to(pts,(len(q[sel]),*pts.shape[1:]))
        data=evaluate(q[sel],surf.f,surf.nodes,np.ascontiguousarray(pts))
        rows=np.arange(len(data))
        result.append(np.stack([data[rows,np.argmin(data[:,lo:hi,0],1)+lo]for lo,hi in zip(starts[:-1],starts[1:])],1))
    return np.concatenate(result,0)

def measure(p):
    return np.linalg.norm(p[...,rhs,:]-p[...,lhs,:],axis=-1)

def spatial(bind,p,target,weights,cm,slack,dynamic,edge_weight):
    # Gauss-Newton step. All shape terms and length constraints couple the
    # adjoining links. Edge lengths are expressed in mm and never stretched
    # independently along camera axes.
    n=len(p)
    d=p-bind
    r=measure(bind)
    c=measure(p)
    U=(p[:,rhs]-p[:,lhs])/np.maximum(c,1.e-9)[...,None]
    L=(U*(bind[rhs]-bind[lhs])).sum(-1)
    shape=stepmap.T*1.
    weight=np.full(len(shape.T),3.5 if dynamic else 7.)
    weight[41:]=[115.,58.,58.]
    a=(shape*weight)@shape.T+np.diag(weights)
    dd=np.diff(np.eye(43)[:42],n=2,axis=0)
    a+=dd.T@dd*1.75
    H=np.broadcast_to(np.kron(a,np.eye(3)),(n,129,129)).copy()
    g=((target-bind)*weights[:,None]).reshape(n,129).copy()
    A=(stepmap[None,:,:,None]*U[:,:,None,:]).reshape(n,-1,129)
    size=np.full(len(rhs),float(edge_weight))
    size[-3:]=[edge_weight*.81,edge_weight*.72,edge_weight*.72]
    H+=(A.transpose(0,2,1)*size)@A
    g+=((A.transpose(0,2,1)*size)@(r-L)[...,None])[...,0]
    # Each closest point supplies its local tangent plane as a one-sided
    # constraint. Cull very distant planes and avoid curvature flattening.
    nrm=cm[:,:,1:]
    margin=slack-cm[:,:,0]
    h=margin+(nrm*d).sum(-1)
    w=720.*sw((margin+1.)/1.1)
    a=nrm[...,None]@nrm[...,None,:]*w[:,:,None,None]
    b=nrm*(w*h)[:,:,None]
    if n==1:a=a.sum(0,keepdims=True);b=b.sum(0,keepdims=True)
    M=H.reshape(n,43,3,43,3);ind=np.arange(43)
    M[:,ind,:,ind,:]+=a.transpose(1,0,2,3)
    g+=b.reshape(n,129)
    x=np.linalg.solve(H,g[:,:,None])[:,:,0].reshape(n,-1,3)
    return bind+x
def install(g,a,ids,bind,pos,R,tag):
    h=g.gltf
    skin=h['skins'][0]
    val=skin['inverseBindMatrices']
    inv=g.accessor(val).reshape(-1,4,4).transpose(0,2,1).copy()
    for i,j in enumerate(ids):
        joint=h['nodes'][skin['joints'][j]]
        assert 'matrix' not in joint
        parent=a.parents[j]
        v=pos[i]*.001
        z=inv[parent,:3,:3]@v+inv[parent,:3,3]
        joint['translation']=z.tolist()
        inv[j,:3,3]=-inv[j,:3,:3]@v
    desc=copy.deepcopy(h['accessors'][val])
    desc['bufferView']=g.add_view(np.ascontiguousarray(inv.transpose(0,2,1),dtype='<f4').tobytes())
    desc.pop('byteOffset',None)
    h['accessors'].append(desc)
    skin['inverseBindMatrices']=len(h['accessors'])-1
    for mesh in h['meshes']:
        for pr in mesh['primitives']:
            if pr['material']not in [6,14]:continue
            attrs=pr['attributes']
            vertices=g.accessor(attrs['POSITION'])
            normals=g.accessor(attrs['NORMAL'])
            j=g.accessor(attrs['JOINTS_0'])
            w=g.accessor(attrs['WEIGHTS_0'])
            if pr['material']==14:
                pts,n,tris=connector()
                f=g.accessor(pr['indices']).reshape(-1)
                pr['indices']=put(g,np.r_[f,tris.reshape(-1)+len(vertices)],5123)
                vertices=np.vstack([vertices,pts*.001])
                normals=np.vstack([normals,n])
                newj=np.repeat(j[:1],len(pts),axis=0)
                j=np.vstack([j,newj])
                w=np.vstack([w,np.repeat(w[:1],len(pts),axis=0)])
                coords=g.accessor(attrs['TEXCOORD_0'])
                attrs['TEXCOORD_0']=put(g,np.vstack([coords,np.tile(np.array([.5,.5]),(len(pts),1))]))
                attrs['JOINTS_0']=put(g,j,h['accessors'][attrs['JOINTS_0']]['componentType'])
                attrs['WEIGHTS_0']=put(g,w)
                assert 'TANGENT' not in attrs
            for i,k in enumerate(ids):
                m=j[:,0]==k
                vertices[m]=((vertices[m]*1000.-bind[i])@R[i].T+pos[i])*.001
                normals[m]=normals[m]@R[i].T
            attrs['POSITION']=put(g,vertices,bounds=True)
            attrs['NORMAL']=put(g,normals)
    dst=W/tag/(a.who+'.glb')
    dst.parent.mkdir(exist_ok=True)
    assert not dst.exists()
    print('new rig',g.save(dst),'bytes',flush=True)
    test=Model(a.who,tag,weld=False)
    print('joint drift',np.abs(test.jp[ids]*1.e3-pos).max(),flush=True)
    assert np.abs(test.jp[ids]*1.e3-pos).max()<.002

def static(opt):
    a=ready(PAIR[0],opt.tag)
    ids,points=get_links(a)
    bind=a.jp[ids]*1000.
    bind[-1]=[-2.98,1371.7,161.5]
    pts,n,tris=connector()
    points[-1]=np.vstack([points[-1],pts])
    sample=sample_bank(bind,points)
    ix,surf=coordinates(a)
    v=Skin(a,ix,normals=False,device='cpu')
    test=[a.p[ix][None]*1000.]
    # Base, hanging and elevated shoulders, compressed and bent forward.
    for slug in ['curl','press','row','squat','lunge','switch']:
        c=np.load(W/'perform'/opt.cap/a.who/(slug+'.npz'))
        test.append(local(a,v,c['mat'][::60],c['w'][::60]))
    q=np.ascontiguousarray(np.concatenate(test,0).astype(float))
    p=bind[None].copy()
    weights=np.full(43,.83)
    weights[12:30]=1.4
    neutral=np.eye(3)[None]
    # Bring the principal axis of each link along the tight turns at
    # the sides of the neck. Keep the existing roll of the gold wire.
    axis=np.array([np.linalg.eigh(np.cov(v.T))[1][:,-1]for v in points[:-1]])
    tangent=directions(bind[None])[0]
    axis*=np.sign((axis*tangent).sum(1))[:,None]
    align=Rotation.from_matrix(shortest(axis,tangent)).as_rotvec()
    factor=np.zeros(42)
    factor[10:16]=[.07,.34,.56,.69,.30,.18]
    factor[26:32]=[.16,.34,.46,.54,.41,.15]
    bend=np.concatenate([rotvec(align*factor[:,None]),neutral],0)
    margin=np.full(43,.55)
    margin[-1]=1.37
    margin[8:34]=.82
    for k in range(opt.steps):
        R=rotations(bind,p,neutral)@bend
        cm=contact(q,surf,sample if k<opt.steps-5 else [pt-b for pt,b in zip(points,bind)],p,R)
        if k>=7:margin=np.clip(margin+.45*np.clip(.24-cm[:,:,0].min(0),0,.44),.48,4.7)
        z=spatial(bind,p,bind[None],weights,cm,margin,False,opt.stiff)
        alpha=.69 if k<8 else .29
        p=p+(z-p)*alpha
        print('iter',k,'worst',cm[:,:,0].min().round(2),'median',np.median(cm[:,:,0]).round(2),'charm',cm[:,-1,0].min().round(2),'motion',np.linalg.norm(p-bind,axis=2).max().round(2),'stretch',np.abs(measure(p)-measure(bind)).max().round(3),flush=True)
    R=rotations(bind,p,neutral)@bend
    cm=contact(q,surf,[pt-b for pt,b in zip(points,bind)],p,R)
    print('final',cm[:,:,0].min(0).round(2),'gap',np.abs(measure(p)-measure(bind)).max().round(3),flush=True)
    if opt.dest:install(a.g,a,ids,bind,p[0],R[0],opt.dest)

if __name__=='__main__':
    set_num_threads(10);torch.set_num_threads(4)
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('cap')
    p.add_argument('--dest')
    p.add_argument('--steps',type=int,default=19)
    p.add_argument('--stiff',type=float,default=412.)
    static(p.parse_args())
