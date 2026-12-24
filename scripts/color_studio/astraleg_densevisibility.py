"""Geometric visibility of stressed elements, using the actual posed foot.

Cast surface-to-view rays against the same-side foot, nail inserts and calf.
Other limbs, clothing and equipment are deliberately absent, so any of
those occluders can only reduce visibility at the camera angles tested.
"""
from astraleg_denseguard import *
from collision import refit
from numba import njit,prange
from studio import position


def views():
    axes=[]
    for elev in (-65.,-35.,-10.,12.,35.,65.):
        e=np.deg2rad(elev)
        for b in np.arange(16)*np.pi/8:
            axes.append((np.cos(e)*np.sin(b),np.sin(e),np.cos(e)*np.cos(b)))
    return np.array([*axes,(0.,1.,0.),(0.,-1.,0.)])


@njit(inline='always')
def blocked(v,tri,boxes,nodes,origin,ray,inv):
    ptr=0
    while ptr<len(nodes):
        near=.0025
        far=2500.
        for k in range(3):
            s=(boxes[ptr,k]-origin[k])*inv[k]
            e=(boxes[ptr,k+3]-origin[k])*inv[k]
            near=max(near,min(s,e))
            far=min(far,max(s,e))
        if near>far:
            ptr=nodes[ptr,1]
            continue
        start=nodes[ptr,2]
        for r in range(start,start+nodes[ptr,3]):
            a,b,c=tri[r,0],tri[r,1],tri[r,2]
            ux=v[b,0]-v[a,0];uy=v[b,1]-v[a,1];uz=v[b,2]-v[a,2]
            vx=v[c,0]-v[a,0];vy=v[c,1]-v[a,1];vz=v[c,2]-v[a,2]
            px=ray[1]*vz-ray[2]*vy
            py=ray[2]*vx-ray[0]*vz
            pz=ray[0]*vy-ray[1]*vx
            den=ux*px+uy*py+uz*pz
            if abs(den)<1.e-12:continue
            tx=origin[0]-v[a,0];ty=origin[1]-v[a,1];tz=origin[2]-v[a,2]
            u=(tx*px+ty*py+tz*pz)/den
            if u<-.0000002 or u>1.0000002:continue
            qx=ty*uz-tz*uy;qy=tz*ux-tx*uz;qz=tx*uy-ty*ux
            w=(ray[0]*qx+ray[1]*qy+ray[2]*qz)/den
            if w<-.0000002 or u+w>1.0000002:continue
            distance=(vx*qx+vy*qy+vz*qz)/den
            if distance>.0025:return True
        ptr+=1
    return False


@njit(parallel=True)
def visible(v,tri,boxes,nodes,samples,dirs):
    inv=1./(dirs+1.e-15)
    exposure=np.zeros((len(samples),len(dirs)),np.uint8)
    for i in prange(len(samples)):
        for j in range(len(dirs)):
            n=0
            for k in range(samples.shape[1]):
                if not blocked(v,tri,boxes,nodes,samples[i,k],dirs[j],inv[j]):n+=1
            exposure[i,j]=n
    return exposure


def setup(a,side):
    sgn=1 if side=='Left'else -1
    valid=(a.first>=a.offsets[1])&(a.first<a.offsets[5])&(a.p[:,0]*sgn>0.)&(a.p[:,1]<.332)
    ids=np.flatnonzero(valid)
    lut,f=graph(a,ids)
    return ids,lut,f


def local(a,m,x,n,side):
    j=a.idx[side+'Foot']
    foot=position(m[:,j],a.jp[j])
    rot=m[:,j,:3,:3]
    return (x-foot[:,None])@rot*1000.,n@rot


def observe(q,n,surface,dirs,e,f,rest,area):
    u,v=e.T
    edge=q[v]-q[u]
    ratio=np.linalg.norm(edge,axis=1)/rest
    flag=(ratio<.35)|(ratio>2.)
    i,j,k=f.T
    cross=np.cross(q[j]-q[i],q[k]-q[i])
    size=np.linalg.norm(cross,axis=1)
    signed=(cross*norm(n[i]+n[j]+n[k])).sum(-1)
    reverse=signed<0.
    collapse=size/area<.1
    face=reverse|collapse
    if not (flag.any()or face.any()):return
    kind=np.r_[np.where(ratio[flag]<.35,0,3),np.where(reverse[face],1,2)]
    idx=np.vstack([np.c_[e[flag],e[flag,1]],f[face]])
    l,r,t=idx.T
    metric=np.r_[ratio[flag],(size/area)[face]]
    amount=np.r_[np.linalg.norm(edge[flag],axis=1),.5*size[face]]
    unit_edge=norm(edge[flag])
    unit_face=norm(cross[face])
    plan=np.vstack([np.sqrt(np.clip(1.-(unit_edge@dirs.T)**2,0.,1.)),abs(unit_face@dirs.T)])
    projected=plan*amount[:,None]
    p=q[idx]
    frac=np.array([.2,.4,.6,.8])
    edge_samples=q[e[flag,0],None]*(1.-frac[None,:,None])+q[e[flag,1],None]*frac[None,:,None]
    vert=q[f[face]]
    center=vert.mean(1,keepdims=True)
    face_samples=np.concatenate([center,.60*vert+.40*center],1)
    samples=np.concatenate([edge_samples,face_samples])
    boxes=refit(q,surface.f,surface.nodes)
    count=visible(q,surface.f,boxes,surface.nodes,samples,dirs)
    visibility=np.where((plan>=.09)&(count>=1),projected*count*.25,0.)
    face_reverse=np.r_[np.zeros(flag.sum(),bool),reverse[face]]
    face_collapse=np.r_[np.zeros(flag.sum(),bool),collapse[face]]
    return dict(kind=kind,iv=idx,amount=amount,metric=metric,visibility=visibility.astype('f'),
        spatial=amount,projected=projected.astype('f'),count=count,
        reverse=face_reverse,collapse=face_collapse,
        signed=np.r_[np.ones(flag.sum()),(signed/size.clip(1.e-8))[face]])


def run(a,r,t,side,opt):
    start=time.monotonic()
    group='Foot'
    d=inspect(a,side,group,opt.tag)
    rows,old,maxmm,where=(np.array(opt.only),None,None,None) if opt.only else stress(a,r,t,side,group,d,92)
    if opt.more:rows=np.union1d(rows,opt.more)
    if not opt.original:
        for part in ('Foot','Knee'):
            file=saved(opt.tag,a,side,part)
            if file.exists():apply_patch(a,file)
        if opt.add:
            for p in folder(opt.add,a.who).glob('*.npz'):apply_patch(a,p)
    ids,lut,faces=setup(a,side)
    full=Surface(a.p[ids],faces)
    use=Live(a,ids,True)
    core,e,f,length,area=sparse_net(a,d['ix'])
    e=lut[core[e]]
    f=lut[core[f]]
    assert min(e.min(),f.min())>=0
    dirs=views()
    gathered=[]
    for j in range(0,len(rows),22):
        b=rows[j:j+22]
        m,w=motion(a,r,b)
        pos,n=local(a,m,*use.pose(m,w),side)
        for z,k in enumerate(b):
            report=observe(np.ascontiguousarray(pos[z]),n[z],full,dirs,e,f,length,area)
            if not report:continue
            report['rows']=np.full(len(report['kind']),k,int)
            gathered.append(report)
    result={k:np.concatenate([x[k]for x in gathered])for k in gathered[0]}
    result['ids']=ids
    result['dirs']=dirs
    result['poses']=rows
    result['bind']=1000.*a.p[ids]
    result['rawIndex']=a.first[ids]
    out=folder(opt.out,a.who)
    np.savez_compressed(out/f'legAstraDense{side}Visibility.npz',**result)
    print(a.who,side,len(rows),'poses',round(time.monotonic()-start,1),'s')
    info={}
    for name,sel in [('short',result['kind']==0),('reverse',result['reverse']),
                     ('collapse',result['collapse']),('stretch',result['kind']==3)]:
        if not sel.any():
            info[name]=dict(flags=0)
            continue
        size=result['amount'][sel]
        visible=result['visibility'][sel].max(1)
        idx=np.argsort(-visible)
        frames=result['rows'][sel]
        strongest=np.unique(frames[idx],return_index=True)[1]
        best=idx[np.sort(strongest)[:8]]
        info[name]=dict(flags=len(size),frames=len(np.unique(frames)),hidden=int((visible==0.).sum()),
            subUnit=int((size<1.).sum()),peak=float(size.max()),peakVisible=float(visible.max()),
            visibleOverUnit=int((visible>=1.).sum()),examples=frames[best].tolist())
        print(name,info[name],flush=True)
    (out/f'legAstraDense{side}Visibility.json').write_text(json.dumps(info,indent=2))


if __name__=='__main__':
    parser=parse()
    parser.add_argument('--tag',default='Final')
    parser.add_argument('--out',default='Visible')
    parser.add_argument('--original',action='store_true')
    parser.add_argument('--more',nargs='+',type=int)
    parser.add_argument('--only',nargs='+',type=int)
    parser.add_argument('--add')
    opt=parser.parse_args()
    for who in opt.who:
        a,r=asset(who)
        t=table(who)
        for side in opt.side:run(a,r,t,side,opt)
        del a,r,t
        gc.collect()
