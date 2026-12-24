"""Submillimetre fairing of short, inverted triangles in a welded bend.
Evaluate only the faces in a geodesic neighbourhood of detected collisions.
"""
from studio import *
from domain import Patch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from motion import helper_rotations,hinges
from collision import Surface
from mold import pose
from rig import write
import torch,argparse

def active(a,p,labels):
    raw,names=a.load_capture(True)
    use=np.array([int(i.split('/')[-1]) for i in labels if i.startswith('test/holdout/')],dtype=int)
    rows=[]
    if len(use):rows.extend(helper_rotations(a,raw[use],a.profile))
    for label in labels:
        if label.startswith('test/hinge/'):
            rows.extend(helper_rotations(a,hinges(a,[int(label.split('/')[-1])]),a.profile))
        elif not label.startswith('test/'):
            cap,move,i=label.split('/')
            with np.load(W/'perform'/cap/a.who/(move+'.npz')) as clip:rows.append(clip['mat'][int(i)])
    return np.array(rows)

def smooth(a,p,source,under,opts):
    if not len(source):return
    a.m=source
    a.set_weights()
    _,q=pose(a,p.vertices)
    surf=Surface(p.p,p.faces)
    nearby=[]
    for v in to_np(q):
        e,f=surf.pairs(v)
        if not len(e):continue
        vf=np.c_[e,f]
        xyz=p.p[vf]
        d=np.linalg.norm(xyz.max(1)-xyz.min(1),axis=-1)
        nearby.extend(vf[(d<under)&(p.mask[vf].min(1)>.62)].ravel())
    if not nearby:
        print('clear',flush=True)
        return
    l,r=p.edges.T
    A=csr_matrix((p.rest,(l,r)),shape=(p.n,p.n))
    dist=dijkstra(A+A.T,indices=np.unique(nearby),min_only=True,limit=opts.radius+1)
    level=step((opts.radius-dist)/(opts.radius*.88))
    ix=level>0
    for _ in range(2):ix[np.unique(p.edges[ix[p.edges].any(1)])]=True
    local=np.flatnonzero(ix)
    lut=np.full(p.n,-1);lut[local]=np.arange(len(local))
    edges=lut[p.edges[ix[p.edges].all(1)]]
    faces=lut[p.faces[ix[p.faces].all(1)]]
    ids=p.ix[local]
    print('Region',a.who,p.id,len(nearby)//5,len(np.unique(nearby)),len(local),flush=True)
    # Pin the two outer rings. Fitted target normals stay continuous on the inner patch.
    raw,_=a.load_capture(False)
    allm=helper_rotations(a,np.concatenate((raw[::9],hinges(a,list(range(3,159,3))))),a.profile)
    extra=source[np.linspace(0,len(source)-1,min(len(source),80)).astype(int)]
    a.m=np.concatenate((extra,allm))
    a.set_weights()
    rot,q=pose(a,p.vertices[local]);q=q*1000.
    P=tensor(p.p[local],'cpu')
    level=tensor(level[local],'cpu')
    F=tensor(a.coefs[:,p.cols],'cpu')
    k=F.shape[-1]
    weights=torch.ones(len(q))
    weights[:len(extra)]=np.clip(152./len(extra),2.,9.)
    gram=F.T@(F*weights[:,None])
    val,vec=torch.linalg.eigh(gram)
    inverse=(vec*torch.rsqrt(val.clamp_min(0)+.75)[None,:])@vec.T
    if len(local)>1800:raise ValueError('Use a smaller mask or a regional full solve')
    target=torch.zeros(k,len(local)*3,requires_grad=True)
    M=tensor(np.eye(len(local))-p.smooth_operator()[local][:,local].toarray(),'cpu')
    def lap(x):return torch.matmul(M,x)
    i,j,h=faces.T
    l,r=edges.T
    def cross(x):
        return torch.linalg.cross(x[...,j,:]-x[...,i,:],x[...,h,:]-x[...,i,:])
    def lengths(x):return (x[...,l,:]-x[...,r,:]).norm(dim=-1)
    length=lengths(P).clamp_min(.15)
    nrm=cross(P)
    ar=nrm.norm(dim=-1).clamp_min(.12)
    nn=unit(mul3(rot,unit(tensor(p.ref[local],'cpu'))))
    base=unit(nn[:,i]+nn[:,j]+nn[:,h])
    normalfit=mul3(rot,lap(P))
    weight=level[None,:,None]*weights[:,None,None]
    def delta():return (inverse@target).view(k,-1,3)*level[None,:,None]
    def prediction(d):
        return q+mul3(rot,(F@d.view(k,-1)).view(len(q),-1,3))
    opt=torch.optim.LBFGS([target],max_iter=opts.iter,history_size=15,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(set_to_none=True)
        d=delta();v=prediction(d)
        A=cross(v)
        ratio=lengths(v)/length
        signed=(base*A).sum(-1)/ar
        error=2.94*(.36-signed).relu().square()+.67*(.48-A.norm(dim=-1)/ar).relu().square()
        total=(error*weights[:,None]).sum()
        total+=((.32*(.64-ratio).relu().square()+.21*(ratio-1.41).relu().square())*weights[:,None]).sum()
        total+=.37*((lap(v)-normalfit).square()*weight).sum()
        total+=.026*(v-q).square().sum()+.019*d.square().sum()+.026*lap(d).square().sum()
        total.backward()
        return total
    opt.step(closure)
    d=delta().detach()
    v=prediction(d)
    print('surface max mm',float((v-q).norm(dim=-1).max()),'peak channel',float(d.norm(dim=-1).max()),flush=True)
    def normals(v):
        N=cross(v);o=torch.zeros_like(v)
        for ix in [i,j,h]:o.index_add_(1,torch.as_tensor(ix),N)
        return unit(mul3(inv,unit(o)))
    tr=rot.transpose(-1,-2)
    inv=torch.linalg.inv(tr@rot+torch.eye(3)*.012)@tr
    dn=normals(v)-normals(q)
    left=torch.linalg.solve(gram+torch.eye(k)*.24,F.T*weights[None])
    normal=(left@dn.view(len(v),-1)).view(k,-1,3)
    for kind,value in [('POSITION',d*.001),('NORMAL',normal)]:
        a.morphs(kind)[np.ix_(p.cols,ids)]+=to_np(value)
    return ids,d,normal

def run(opts):
    a=Model(opts.who,opts.src)
    report=json.loads((W/'metrics'/f'{opts.who}-{opts.src}-film-Elbow.json').read_text())
    folder=W/'work'/opts.dest/a.who
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'base.txt').write_text(opts.src)
    for group in opts.groups:
        for side in ([opts.side] if opts.side else SIDES):
            p=Patch(a,group,side)
            labels=report[p.id]['hits']
            src=active(a,p,labels)
            if not len(src):continue
            orig=[a.morphs(kind)[np.ix_(p.cols,p.ix)].copy()for kind in ['POSITION','NORMAL']]
            for j in range(opts.rounds):
                result=smooth(a,p,src,opts.size,opts)
                if result is None:break
            dp,dn=[a.morphs(kind)[np.ix_(p.cols,p.ix)]-old for kind,old in zip(['POSITION','NORMAL'],orig)]
            np.savez(folder/(p.id+'.npz'),ix=p.ix,names=p.names,p=dp,n=dn)
    write(a,opts.dest)

if __name__=='__main__':
    torch.set_num_threads(4)
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('dest')
    p.add_argument('who',choices=PAIR)
    p.add_argument('--groups',nargs='+',default=['Knee'])
    p.add_argument('--side',choices=SIDES)
    p.add_argument('--rounds',type=int,default=2)
    p.add_argument('--iter',type=int,default=70)
    p.add_argument('--size',type=float,default=26.)
    p.add_argument('--radius',type=float,default=21.)
    run(p.parse_args())
