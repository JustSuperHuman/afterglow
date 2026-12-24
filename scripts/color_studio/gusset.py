"""Separate the two face sheets at the inseam when hip rolls combine.
Constraints are local. The wrist trajectories, feet and all neutral points are fixed.
"""
from elastic import *
from film_check import motions
from microdif import material
from scipy.spatial import cKDTree
from rig import control_names
from collections import Counter

def describe(a,p,M,w,L,opt,dest):
    surf=Surface(p.p,p.faces)
    skin=Skin(a,p.ix,normals=False)
    counts={}
    for n in range(0,len(w),70):
        rows=slice(n,n+70)
        q=1000.*to_np(skin.evaluate(M[rows],w[rows],False)[0])
        ix,pairs=scan(q,surf,np.arange(len(q)))
        for i in np.unique(ix):
            v=pairs[ix==i]
            d=np.linalg.norm(p.p[v[:,:2]].mean(1)-p.p[v[:,2:]].mean(1),axis=-1)
            v0=np.where(d<opt.bound)[0]
            if len(v0):
                counts[int(n+i)]=dict(count=int(len(v0)),extent=round(float(d.max()),1),
                    pos=p.p[v[v0[-1]]].mean(0).round(1).tolist(),key=L[n+i])
    near=[k for k,t in counts.items() if t['extent']<opt.bound]
    print(dest,len(near),'other',len(counts)-len(near),Counter(L[k].split('/')[0]for k in near),flush=True)
    print('worst',sorted([(counts[k]['count'],k,counts[k]['pos'])for k in near],reverse=True)[:4],flush=True)
    path=W/'metrics'/f'{a.who}-{dest}-inseam.json'
    path.write_text(json.dumps(counts))
    return near,counts

def solve(opt):
    torch.set_num_threads(4);set_num_threads(5)
    a,folder=start(opt.who,opt.src,opt.dest)
    m,w,l=bank(a,opt.cap)
    L,M,C=motions(a,['stage120'])
    count=len(m)
    M=a.canonical(np.concatenate([m,M]).astype(float),'Hips').astype('f')
    w=np.concatenate([w,C]);l=list(l)+list(L)
    p=Patch(a,'Pelvis','')
    p.id='Inseam'
    p.names+=control_names(a,'Waist','')
    p.cols=[a.names.index(k) for k in p.names]
    p.relax=['LeftUpLeg','RightUpLeg','Spine','Spine1','Spine2']
    if opt.seeds:
        points=np.reshape(opt.seeds,(-1,3))
    else:
        file=W/'metrics'/f'{opt.who}-{opt.contacts or opt.src}-{opt.cap}-Pelvis-depth1.json'
        contacts=json.loads(file.read_text()).values()
        points=np.reshape([e['points']for e in contacts if e['span']<opt.span and abs(e['points'][0][0])<70.],(-1,3))
    seed=np.unique(cKDTree(p.p).query(points)[1])
    keep=material(a,p,p.vertices[seed],opt.radius)
    print('material',len(seed),len(keep),p.n,len(p.cols),flush=True)
    opt.pose_weights=np.r_[np.ones(count),np.full(len(L),opt.guard)]
    old,counts=describe(a,p,M,w,l,opt,opt.dest+'-start')
    if len(old)>opt.limit:
        F=w[old][:,p.cols]
        risk=np.array([counts[k]['count']for k in old],float)**.36
        dist=np.ones(len(old))*1000.
        keys=[]
        for k in range(opt.limit):
            j=int(np.argmax(risk*dist))
            keys.append(old[j])
            dist=np.minimum(dist,((F-F[j])**2).sum(1))
            if dist.max()<.000001:break
    else:keys=old
    if keys:stage_patch(a,p,M,w,keys,opt,folder)
    new,_=describe(a,p,M,w,l,opt,opt.dest)
    print('remaining',len(new),'new',len(set(new)-set(old)),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src');p.add_argument('dest')
    p.add_argument('--who',choices=PAIR,default='ms-color')
    p.add_argument('--cap',default='pathTrialJ')
    p.add_argument('--contacts')
    p.add_argument('--seeds',type=float,nargs='+')
    for k,v in [('guard',34.),('stretch',32.),('bend',421.),('margin',.195),('bound',19.),('radius',25.),('span',17.5),('ridge',.0017),('tol',.0011),('maxshift',4.8)]:
        p.add_argument('--'+k,type=float,default=v)
    for k,v in [('limit',34),('rounds',8),('iters',267)]:p.add_argument('--'+k,type=int,default=v)
    with threadpool_limits(limits=1,user_api='blas'):solve(p.parse_args())

