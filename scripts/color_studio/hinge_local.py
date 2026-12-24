"""Solve the coupled local deformation in a bounded material neighbourhood."""
from critical import *
from rig import control_names
from microdif import material
from smooth_light import solve as shade
from types import SimpleNamespace

def study(a,p,M,w,labels,opt):
    S=region_values(p)
    l,r,i,j,k,L,A,em,fm=S
    region=(fm>.001)&(A>opt.area*.75)
    site=(em>.001)&(L>opt.length*.6)
    surface=Surface(p.p,p.faces)
    skin=Skin(a,p.ix)
    row=[];col=[];edge=[];points=[]
    for k in range(0,len(M),opt.step):
        sl=slice(k,k+opt.step)
        q,N=skin.evaluate(M[sl],w[sl])
        q*=1000.
        e,t,align,v=measure(q,N,S)
        edge.append(torch.stack([e[:,site].amax(1),e[:,site].amin(1)],-1))
        col.append(torch.stack([t[:,region].amin(1),align[:,region].amin(1),(t[:,region]<0.).sum(1)],1))
        hit,pairs=scan(to_np(q),surface,np.arange(len(q)))
        if len(hit):
            row.extend(hit+k)
            points.append(p.vertices[pairs])
    c=to_np(torch.cat(col));e=to_np(torch.cat(edge))
    print('study',p.id,'range',np.round([e[:,1].min(),e[:,0].max()],3),'min projected',np.round(c[:,:2].min(0),4),'flips',int(c[:,2].sum()),'contact',len(row),len(np.unique(row)),flush=True)
    print('weakest',np.argsort(c[:,0])[:8].tolist(),flush=True)
    if len(points):print('involved',np.unique(np.concatenate(points)).tolist()[:30],flush=True)
    return np.unique(np.asarray(row,int))
def run(o):
    a,folder=start(o.who,o.src,o.dest)
    torch.set_num_threads(4);set_num_threads(6)
    m,w,labels=bank(a,o.cap)
    p=Patch(a,o.group,o.side)
    keep=material(a,p,o.sites,o.radius)
    if o.proximal:
        for name in control_names(a,'Shoulder' if o.group=='Elbow' else 'Hip',o.side):
            if name.startswith('Response') and 'Hip30' not in name:p.names.append(name)
        p.cols=[a.names.index(n) for n in p.names]
    print('area',len(keep),p.n,'controls',len(p.names),flush=True)
    M=a.canonical(m.astype(float),p.bones[1]).astype('f')
    del m
    F=w[:,p.cols]
    anchor=diverse(F,o.free)
    work=np.flatnonzero([('stage120/' in k)or ('show120/' in k) for k in labels])
    if len(work):anchor=np.unique(np.r_[anchor,work[diverse(F[work],o.anchor)]])
    if o.before:hit=study(a,p,M,w,labels,o)
    else:hit=np.array(o.focus,int)
    d=np.zeros((len(p.cols),p.n,3),'f')
    for j in range(o.rounds):
        rows,_=probe(a,p,o,M,w,0)
        if not len(rows):break
        sel=np.unique(np.r_[anchor,hit,rows])
        change=train(a,p,M,w,0,sel,o)
        d+=change
        a.morphs('POSITION')[np.ix_(p.cols,p.ix)]+=change*.001
        torch.cuda.empty_cache()
    ids=np.unique(np.r_[anchor,hit,diverse(F,176)])
    n=shade(a,p,M,w,ids,np.ones(len(ids)),SimpleNamespace(rounds=5,ridge=.065))*o.shade
    a.morphs('NORMAL')[np.ix_(p.cols,p.ix)]+=n
    file=folder/(o.dest+'-'+p.id+'.npz')
    np.savez(file,ix=p.ix,rawIndex=p.vertices,names=p.names,p=d*.001,n=n)
    print('max mm',np.max(np.linalg.norm(d,axis=-1)),flush=True)
    study(a,p,M,w,labels,o)
if __name__=='__main__':
    o=argparse.ArgumentParser()
    o.add_argument('src');o.add_argument('dest')
    o.add_argument('--who',choices=PAIR,default='mr-color')
    o.add_argument('--group',default='Elbow')
    o.add_argument('--side',choices=SIDES,default='Left')
    o.add_argument('--cap',default='sweep38')
    o.add_argument('--sites',nargs='+',type=int,required=True)
    o.add_argument('--focus',nargs='+',type=int,default=[])
    o.add_argument('--proximal',action='store_true')
    o.add_argument('--before',action='store_true')
    for k,v in [('free',120),('anchor',23),('rounds',3),('iters',158),('step',256),('part',480)]:
        o.add_argument('--'+k,type=int,default=v)
    for k,v in [('radius',12.),('shade',.695),('high',1.94),('low',.354),('length',.32),('area',.091),('align',.43),('under',.166),('ridge',.00042),('scale',.138),('limit',.88),('film',1.)]:
        o.add_argument('--'+k,type=float,default=v)
    with threadpool_limits(limits=1,user_api='blas'):run(o.parse_args())
