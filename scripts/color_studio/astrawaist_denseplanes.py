"""Sample usable support constraints on actual library folds in millimetres."""
from astrawaist_dense import *
from clearance import separating
from elastic import relax
from batched_response import coefficients
from astrawaist_flow import boundary
from scipy.sparse.csgraph import dijkstra


def zones(a,iv,d):
    x,y,z=d['xyz'].T
    front=(np.abs(x)<39.)&(y<a.hy*1000.-50.)
    rear=(z<a.head('Hips')[2]*1000.-38.)&~front
    u=(y>1000.*a.hy+100.)
    zone=np.where(rear,np.where(x>0.,'rearL','rearR'),
          np.where(u,np.where(x>0.,'beltL','beltR'),np.where(x>0.,'sideL','sideR')))
    zone[front]='seam'
    # Identify folds with both sides on opposite legs by their material path.
    ax=a.p[iv[:,:2],0].mean(1)*1000.
    bx=a.p[iv[:,2:],0].mean(1)*1000.
    spread=(np.sign(ax)*np.sign(bx)<0.)&(np.minimum(abs(ax),abs(bx))>2.)
    across=np.zeros(1+d['cc'].max(initial=0),float)
    np.maximum.at(across,d['cc'],spread*np.abs(ax-bx))
    return zone,across[d['cc']]


def select(a,d,keys,up=75.,lower=0.,across=10.):
    zone,spread=zones(a,d['iv'],d)
    pick=(d['bound']<=up)&(d['bound']>lower)&(spread<across)
    return pick&np.isin(zone,keys)


def basis(a,r):
    # Only keep controls of interest. Original camera poses and actual set100
    # weights are completed in exactly the same model order.
    M,F,l=take_data(a,'staged34')
    F=complete_weights(a,M,F)
    n,cols=controls(a)
    N=r.steps[-1]
    W0=np.empty((N,len(cols)),dtype='f')
    for start in range(0,N,2000):
        sl=slice(start,min(start+2000,N))
        vals=r.coefs(sl)
        if vals.shape[1]<=max(cols):
            vals=complete_weights(a,r.matrices(sl),vals,r.spec['shapes'])
        W0[sl]=vals[:,cols]
    return F[:,cols],W0


def samples(a,m,c,ids):
    s=Skin(a,ids,device='cpu',normals=False)
    out=[]
    for n in range(0,len(m),72):
        sl=slice(n,n+72)
        out.append(to_np(s.evaluate(m[sl],c[sl],False)[0])*1000.)
    return np.concatenate(out,0)


def lookup(iv):
    ids=np.unique(iv)
    return ids,np.searchsorted(ids,iv)


def summarize(a,z,spread,d):
    keys=d['bound']<128.
    print('actor',a.who,'top',1000.*(a.hh-.330),flush=True)
    print('within allowed',100.*boundary(a)[d['iv'][keys]].mean(),flush=True)
    for k in np.unique(z[keys]):
        use=(z==k)&keys
        print(k,'pairs',use.sum(),'frames',len(np.unique(d['rows'][use])),'different legs',sum(spread[use]>10.),'within',100.*boundary(a)[d['iv'][use]].mean(),flush=True)
        for lo,hi in [(0.,20.),(20.,35.),(35.,55.),(55.,75.),(75.,90.),(90.,129.)]:
            active=(d['bound']>lo)&(d['bound']<=hi)&use
            if not active.any():continue
            diff=spread[active]
            print('   ',hi,'at',np.rint(d['xyz'][active].mean(0)).astype(int),'spread',np.round(np.percentile(diff,[25,50,90,100]),1),
                  'cuts',len(diff),'inside',int((diff<10.).sum()),flush=True)


def constraints(a,r,rows,iv,component,margin=.23,ratio=.52,verbose=False,first=1.):
    # Follow the actual material away from the fold. Use a common reference
    # progress for each connected component to preserve sheet ordering.
    poses,idx=np.unique(rows,return_inverse=True)
    ids,ix=lookup(iv)
    M,C=read(a,r,poses)
    q=samples(a,M,C,ids)
    local=q[idx[:,None],ix]
    p=SimpleNamespace(group='Pelvis',relax=['LeftUpLeg','RightUpLeg','Spine','Spine1','Spine2'])
    A=np.zeros((len(iv),3))
    D=np.zeros(len(iv))
    amount=np.ones(len(iv))
    active=np.ones(len(iv),bool)
    for alpha in (.992,.980,.958,.927,.882,.822,.742,.632,.495,.333,.165,.0):
        if alpha>first:continue
        pending=np.where(active)[0]
        if not len(pending):break
        # Only evaluate the rows and vertices that still have a crossing.
        pf,sub=np.unique(idx[pending],return_inverse=True)
        subset,ld=lookup(iv[pending])
        m=relax(a,p,M[pf].astype(float),alpha)
        coef=coefficients(a,m)
        safe=samples(a,m,coef,subset)
        axis,gap=separating(safe,ld,sub)
        dist=np.full(1+component.max(),np.inf)
        np.minimum.at(dist,component[pending],gap)
        good=dist[component[pending]]>(min(margin*.36,.052) if alpha else -.1)
        answer=pending[good]
        active[answer]=False
        A[answer]=axis[good]
        amount[answer]=alpha
        D[answer]=np.minimum(.70*gap[good],margin)
        if verbose:print('   level',alpha,'hits',len(answer),'pending',active.sum(),flush=True)
    D=np.maximum(D,0.)
    # Limit extrapolation of the safe support direction for a bent surface.
    proj=np.einsum('ijk,ik->ij',local,A)
    need=D+proj[:,:2].max(1)-proj[:,2:].min(1)
    peak=np.zeros(1+component.max())
    np.maximum.at(peak,component,need)
    return dict(rows=rows,iv=iv,axis=A,opening=D,need=need,peak=peak[component],alpha=amount,cc=component)


def check(a,stamp):
    t=time.monotonic()
    r=Reader(a,'set100')
    with np.load(path(a.who,stamp))as data:d={k:v for k,v in data.items()}
    zone,spread=zones(a,d['iv'],d)
    summarize(a,zone,spread,d)
    keep=(spread<10.)&(d['bound']<=115.)
    plane=constraints(a,r,d['rows'][keep],d['iv'][keep],d['cc'][keep],verbose=True)
    plane.update(zone=zone[keep],bound=d['bound'][keep])
    for k in np.unique(zone[keep]):
        hit=(plane['zone']==k)
        for low,cap in [(0.,35.),(35.,75.),(75.,115.)]:
            sel=hit&(plane['bound']>low)&(plane['bound']<=cap)
            if not sel.any():continue
            q=np.percentile(plane['peak'][sel],[0,25,50,75,90,100])
            print(k,'cap',cap,'cuts',sel.sum(),'peak penetration',q.round(2),
                  'poses below 1,2,3,5,8,12,100', [len(np.unique(plane['rows'][sel&(plane['peak']<x)]))for x in (1,2,3,5,8,12,100)],flush=True)
    np.savez_compressed(path(a.who,stamp,'planes.npz'),**plane)
    print('time',round(time.monotonic()-t,1),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--who',nargs='+',choices=PAIR,default=list(PAIR)[::-1])
    ap.add_argument('--stamp',default='Raw')
    ap.add_argument('--source')
    o=ap.parse_args()
    for who in o.who:
        a=ready(who,o.source or BASE[who])
        check(a,o.stamp)
        del a
        gc.collect()
