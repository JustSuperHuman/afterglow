"""Select representative crowded flexions, then rescan the entire active set.
Keep off-axis trials separate from straight bends and from the filmed exercise.
"""
from elastic import *
from film_check import motions
from batched_response import coefficients
import gc
def constraints(F,rows,counts,n):
    if len(rows)<=n:return rows
    # Max distance in response space, weighted to retain the deepest contacts.
    val=F[rows].astype('d')
    score=np.sqrt(counts[rows].astype('d'))
    score=score/score.max()
    u=[np.argmax(score)]
    dist=np.full(len(rows),np.inf)
    for _ in range(min(len(rows),n)-1):
        dist=np.minimum(dist,np.sum((val-val[u[-1]])**2,1))
        d=dist*(score+.13)
        if d.max()<3e-7:break
        u.append(d.argmax())
    return rows[u]
def hits(a,p,m,w,idx,surf,order):
    r=np.zeros(len(m),int)
    for i in range(0,len(idx),100):
        b=idx[i:i+100]
        pts=current(a,p,m[b],w[b])[:,order]
        loc,iv=scan(pts,surf,np.arange(len(b)))
        r[b]=np.bincount(loc,minlength=len(b))
    return r
def run(o):
    torch.set_num_threads(4);set_num_threads(7)
    a,folder=start(o.who,o.src,o.dest)
    h={}
    for tag in o.data or [o.src]:
        path=W/'metrics'/f'{a.who}-{tag}-{o.movie}-study-Elbow-Left-1.json'
        for k,g in json.loads(path.read_text())['areas'].items():
            if 'Elbow' in k:h.setdefault(k,[]).extend(v['row'] for v in g['contacts'].values())
    M,Wt,L=bank(a,o.movie)
    active=np.unique(np.asarray(sum(h.values(),[]),int))
    if not len(active):print('clean');return
    idx=np.union1d(active,np.arange(0,len(M),o.stride))
    b=M[idx];c=Wt[idx]
    del M,Wt
    gc.collect()
    mm,ww,ll=bank(a,'pathTrialJ')
    if o.movie=='pathTrialJ':mm,ww=mm[:0],ww[:0]
    _,U,P=motions(a,o.keep)
    m=np.concatenate([b,mm,U])
    w=np.concatenate([c,ww,P])
    o.pose_weights=np.r_[np.ones(len(b)),np.full(len(mm),o.other),np.full(len(U),o.preserve)]
    for side in SIDES:
        p=Patch(a,'Elbow',side)
        base,tri=region(a,'Elbow',1 if side=='Left' else -1)
        surf=Surface(a.p[base],tri)
        lut=np.full(len(a.p),-1);lut[p.ix]=np.arange(p.n)
        order=lut[base]
        assert order.min()>=0
        src=o.dest
        rows=np.searchsorted(idx,np.unique(np.asarray(h[p.id],int)))
        selected=rows
        F=w[:,p.cols]
        for it in range(o.steps):
            if not len(selected):break
            count=hits(a,p,m,w,selected,surf,order)
            alive=np.flatnonzero(count)
            impact=count[alive].sum()
            print(p.id,'pass',it,'live poses',len(alive),'crossings',int(impact),'max',count.max(),flush=True)
            if not len(alive):break
            o.dest=src+'-step'+str(it)
            keys=constraints(F,alive,count,o.count)
            stage_patch(a,p,m,w,keys,o,folder)
            if not (folder/f'{o.dest}-{p.id}.npz').exists():break
            selected=np.unique(np.r_[rows,np.arange(0,len(m),13)]) if it>=1 else rows
            gc.collect()
        o.dest=src
        tally=hits(a,p,m,w,np.unique(np.r_[rows,np.arange(0,len(m),7)]),surf,order)
        print(side,'active+sampled remaining',int((tally>0).sum()),int(tally.sum()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who');p.add_argument('src');p.add_argument('dest')
    p.add_argument('--keep',nargs='+',default=['sidePath11','stage120'])
    p.add_argument('--data',nargs='+');p.add_argument('--movie',default='sweep38')
    for k,v in [('margin',.52),('maxshift',12.),('bound',410.),('stretch',74.),('bend',1860.),('ridge',.0035),('tol',.00075),('preserve',6.2),('other',2.1)]:
        p.add_argument('--'+k,type=float,default=v)
    for k,v in [('rounds',8),('iters',520),('steps',4),('stride',8),('count',36)]:p.add_argument('--'+k,type=int,default=v)
    with threadpool_limits(limits=1,user_api='blas'):run(p.parse_args())
