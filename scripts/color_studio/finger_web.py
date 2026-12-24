"""Balance tiny digital webs over actual captured motion and the filmed grips.
Use the same hand basis in each runtime. Distant contacts are not local folds.
"""
from critical import *
from webbing import choose_patch,review
from hands import joint_ids
from light_direction import take_data
from smooth_light import solve as shade
from types import SimpleNamespace
from batched_response import coefficients
def report(a,p,m,w,cut):
    surf=Surface(p.p,p.faces)
    ids=[]
    count=[]
    live=[]
    for k in range(0,len(m),72):
        q=current(a,p,m[k:k+72],w[k:k+72])
        r,iv=scan(q,surf,np.arange(len(q)))
        if not len(r):continue
        d=np.linalg.norm(p.p[iv[:,:2]].mean(1)-p.p[iv[:,2:]].mean(1),axis=-1)
        mask=d<14.
        if mask.any():
            count.extend(d[mask]);ids.extend(k+r[mask]);live.extend(iv[mask])
    hot=np.unique(ids).astype(int)
    print(p.id,'local crossings',len(ids),'affected poses',len(hot),'in film',int((hot<cut).sum()),'sites',len(np.unique(live)),flush=True)
    return hot
def clear_contact(a,p,m,w,sel,o):
    # Reuse previous planes throughout a fit. Otherwise the next strain
    # adjustment may slide directly back through the crease it just opened.
    from elastic import relax
    from clearance import separating
    from batched_response import coefficients
    values=dict()
    if o.keep_planes:values=getattr(o,'barriers',{})
    surf=Surface(p.p,p.faces)
    for step in range(0,len(sel),44):
        ids=sel[step:step+44]
        q=current(a,p,m[ids],w[ids])
        r,iv=scan(q,surf,np.arange(len(ids)))
        if not len(r):continue
        mask=np.linalg.norm(p.p[iv[:,:2]].mean(1)-p.p[iv[:,2:]].mean(1),axis=-1)<o.bound
        r=r[mask];iv=iv[mask]
        for level in (.962,.865,.691,.437,.0):
            if not len(r):break
            Y,order=np.unique(ids[r],return_inverse=True)
            M=relax(a,p,m[Y],level)
            safe=current(a,p,M,coefficients(a,M,10))
            axis,gap=separating(safe,iv,order)
            ok=gap>max(.00025,o.margin*.34)
            for n in np.flatnonzero(ok):
                key=(int(ids[r[n]]),*tuple(iv[n]))
                if key not in values:
                    values[key]=(axis[n].copy(),min(gap[n]*.62,o.margin))
            r=r[~ok];iv=iv[~ok]
    if not len(values):return None
    o.barriers=values
    keys=np.asarray(list(values))
    ix=np.searchsorted(sel,keys[:,0])
    assert (sel[ix]==keys[:,0]).all()
    axes,margin=zip(*values.values())
    print('barriers',len(keys),len(np.unique(ix)),flush=True)
    return indices(ix),indices(keys[:,1:]),tensor(np.asarray(axes))[:,None],tensor(np.array(margin))

def run(o):
    torch.set_num_threads(4);set_num_threads(5)
    a,folder=start(o.who,o.source,o.dest)
    m0,w0,l0=bank(a,o.cap)
    m,w,l=take_data(a,o.motion)
    cut=len(m)
    live=np.array([s.startswith(('test/holdout/','secondary/capture/'))for s in l0])
    rows=np.flatnonzero(live)
    names=l.tolist()+[l0[j]for j in rows]
    M=np.concatenate((m,m0[rows]))
    X=np.concatenate((w,w0[rows]))
    for side in o.sides:
        fp=W/'metrics'/f'{o.who}-{o.study}-{side}-palms.json'
        ref=json.loads(fp.read_text())
        k0=np.flatnonzero(np.isin(rows,list(map(int,ref))))+cut
        A=a.canonical(M.astype(float),side+'Hand').astype('f')
        r,iv,cats=review(a,A,X,k0,side)
        x=a.p[iv]*1000.
        span=np.linalg.norm(x[:,:2].mean(1)-x[:,2:].mean(1),axis=-1)
        for name in np.unique(cats):
            use=cats==name
            print(name,int(use.sum()),'span',np.percentile(span[use],[0,50,100]).round(2),'center',x[use].mean((0,1)).round(2),flush=True)
        sel=span<o.bound
        if not sel.any():continue
        p=choose_patch(a,side,'FingerCreases',iv[sel],['Thumb','Ring','Middle','Index','Pinky','Wrist'],o.radius)
        if o.report:continue
        score=X[:,p.cols].astype(float)
        # Always keep the filmed grips and a broad sample of unproblematic
        # captured hands in the regularizer, including both hands at rest.
        cover=diverse(score[:cut],o.work)
        hold=diverse(score[cut:],o.keep)+cut
        origins=np.unique(r[sel])
        print(o.who,side,'active',p.n,'core',(p.mask>.5).sum(),'dimensions',len(p.cols),'rows',len(origins),flush=True)
        dp=np.zeros((len(p.cols),p.n,3),'f')
        hot=report(a,p,A,X,cut)
        o.barriers={};o.contact_rows=None
        best=(len(hot),dp.copy())
        for k in range(o.rounds):
            if not len(hot):break
            critical,_=probe(a,p,o,A,X,cut)
            active=np.unique(np.r_[cover,hold,critical,origins,hot])
            if o.pressure:
                active=np.unique(np.r_[active,np.array([k[0]for k in o.barriers],int)])
                o.contact_rows=clear_contact(a,p,A,X,active,o)
            dx=train(a,p,A,X,cut,active,o)
            a.morphs()[np.ix_(p.cols,p.ix)]+=dx*.001
            dp+=dx
            hot=report(a,p,A,X,cut)
            if len(hot)<best[0]:best=(len(hot),dp.copy())
        if o.best and best[0]<len(hot):
            a.morphs()[np.ix_(p.cols,p.ix)]+=(best[1]-dp)*.001
            dp=best[1]
            hot=report(a,p,A,X,cut)
        sample=np.unique(np.r_[cover,hold,origins,hot,diverse(score,128)])
        dn=shade(a,p,A,X,sample,np.where(sample<cut,3.,1.),SimpleNamespace(rounds=5,ridge=.045))*o.shade
        if o.hold_film:
            # Fit the new local lighting without replacing existing filmed
            # highlights. Both the update and the residual are in bind space.
            tr=score[cut:]
            fix=score[:cut]
            prior=tr.T@tr/len(tr)
            keep=np.linalg.solve(prior+o.hold_film*fix.T@fix/len(fix)+np.eye(len(prior))*.00043,prior)
            dn=(keep@dn.reshape(len(prior),-1)).reshape(dn.shape).astype('f')
        sel=(np.abs(dn).max((0,2))>.00016)|(np.abs(dp).max((0,2))>.00017)
        path=folder/(o.dest+'-'+p.id+'.npz')
        np.savez_compressed(path,ix=p.ix[sel],rawIndex=p.vertices[sel],names=p.names,p=dp[:,sel]*.001,n=dn[:,sel])
        a.morphs('NORMAL')[np.ix_(p.cols,p.ix)]+=dn
        for x1,x2 in [(0,cut),(cut,len(A))]:
            shifts=[]
            for k in range(x1,x2,80):
                v=score[k:min(x2,k+80)]@dp.reshape(len(score[0]),-1)
                shifts.extend(np.linalg.norm(v.reshape(len(v),-1,3),axis=-1).max(1))
            print(side,'film' if not x1 else 'live','maximum move mm per pose',np.percentile(shifts,[50,90,99,100]).round(4),flush=True)
        torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who',choices=PAIR);p.add_argument('source');p.add_argument('dest')
    p.add_argument('--sides',nargs='+',choices=SIDES,default=SIDES)
    p.add_argument('--report',action='store_true')
    p.add_argument('--best',action='store_true')
    p.add_argument('--pressure',type=float,default=0.)
    p.add_argument('--margin',type=float,default=.021)
    p.add_argument('--keep-planes',action='store_true')
    p.add_argument('--hold-film',type=float,default=0.)
    p.add_argument('--cap',default='take35');p.add_argument('--motion',default='staged34');p.add_argument('--study',default='real35')
    for k,v in [('bound',11.),('radius',4.6),('ridge',.00063),('shade',.55),('length',.23),('area',.071),('film',16.),('limit',.51),('scale',.64),('low',.364),('high',1.84),('align',.52),('under',.172)]:
        p.add_argument('--'+k,type=float,default=v)
    for k,v in [('iters',158),('work',62),('keep',82),('step',105),('part',153),('rounds',3)]:
        p.add_argument('--'+k,type=int,default=v)
    with threadpool_limits(limits=1,user_api='blas'):
        run(p.parse_args())
