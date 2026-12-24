"""Optional central finish on top of the accepted shorts, ankle and knee layers."""
from astrawaist_denseresidual import *

torch.set_num_threads(2)
set_num_threads(2)


def chosen_rows(o):
    selected=[]
    for suffix in ('old','new'):
        d=archive(path(o.who,o.audit,'library-'+suffix+'.npz'))
        selected.append(d['which'][d['stats'][:,:5].sum(1)>0.])
    for key in o.focus:
        d=archive(path(o.who,key,'library-new.npz'))
        if key.startswith('Chart'):selected.append(d['which'])
        else:
            selected.append(d['which'][d['stats'][:,:5].sum(1)>0.])
            if 'rows' in d:selected.append(d['rows'][d['bound']<=75.])
    selected.append(o.anchors or [])
    if o.extra:selected.append(o.extra)
    return np.unique(np.concatenate(selected)).astype(int)


def init(a,r,p,o,rows):
    F,G=basis(a,r)
    H,inv=kernel(a,r,F,G,p,rows,o)
    Y=G[rows]@H
    m,c,_=battery(a)
    pts=np.asarray(o.protect_bank or [],int)
    if len(pts):
        s,base,dst=target_fields(a,p,empty(),True)
        mat=m[pts]
        mats=dual_skin(tensor(mat[:,:,:3,:]),tensor(quat(mat[:,:,:3,:3])),s.j,s.w,s.d)
        q,n=pose(s,base,tensor(c[pts]),mats)
        p.q=np.concatenate([p.q,to_np(q)])
        p.N=np.concatenate([p.N,to_np(n)])
        p.R=np.concatenate([p.R,to_np(mats[...,:3])])
        p.rows=np.r_[p.rows,-1-pts]
        Y=np.vstack([Y,c[pts][:,controls(a)[1]]@H])
    p.original=p.q.copy()
    return F,G,H,inv,Y


def count_issues(p,q):
    E,B,C,D=[to_np(v) for v in measure(p,tensor(q),tensor(p.N))]
    u=(B<0.)&p.ft
    w=(D<.1)&p.ft
    bad=((E>2.)|(E<.35))&p.et
    return dict(rev=u,low=w,edge=bad,thin=(B<.13)&p.ft,cos=(C<.60)&p.ft,
              magnitude=float(np.sum(np.minimum(B[:,p.ft]-.04,0.)**2)+np.sum(np.minimum(D[:,p.ft]-.12,0.)**2)),
              perRow=u.any(1)|w.any(1)|bad.any(1))


def score(before,d,impulse):
    value=0.
    for key,cost in [('rev',9.),('low',2.7),('edge',.86),('thin',.026),('cos',.002)]:
        value+=cost*(d[key].sum()+1.1*np.sum(d[key]&~before[key]))
        value+=.65*cost*np.sum(d[key].any(1)&~before[key].any(1))
    return float(value+2.2*d['magnitude']+.001*np.linalg.norm(impulse))


def witness(p,q,ri,iv,o):
    """Linearize the separation at the first edge/face intersection.

    Sliding contact needs a normal constraint only at the common point.
    The distant corners remain free to articulate as the fold opens.
    """
    X=p.q[ri[:,None],iv]
    v=q[ri[:,None],iv]-X
    def test(t):
        a,b,c,d,e=(X+v*t[:,None,None]).transpose(1,0,2)
        r=b-a;u=d-c;w=e-c
        rel=a-c
        z=np.cross(r,w)
        det=(z*u).sum(1)
        invert=1./np.where(abs(det)>1.e-12,det,1.e-12)
        j=(rel*z).sum(1)*invert
        y=np.cross(rel,u)
        k=(r*y).sum(1)*invert
        s=(w*y).sum(1)*invert
        return s,j,k
    left=np.zeros(len(ri))
    right=np.ones(len(ri))
    for _ in range(19):
        mid=.5*(left+right)
        s,j,k=test(mid)
        cut=(s>0.)&(s<1.)&(j>0.)&(k>0.)&(j+k<1.)
        right[cut]=mid[cut]
        left[~cut]=mid[~cut]
    s,j,k=test(right)
    shape=np.stack([s-1.,-s,1.-j-k,j,k],axis=1)
    safe=X+v*(left*.999)[:,None,None]
    axis,gap=separating(safe,np.tile(np.arange(5),(len(ri),1)),np.arange(len(ri)))
    gradients=shape[:,:,None]*axis[:,None]
    free=np.sum(X*gradients,axis=(1,2))
    flip=free<0.
    gradients[flip]*=-1.
    margin=np.minimum(abs(free)*.71,o.opening)
    rhs=margin-abs(free)
    return (ri,iv,gradients,rhs,np.full(len(ri),o.slack))


def solve(o):
    assert o.dest.startswith(PREFIX)
    a,folder=start(o.who,o.reference,o.dest)
    p=accepted_patch(a)
    r=Reader(a,o.timeline)
    rows=chosen_rows(o)
    cache=target_fields(a,p,empty(),True)
    local_pose(a,p,cache,r,rows)
    F,G,H,inv,Y=init(a,r,p,o,rows)
    initial=p.q.copy()
    original=count_issues(p,initial)
    if o.maintain:
        _,b0,_,d0=measure(p,tensor(initial),tensor(p.N))
        p.b0=to_np(b0);p.d0=to_np(d0)
    assigned=np.zeros((len(H),p.n,3))
    if o.prior:
        prev=stacked(a,[o.prior])
        loc=p.lut[prev.ix]
        assert p.active[loc].all()
        assigned[:,loc]=prev.p*1000.
        q=target_fields(a,p,prev,True)
        temp=SimpleNamespace(etc=0,A=p.A,L=p.L)
        local_pose(a,temp,q,r,rows)
        p.q[:len(rows)]=temp.q
        if len(p.rows)>len(rows):
            raw=(Y[len(rows):]@np.linalg.solve(H,assigned.reshape(len(H),-1))).reshape(-1,p.n,3)
            p.q[len(rows):]+=np.einsum('nvij,nvj->nvi',p.R[len(rows):],raw)
        p.original=p.q.copy()
    o.clear=True;o.reserve=.03
    q=p.q.copy()
    add=np.zeros_like(assigned)
    hold=[];known=set()
    best=np.inf
    print('central selection',len(p.rows),'frames',int(p.active.sum()),'sites',flush=True)
    for turn in range(o.rounds+1):
        ri,iv=detect(p,q)
        if len(ri) and np.any(p.rows[ri]<0):
            # A stress pose may already put one limb through another. Keep
            # the material clearance constraints specific to the short crease.
            synthetic=p.rows[ri]<0
            pp=p.p[iv]
            span=np.linalg.norm(pp[:,:2].mean(1)-pp[:,2:].mean(1),axis=1)
            _,gap=separating(initial,iv,ri)
            keep=~synthetic|((span<o.bank_range)&(gap>.00001))
            ri=ri[keep];iv=iv[keep]
        rec=count_issues(p,q)
        total=score(original,rec,add+assigned)
        objective=total+len(ri)*1000
        print('step',turn,'cuts',len(ri),'at',p.rows[np.unique(ri)][:13].tolist(),
                'rev,low,edge,thin,cos',[int(rec[k].sum()) for k in ('rev','low','edge','thin','cos')],
                'score',round(total,2),'power',round(rec['magnitude'],4),flush=True)
        if objective<best:
            best=objective
            output=add.copy()+assigned
        if turn==o.rounds:break
        fresh=[]
        for k,key in enumerate(np.c_[ri,iv]):
            if tuple(key) not in known:fresh.append(k)
            known.add(tuple(key))
        if o.slide and len(ri):
            _,before_gap=separating(p.q,iv,ri)
            initial_contact=before_gap<=0.
            pending=initial_contact.copy()
            pending[:]=False
            pending[fresh]=True
            pending&=initial_contact
            if pending.any():
                station=p.original
                p.original=initial
                o.clear=False;o.reserve=12.
                hold.extend(support_planes(p,q,ri[pending],iv[pending],o))
                p.original=station
                o.clear=True;o.reserve=.03
            if not initial_contact.all():
                hold.append(witness(p,q,ri[~initial_contact],iv[~initial_contact],o))
        elif fresh:
            extra=support_planes(p,q,ri[fresh],iv[fresh],o)
            for r0,ids,g,b,s in extra:
                if o.trim:
                    # Keep the planes close to the trial motion in both states.
                    sep=np.sum((q[r0[:,None],ids]-p.q[r0[:,None],ids])*g,axis=(1,2))-b
                    include=(sep<o.trim)|(-b<o.trim)
                    if include.any():hold.append(tuple(v[include] for v in (r0,ids,g,b,s)))
                else:hold.append((r0,ids,g,b,s))
        _,terms=orientation_planes(p,q,o)
        q1,d1=solve_contact(p,hold+terms,H,Y,inv,o)
        mix=o.mix if turn>=2 else 1.
        q=q+mix*(q1-q)
        add=add+mix*(d1-add)
    if not np.any(output):
        print('no clean improvement',flush=True)
        return
    output[np.max(abs(output),axis=2)<o.truncate]=0.
    live=np.any(output!=0.,axis=(0,2))
    assert p.active[live].all()
    names,cols=controls(a)
    val=output[:,live].astype('f')*.001
    t=SimpleNamespace(ix=p.ix[live],p=val,n=np.zeros_like(val),names=names,cols=cols,added=[])
    print('best',round(best,4),'camera mm',round(float(effects(t,F)[:,0].max()),6),flush=True)
    publish_trial(a,t,folder,o.dest)


def parser():
    ap=argparse.ArgumentParser()
    ap.add_argument('dest')
    ap.add_argument('--who',default='ms-color')
    ap.add_argument('--reference',default=HOST)
    ap.add_argument('--timeline',default='set178')
    ap.add_argument('--audit',default='Full178m')
    ap.add_argument('--focus',nargs='+',default=['Chart178'])
    ap.add_argument('--prior')
    ap.add_argument('--extra',nargs='+',type=int)
    ap.add_argument('--rounds',type=int,default=7)
    ap.add_argument('--opening',type=float,default=.005)
    ap.add_argument('--trim',type=float,default=.04)
    ap.add_argument('--mix',type=float,default=.81)
    ap.add_argument('--limit',type=float,default=.6)
    ap.add_argument('--slack',type=float,default=.00004)
    ap.add_argument('--abs-shape',type=float,default=.001)
    ap.add_argument('--lap',type=float,default=5.)
    ap.add_argument('--pin',type=float,default=190.)
    ap.add_argument('--bank-pin',type=float,default=83.)
    ap.add_argument('--bank-range',type=float,default=31.)
    ap.add_argument('--hold',type=float,default=620000.)
    ap.add_argument('--ridge',type=float,default=.002)
    ap.add_argument('--stress',type=float,default=6.)
    ap.add_argument('--orient',type=float,default=.025)
    ap.add_argument('--shape-slack',type=float,default=.009)
    ap.add_argument('--area',type=float,default=.113)
    ap.add_argument('--area-slack',type=float,default=.027)
    ap.add_argument('--edges',action='store_true')
    ap.add_argument('--slide',action='store_true')
    ap.add_argument('--expand-inside',action='store_true')
    ap.add_argument('--maintain',type=float,default=0.)
    ap.add_argument('--edge-slack',type=float,default=.12)
    ap.add_argument('--truncate',type=float,default=.0002)
    ap.add_argument('--anchors',nargs='+',type=int,default=[61052,60752,62521,62522,62523,62524,60858,61705,
                30917,37784,5496,25327,25410,6242,28949,52662,16067,25406])
    ap.add_argument('--bank-anchors',nargs='+',type=int,default=[2851,2852,5135,5071,5027,5170,3313,4604,4993,3325])
    ap.add_argument('--protect-bank',nargs='+',type=int,default=[4993])
    return ap


if __name__=='__main__':
    solve(parser().parse_args())
