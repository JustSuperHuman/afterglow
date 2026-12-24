"""Guard already-good rest-area and movement on a provisional crease amendment."""
from astrawaist_densefinish import *

torch.set_num_threads(2)
set_num_threads(2)


def protect(p,q,source,o):
    old=source
    # Keep the same material side of the corrective surface.
    data=[]
    loss=0.
    def add(r0,ids,grad,rhs,s):
        base=p.q[r0[:,None],ids]
        x=q[r0[:,None],ids]
        c=rhs+np.sum((x-base)*grad,axis=(1,2))
        data.append((r0,ids,grad,c,np.full(len(c),s)))
    e,b,c,d=[to_np(t) for t in measure(p,tensor(q),tensor(p.N))]
    use=(d<.119)&(old[3]>=.1)&p.ft
    r0,t=np.where(use)
    if len(t):
        ids=p.faces[t]
        v=q[r0[:,None],ids]
        a1,a2=v[:,1]-v[:,0],v[:,2]-v[:,0]
        n=norm(np.cross(a1,a2))/p.A.numpy()[t,None]
        l=np.cross(a2,n);h=np.cross(n,a1)
        grad=np.stack([-l-h,l,h],axis=1)
        gap=np.minimum(old[3][r0,t]-.0001,.1065)-d[r0,t]
        add(r0,ids,grad,gap,.0005)
        loss+=np.maximum(gap,0.).sum()
    use=(b<o.flat+.008)&(old[1]>=.13)&p.ft
    r0,t=np.where(use)
    if len(t):
        ids=p.faces[t]
        v=q[r0[:,None],ids]
        a1,a2=v[:,1]-v[:,0],v[:,2]-v[:,0]
        n=norm(p.N[r0[:,None],ids].sum(1))/p.A.numpy()[t,None]
        l=np.cross(a2,n);h=np.cross(n,a1)
        grad=np.stack([-l-h,l,h],axis=1)
        gap=np.minimum(old[1][r0,t]-.0001,o.flat)-b[r0,t]
        add(r0,ids,grad,gap,.011)
        loss+=.038*np.maximum(gap,0.).sum()
    danger=(e<.36)&(old[0]>=.35)&p.et
    r0,t=np.where(danger)
    if len(t):
        v=q[r0[:,None],p.edges[t]]
        d1=norm(v[:,1]-v[:,0])/p.L.numpy()[t,None]
        gap=.352-e[r0,t]
        add(r0,np.c_[p.edges[t],p.edges[t,0]],np.stack([-d1,d1,np.zeros_like(d1)],axis=1),gap,.003)
        loss+=np.maximum(gap,0.).sum()
    return loss,data


def adjust(o):
    a,folder=start(o.who,o.reference,o.dest)
    p=accepted_patch(a)
    r=Reader(a,o.timeline)
    t=stacked(a,[o.layer]);assert not np.any(t.n)
    rows=chosen_rows(o)
    local_pose(a,p,target_fields(a,p,t,True),r,rows)
    source=[to_np(v)for v in measure(p,tensor(p.original),tensor(p.N))]
    # The stress-bank rows below are anchors in the covariance, not additional fitting poses.
    o.protect_bank=[]
    F,G,H,M,Y=init(a,r,p,o,rows)
    q=p.q
    seed=add=np.zeros((len(H),p.n,3))
    best=1.e6
    hold=[]
    for step in range(o.rounds+1):
        loss,g=protect(p,q,source,o)
        ri,iv=detect(p,q)
        part=count_issues(p,q)
        val=loss+.8*part['rev'].sum()+.25*part['low'].sum()+.055*part['edge'].sum()+.001*part['thin'].sum()+len(ri)*99.
        print('guard',step,'contacts',len(ri),'failures',[int(part[k].sum()) for k in ('rev','low','edge','thin')],
             'error',round(float(loss),6),'score',round(float(val),5),flush=True)
        if val<best:best=val;seed=add.copy()
        if step==o.rounds:break
        if len(ri):hold.append(witness(p,q,ri,iv,o))
        if not g:break
        q,add=solve_contact(p,hold+g,H,Y,M,o)
    names,cols=controls(a)
    rr=p.lut[t.ix]
    seed[:,rr]+=t.p*1000.
    seed[np.max(abs(seed),axis=2)<o.truncate]=0.
    live=np.any(seed!=0,axis=(0,2))
    assert p.active[live].all()
    val=seed[:,live].astype('f')*.001
    t=SimpleNamespace(ix=p.ix[live],p=val,n=np.zeros_like(val),names=names,cols=cols,added=[])
    publish_trial(a,t,folder,o.dest)


if __name__=='__main__':
    ap=parser()
    ap.add_argument('--layer',required=True)
    ap.add_argument('--flat',type=float,default=.133)
    adjust(ap.parse_args())
