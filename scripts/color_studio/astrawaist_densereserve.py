"""Bound late-cycle material strain while preserving the solved angular field."""
from astrawaist_densefinish import *

torch.set_num_threads(2)
set_num_threads(2)


def linear_terms(p,q,old,known,o):
    anchor=p.q
    e,b,c,d=[to_np(v)for v in measure(p,tensor(q),tensor(p.N))]
    e0,b0,c0,d0=old
    e1,b1,c1,d1=known
    result=[]
    def attach(ri,ids,g,bound,slack):
        if len(ri):
            intercept=np.sum((q[ri[:,None],ids]-anchor[ri[:,None],ids])*g,axis=(1,2))
            result.append((ri,ids,g,bound+intercept,np.ones(len(ri))*slack))
    i,f=np.where(p.et&((e<.372)|(e>1.965)))
    ix=p.edges[f]
    uv=q[i[:,None],ix]
    sign=np.where(e[i,f]>1.,-1.,1.)
    slope=norm(uv[:,1]-uv[:,0])*(sign/p.L.numpy()[f])[:,None]
    desired=np.where(sign<0.,e[i,f]-1.986,.357-e[i,f])
    attach(i,np.c_[ix,ix[:,0]],np.stack([-slope,slope,np.zeros_like(slope)],1),desired,.00038)
    for field,target,incl,slack in [
        ('positive',.0035,(b1>=0.)&(b<.018),.0018),
        ('small',.104,(d1>=.10)&(d<.115),.0037),
        ('flat',o.flat,(b0>.13)&(b<o.flat+.007),o.flat_slack)]:
        if not target:continue
        i,f=np.where(p.ft&incl)
        if not len(i):continue
        ids=p.faces[f]
        tri=q[i[:,None],ids]
        v=tri[:,1]-tri[:,0];w=tri[:,2]-tri[:,0]
        if field=='small':
            n=norm(np.cross(v,w))
            rhs=np.minimum(target,.102+.6*(d1[i,f]-.10))-d[i,f]
        else:
            n=norm(p.N[i[:,None],ids].sum(1))
            if field=='flat':rhs=np.minimum(target,.131+.5*(b0[i,f]-.13))-b[i,f]
            else:rhs=np.minimum(target,.001+.55*b1[i,f])-b[i,f]
        n=n/p.A.numpy()[f,None]
        g=np.cross(w,n);h=np.cross(n,v)
        pressure=o.positive_strength if field=='positive' else 1.
        attach(i,ids,pressure*np.stack([-g-h,g,h],1),pressure*rhs,slack)
    score=20.*int(np.sum((b<0.)&p.ft))+5.*int(np.sum((d<.10)&p.ft))
    score+=8.*int(np.sum(((e>2.)|(e<.35))&p.et))+.12*int(np.sum((b<.13)&p.ft))
    score+=10.*int(np.sum(((e>2.)|(e<.35))&p.et&((e0<=2.)&(e0>=.35))))
    score+=15.*int(np.sum((b<0.)&p.ft&(b1>=0.)))+5.*int(np.sum((d<.1)&p.ft&(d1>=.1)))
    failures=[int(np.sum(x))for x in ((e>2.)&p.et,(e<.35)&p.et,(b<0.)&p.ft,(b<.13)&p.ft,(d<.1)&p.ft)]
    return result,score,failures


def reserve(o):
    a,folder=start(o.who,o.reference,o.dest)
    t=stacked(a,[o.layer])
    r=Reader(a,o.timeline);rows=chosen_rows(o)
    p=accepted_patch(a)
    local_pose(a,p,target_fields(a,p,empty(),True),r,rows)
    old=[to_np(v) for v in measure(p,tensor(p.q),tensor(p.N))]
    cache=target_fields(a,p,t,True)
    local_pose(a,p,cache,r,rows)
    o.protect_bank=[]
    F,G,H,M,Y=init(a,r,p,o,rows)
    if o.reserve_bank:
        s,base,dst=cache
        mat,b0,_=battery(a)
        k=np.asarray(o.reserve_bank)
        m=mat[k]
        maps=dual_skin(tensor(m[:,:,:3,:]),tensor(quat(m[:,:,:3,:3])),s.j,s.w,s.d)
        q0,n0=pose(s,base,tensor(b0[k]),maps)
        q1,n1=pose(s,dst,tensor(b0[k]),maps)
        old=[np.concatenate([u,to_np(v)]) for u,v in zip(old,measure(p,q0,n0))]
        p.rows=np.r_[p.rows,-1-k]
        p.q=np.concatenate([p.q,to_np(q1)])
        p.N=np.concatenate([p.N,to_np(n1)])
        p.R=np.concatenate([p.R,to_np(maps[...,:3])])
        Y=np.vstack([Y,b0[k][:,t.cols]@H])
    known=[to_np(v) for v in measure(p,tensor(p.q),tensor(p.N))]
    q=p.q
    add=np.zeros((len(H),p.n,3))
    hold=[];best=np.inf
    for phase in range(o.rounds+1):
        terms,score,failures=linear_terms(p,q,old,known,o)
        rr,iv=detect(p,q)
        if len(rr) and np.any(p.rows[rr]<0):
            _,gap=separating(p.q,iv,rr)
            pp=p.p[iv]
            span=np.linalg.norm(pp[:,:2].mean(1)-pp[:,2:].mean(1),axis=1)
            keep=(p.rows[rr]>=0)|((gap>.00002)&(span<47.))
            rr=rr[keep];iv=iv[keep]
        score+=1500.*len(iv)
        print('solve',phase,'strain',failures,'intersections',len(iv),'score',round(score,3),flush=True)
        if score<best:best=score;selected=add.copy()
        if phase==o.rounds:break
        if len(iv):hold.append(witness(p,q,rr,iv,o))
        q,add=solve_contact(p,terms+hold,H,Y,M,o)
    selected[:,p.lut[t.ix]]+=t.p*1000.
    selected[np.max(abs(selected),axis=2)<o.truncate]=0.
    normals=np.zeros_like(selected,dtype='f')
    normals[:,p.lut[t.ix]]=t.n
    live=np.any((selected!=0.)|(normals!=0.),axis=(0,2))
    assert p.active[live].all()
    t.ix=p.ix[live];t.p=selected[:,live].astype('f')*.001;t.n=normals[:,live]
    publish_trial(a,t,folder,o.dest)


if __name__=='__main__':
    ap=parser()
    ap.add_argument('--layer',default='waistAstraDenseFace12')
    ap.add_argument('--flat',type=float,default=.133)
    ap.add_argument('--flat-slack',type=float,default=.044)
    ap.add_argument('--reserve-bank',nargs='+',type=int)
    ap.add_argument('--positive-strength',type=float,default=1.)
    reserve(ap.parse_args())
