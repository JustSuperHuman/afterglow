"""Transport crease lighting toward the angle-weighted physical surface.
Use material-local angular differences, retaining the surrounding authored detail.
The positional solution is kept bit-for-bit, including after sparse replay.
"""
from astrawaist_densebendnorm import *

torch.set_num_threads(2)
set_num_threads(2)


def fit(o):
    a,folder=start(o.who,o.reference,o.dest)
    p=accepted_patch(a)
    t=stacked(a,[o.layer]);assert not np.any(t.n)
    r=Reader(a,o.timeline)
    F,G=basis(a,r)
    rows=chosen_rows(o)
    Xall=covG=G.astype(float)
    _,B,_=battery(a)
    B=B[:,t.cols].astype(float)
    cov=.12*(covG.T@covG)/len(G)+o.light_stress*(B.T@B)/len(B)
    cov+=o.light_hold*(F.astype(float).T@F)/len(F)+o.jitter*np.eye(len(G.T))
    if o.cover:
        e,L=np.linalg.eigh(cov)
        J=L/np.sqrt(e[None,:])
        spread=sample((G@J).astype('f'),np.arange(0,len(G),6),o.cover)
        rows=np.union1d(rows,spread)
    cache=target_fields(a,p,t,True)
    local_pose(a,p,cache,r,rows)
    calc=evaluated(p)
    b0,c0=calc(p.N);b1,c1=calc(p.geometric)
    # Each normal is determined by the whole local material fan. Give
    # additional weight to actual kinks when neighboring faces concur.
    severity=np.maximum(0.,.71-c0)*np.maximum(0.,c1-c0)
    severity+=.41*(b0<.06)*(c1>c0+.1)+.23*(c0<.33)*(c1>0.)
    severity*=p.ft
    pressure=np.zeros((len(p.q),p.n))
    for j in range(3):
        np.maximum.at(pressure.T,p.faces[:,j],severity.T)
    use=p.lut[t.ix]
    weights=.30+o.focus_weight*pressure[:,use]
    raw=cache[0]
    source=cache[1][1]
    active=source[0].numpy()
    m,C=read(a,r,rows)
    scaled=(C[:,active]@source[1].numpy()).reshape(len(rows),-1,3)+to_np(raw.n)
    source_vec=np.einsum('nvij,nvj->nvi',p.R,scaled)[:,use]
    R=p.R[:,use]
    N=p.N[:,use];ideal=p.geometric[:,use]
    # Keep ordinary authored warmth and contours unchanged outside the crease.
    cosine=np.sum(N*ideal,axis=2)
    bend=(np.arccos(cosine.clip(-1.,1.))/np.deg2rad(46.)).clip(0.,1.)
    blend=o.blend*bend
    goal=norm(N*(1.-blend[...,None])+ideal*blend[...,None])
    desired=goal*np.linalg.norm(source_vec,axis=2,keepdims=True)-source_vec
    corrected=np.einsum('nvij,nvi->nvj',R,desired)
    reg=np.einsum('nvji,nvjk->nvik',R,R)+np.eye(3)*.016
    target=np.linalg.solve(reg,corrected[...,None])[...,0]
    X=Xall[rows]
    diff=np.zeros_like(t.n)
    for j in range(len(use)):
        if pressure[:,use[j]].max()<o.threshold:continue
        W=weights[:,j]
        mat=X.T*W
        w=mat@X+cov*W.sum()
        diff[:,j]=np.linalg.solve(w,mat@target[:,j])
    # Bound tangent changes on both real and holdout pose coefficients.
    scale=np.ones(len(use))
    max_angle=np.sin(np.deg2rad(o.degree))
    flat=diff.reshape(len(diff),-1)
    for K in (G,B):
        peak=np.zeros(len(use))
        for j in range(0,len(K),290):
            u=(K[j:j+290]@flat).reshape(-1,len(use),3)
            peak=np.maximum(peak,np.linalg.norm(u,axis=2).max(0))
        scale=np.minimum(scale,max_angle/peak.clip(.000001))
    scale=np.minimum(scale,o.key/np.linalg.norm(diff,axis=2).max(0).clip(.000001))
    print('normal fit',len(rows),'sampled',int(np.any(diff!=0.,axis=(0,2)).sum()),
          'active sites',int((scale<1.).sum()),'limited by angular guard',flush=True)
    diff*=scale[None,:,None]
    def compare(val):
        vec=source_vec+np.einsum('nvij,nvj->nvi',R,(X@val.reshape(len(X.T),-1)).reshape(len(X),-1,3))
        nn=p.N.copy();nn[:,use]=norm(vec)
        b,c=calc(nn)
        delta=np.rad2deg(np.arccos((norm(vec)*N).sum(2).clip(-1.,1.)))
        current=norm(vec)
        hit=(b<0.)&p.ft
        bad=(b0<0.)&p.ft
        counts=[int(hit.sum()),int(np.sum(hit&~bad)),int(((b<.13)&p.ft).sum()),int(((c<.6)&p.ft).sum())]
        print('  reverse, new, flat, oblique',counts,'peak deg',round(float(delta.max()),3),
              'normal error',round(float((1.-np.sum(current*ideal,axis=2)).sum()),3),flush=True)
    compare(np.zeros_like(diff))
    for fraction in (.3,.55,.8,1.):compare(diff*fraction)
    t.n=diff*o.use
    t.n[np.max(np.abs(t.n),axis=2)<.00012]=0.
    assert all(p.active[use])
    print('staged34 units',effects(t,F).max(0).round(6).tolist(),flush=True)
    publish_trial(a,t,folder,o.dest)


if __name__=='__main__':
    ap=parser()
    ap.add_argument('--layer',required=True)
    ap.add_argument('--cover',type=int,default=220)
    ap.add_argument('--blend',type=float,default=.275)
    ap.add_argument('--focus-weight',type=float,default=6.)
    ap.add_argument('--jitter',type=float,default=.00021)
    ap.add_argument('--light-stress',type=float,default=.17)
    ap.add_argument('--light-hold',type=float,default=2600.)
    ap.add_argument('--degree',type=float,default=12.5)
    ap.add_argument('--key',type=float,default=.55)
    ap.add_argument('--threshold',type=float,default=.09)
    ap.add_argument('--use',type=float,default=1.)
    fit(ap.parse_args())
