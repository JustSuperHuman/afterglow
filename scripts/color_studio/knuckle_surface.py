"""Rebuild the pressure side of a small knuckle from its surrounding loops.
Use the unrestricted angle. Local fairing provides a target before solving
a skin-space regression with additional support at the grip positions.
"""
from microdif import *
from knuckles import select
from batched_response import coefficients
from scipy.sparse.linalg import splu

def hand_patch(a,side,digit,rows,m,w,opt):
    p=select(a,digit,side)
    surf=Surface(p.p,p.faces)
    q=current(a,p,m[rows],w[rows])
    r,iv=scan(q,surf,np.arange(len(q)))
    if not len(iv):return None
    sign=1 if side=='Left'else -1
    h=1000.*a.head(side+'Hand'+digit+'2')
    l0=p.p[iv].mean(1)
    around=(np.abs(l0[:,0]-h[0])<12.)&(np.abs(l0[:,2]-h[2])<12.)
    if not around.any():return None
    touched=np.unique(p.ix[iv[around]])
    patch=Patch(a,'Digits',side)
    use=material(a,patch,a.first[touched],opt.radius)
    if opt.all_keys:
        patch.names=[n for n in patch.names if any(k in n for k in ('Ring','Middle',digit))]
        patch.cols=[a.names.index(n)for n in patch.names]
    else:patch.names=p.names;patch.cols=p.cols
    patch.id=side+digit
    print(a.who,patch.id,'touched',len(touched),'active',len(use),'full',patch.n,'frames',len(rows),flush=True)
    return patch,use

def ring_matrix(p,keep,opt):
    # A convex local stencil on the rest mesh, with a hard outer ring.
    i,j=p.edges.T
    w=np.maximum(p.rest,.22)**(-1.25)
    V=sparse.csr_matrix((w,(i,j)),shape=(p.n,p.n))
    V=V+V.T
    L=sparse.diags(V.sum(1).A1)-V
    strength=opt.energy*(.0001+p.mask[keep,None])
    lhs=sparse.diags(1./strength[:,0])+L[keep][:,keep]
    z=splu(lhs.tocsc())
    return -z.solve(L[keep].toarray())

def solve_pose(a,p,keep,M,w,labels,rows,opt):
    K=ring_matrix(p,keep,opt)
    # Preserve the neutral differential and attenuate its curvature in
    # the contact zone only. Solve motion in millimetres.
    y0=K@p.p
    F=w[:,p.cols].astype(float)
    ids=np.flatnonzero((np.abs(K)>2e-7).any(0))
    L=K[:,ids].T.astype('f')
    body=Skin(a,p.ix[ids],normals=False)
    rhs=np.zeros((len(F[0]),len(keep)*3))
    scale=np.array([opt.guard if s.startswith(('palm2/','intermediate/','latest96/'))else 1. for s in labels])
    fw=F[rows]
    rhsWt=np.ones(len(rows))
    for j in range(0,len(rows),56):
        sel=rows[j:j+56]
        q=to_np(body.evaluate(M[sel],w[sel],False)[0])*1000.
        R=to_np(maps(a,M[sel],p.ix[keep]))
        tr=R.swapaxes(-1,-2)
        inv=np.linalg.inv(tr@R+np.eye(3,dtype='f')*.003)@tr
        raw=(q.transpose(0,2,1)@L).transpose(0,2,1)
        dx=(inv@raw[...,None])[...,0]-y0[None]*opt.rest
        rhs+=F[sel].T@dx.reshape(len(sel),-1)
    z=fw.T@fw+opt.ambient*((F.T*scale[None])@F)/len(F)*len(rows)+np.eye(F.shape[1])*opt.ridge*len(rows)
    d=np.zeros((F.shape[1],p.n,3),'f')
    d[:,keep]=np.linalg.solve(z,rhs).reshape(len(F[0]),len(keep),3)*opt.amount
    return d

def run(opt):
    set_num_threads(5);torch.set_num_threads(3)
    for who in opt.who:
        a,folder=start(who,opt.src,opt.dest)
        m,w,l=bank(a,'palm2')
        for side in opt.sides:
            report=json.loads((W/'metrics'/f'{who}-arcadia1-{side}-palms.json').read_text())
            problem=np.array([int(k)for k,v in report.items() if any('Pinky' in h for h in v['groups'])],int)
            M=a.canonical(m,side+'HandPinky1').astype('f')
            item=hand_patch(a,side,'Pinky',problem,M,w,opt)
            if item is None:continue
            p,keep=item
            F=w[:,p.cols].astype(float)
            grab=np.array([i for i,s in enumerate(l)if s.startswith(('palm2/','latest96/'))])[::20]
            test=np.unique(np.r_[problem,grab,diverse(F,106)])
            reg=np.unique(np.r_[problem,diverse(F,96),grab[::3]])
            work=np.array([i for i,s in enumerate(l)if s.startswith(('test/holdout/','secondary/capture/'))])
            # Increase exposure to demanding curls, retaining open and half-closed hands.
            poses=np.r_[work[::opt.skip],np.tile(problem,opt.boost)]
            check(a,p,M[test],w[test],keep)
            with threadpool_limits(limits=1,user_api='blas'):
                d=solve_pose(a,p,keep,M,w,l,poses,opt)
                if opt.contour:
                    from contour import refine
                    d=refine(a,p,keep,M[test],w[test],d,steps=64)
                dn=normal(a,p.ix,p.faces,M[reg],w[reg],F[reg],d)
            used=(abs(d).max((0,2))>.00012)|(abs(dn).max((0,2))>.00012)
            dest=folder/(opt.dest+'-'+p.id+'.npz')
            np.savez(dest,ix=p.ix[used],rawIndex=a.first[p.ix[used]],names=p.names,p=d[:,used]*.001,n=dn[:,used])
            apply_patch(a,dest)
            check(a,p,M[test],w[test],keep)
            for key,sel in [('grip',grab),('peak',test)]:
                dan=(F[sel]@d.reshape(len(d),-1)).reshape(len(sel),-1,3)
                print(key,'mm',round(float(np.linalg.norm(dan,axis=-1).max()),3),flush=True)
        del a
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src');p.add_argument('dest')
    p.add_argument('--who',nargs='+',default=PAIR)
    p.add_argument('--sides',nargs='+',default=SIDES)
    p.add_argument('--radius',type=float,default=4.4)
    p.add_argument('--energy',type=float,default=5.)
    p.add_argument('--amount',type=float,default=1.)
    p.add_argument('--rest',type=float,default=.85)
    p.add_argument('--guard',type=float,default=30.)
    p.add_argument('--ambient',type=float,default=.088)
    p.add_argument('--ridge',type=float,default=.00009)
    p.add_argument('--skip',type=int,default=5)
    p.add_argument('--boost',type=int,default=3)
    p.add_argument('--all-keys',action='store_true')
    p.add_argument('--contour',action='store_true')
    run(p.parse_args())

