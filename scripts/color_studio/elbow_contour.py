"""Shorten the end of the antecubital fold while preserving the olecranon.
Solve the change in material space over different humeral and forearm rolls.
"""
from critical import *
from light_direction import take_data
from section import project
from stance import live
from types import SimpleNamespace
import argparse
def smooth(g,V,steps):
    out=V.transpose(1,0,2).reshape(len(g.indptr)-1,-1)
    for _ in range(steps):out=.19*out+.81*(g@out)
    return out.reshape(V.shape[1],V.shape[0],3).transpose(1,0,2)
def shape(a,p,M,X,o):
    s=Skin(a,p.ix,normals=False)
    g=p.smooth_operator()
    if o.radius:
        # Isotropic local support in millimetres. Average first along the
        # material, then subtract half of the broad curvature term.
        from scipy.spatial import cKDTree
        tree=cKDTree(p.p)
        pair=tree.sparse_distance_matrix(tree,o.radius*2.8,output_type='coo_matrix')
        w=np.exp(-.5*(pair.data/o.radius)**2)
        M0=sparse.csr_matrix((w,(pair.row,pair.col)),shape=pair.shape)
        H=sparse.diags(1./M0.sum(1).A1)@M0
    raw=p.p-a.head(p.side+'ForeArm')*1000.
    sign=1 if p.side=='Left' else -1
    rx,ry,rz=-raw[:,1],-sign*raw[:,0],-raw[:,2]
    moves=[]
    for j in range(0,len(M),32):
        sl=slice(j,j+32)
        m=M[sl]
        b,T,angle=project(a,p,m)
        z=(to_np(s.evaluate(m,X[sl],False)[0])*1000.-b[:,None])@T
        F=to_np(maps(a,m,p.ix))
        bend=step((angle[:,None]-52.)/51.)*(1.-.46*step((angle[:,None]-128.)/26.))
        h=smooth(g,z,o.passes)-z
        if o.radius:
            def soft_shape(v):
                return (H@v.transpose(1,0,2).reshape(p.n,-1)).reshape(p.n,len(m),3).transpose(1,0,2)
            a0=soft_shape(z)
            h=a0-z+o.broad*(a0-soft_shape(a0))
        x,y,u=z.transpose(2,0,1)
        G=lambda t:np.exp(-t*t)
        bell=lambda a,b,c:G(a)*G(b)*G(c)
        # Negative transverse side. The small dimple should blend into the
        # diagonal brachioradialis plane, stopping before the flexor crease.
        lateral=step((-x-8.)/22.)*step((-rx-5.)/19.)
        reach=G((u+40.)/34.)*G((y+5.)/27.)*G((ry-1.)/55.)
        load=bend*reach*lateral
        tip=step((u+93.)/38.)*G((u+34.)/49.)
        axis=norm(np.stack([-np.ones_like(u),np.zeros_like(u),-.49+(.012*(u+44.))],-1))
        along=np.sum(h*axis,-1)
        curve=np.clip(along,-1.64,6.6)
        fill=(o.fill+curve*o.level)*load
        d=axis*fill[...,None]
        d+=o.fair*(h-axis*along[...,None])*(tip*load)[...,None]
        # Encourage a rounded end to the fold. Keep the upper and lower
        # limbs apart at the exact inner fold, which remains unloaded here.
        d[:,:,1]+=o.opening*load*np.tanh((y+5.8-.041*(x+27.))/9.8)*tip
        d[:,:,2]-=o.extend*load*G((u+44.)/18.)
        d[:,:,0]-=o.bone*bend*bell((x+30.)/18.,(y-6.)/16.,(u+22.)/19.)*lateral
        # On the opposing side reduce the small angular shelf before the
        # triceps. Avoid the pressure area where upper and lower skin touch.
        inward=step((x-43.)/21.)*step((rx-33.)/24.)
        wide=G((u+45.)/39.)*G((y+4.)/26.)*G(ry/54.)
        I=norm(np.stack([np.ones_like(u),np.zeros_like(u),-.47+0*u],-1))
        mark=np.clip(np.sum(h*I,-1),-1.65,6.15)
        d+=o.other*(inward*bend*wide)[...,None]*(h*.18+I*(.64*mark+.85)[...,None])
        if o.sail:
            # At flexion the brachioradialis approaches the distal upper arm.
            # Redistribute the bend over the whole radial strip of material,
            # carrying the end of the crease towards the front of the elbow.
            phi=np.degrees(np.arctan2(rx+2.,-rz))
            envelope=G((phi+44.)/36.)*step((-phi+5.)/29.)
            taper=G((ry-1.)/o.fall)
            wt=bend*(envelope*taper)[None,:]
            slip=(.77+.23*step((angle[:,None]-82.)/22.))
            d[:,:,2]-=o.sail*slip*wt
            d[:,:,0]-=o.flank*wt
            # A second shoulder in this curve forms the outer tendon running
            # down the forearm. Keep the ulnar groove and bony tip clear.
            d[:,:,0]-=o.flare*bend*G((phi+51.)/19.)*G((ry+35.)/58.)
            d[:,:,1]+=o.lift*wt*np.tanh((ry+4.)/30.)
            d[:,:,1]+=o.drift*wt
        if o.wrap:
            outside=step((-rx-6.)/22.)*G((rz+28.)/40.)*G((ry-1.)/57.)
            inside=step((rx-30.)/27.)*G((rz+29.)/42.)*G((ry-1.)/59.)
            weight=bend*(outside+.73*inside)[None,:]
            d+=o.wrap*weight[...,None]*h
        d=smooth(g,d,o.rings)
        local=d@T.transpose(0,2,1)
        # Invert the skin rotation for each sample. Columns are fitted in
        # the neutral arm frame so the response follows pronation.
        bind=np.linalg.solve(F,local[...,None])[...,0]
        moves.append(bind*p.mask[None,:,None])
    return np.concatenate(moves)
def run(o):
    a,folder=start(o.who,o.src,o.dest)
    m,w,l=take_data(a,o.cap)
    M0,W0,idx=live(o.bank,a.who)
    M=np.concatenate([m,M0])
    M=a.canonical(M,'Hips').astype('f')
    X=np.concatenate([w,complete_weights(a,M0,W0)]).astype(float)
    n=len(m)
    for side in o.sides:
        p=Patch(a,'Elbow',side)
        local=abs(p.p[:,0])-a.elbow*1000.
        p.mask*=step((141.-abs(local))/42.)
        reduce_patch(p,abs(local)<164.)
        F=X[:,p.cols]
        use=np.unique(np.r_[np.arange(0,n,10),diverse(F[:n],38),n+diverse(F[n:],75)])
        active=F[use]
        desired=shape(a,p,M[use],X[use],o)
        target=desired.reshape(len(use),-1)
        importance=np.where(use<n,1.35,.54)
        weight=active.T*importance[None,:]
        ridge=np.eye(len(p.cols))*o.ridge
        prior=F[n:].T@F[n:]/(len(F)-n)
        d=np.linalg.solve(weight@active+ridge+o.keep*prior,weight@target)
        v=(active@d).reshape(desired.shape)
        for ix in [use<n,use>=n]:
            x=np.linalg.norm(desired[ix],axis=-1)
            y=np.linalg.norm(v[ix],axis=-1)
            print(a.who,side,'workout'if ix[0] else 'stress','intended',np.percentile(x,[98,100]).round(2),
                'fitted',np.percentile(y,[98,100]).round(2),'error',np.percentile(np.linalg.norm((v-desired)[ix],axis=-1),[98,100]).round(2),flush=True)
        dp=d.reshape(len(p.cols),p.n,3).astype('f')
        dn=normal(a,p.ix,p.faces,M[use],X[use],active,dp,weights=importance).astype('f')
        sel=(abs(dp).max((0,2))>.00017)|(abs(dn).max((0,2))>.00011)
        dst=folder/(o.dest+'-'+p.id+'.npz')
        np.savez_compressed(dst,names=p.names,ix=p.ix[sel],rawIndex=p.vertices[sel],p=dp[:,sel]*.001,n=dn[:,sel])
        apply_patch(a,dst)
        print(p.id,'points',sel.sum(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('src');p.add_argument('dest')
    p.add_argument('--who',choices=PAIR,default='mr-color')
    p.add_argument('--cap',default='staged34');p.add_argument('--bank',default='set67')
    p.add_argument('--sides',nargs='+',default=SIDES)
    for k,v in dict(sail=0.,flank=0.,flare=0.,lift=0.,drift=0.,fall=64.,wrap=0.,radius=0.,broad=.43,passes=24,rings=3,fill=1.6,level=1.05,fair=.235,opening=1.35,extend=1.21,
                   bone=1.2,other=1.,ridge=.136,keep=.525).items():
        p.add_argument('--'+k,type=type(v),default=v)
    o=p.parse_args()
    torch.set_num_threads(3);set_num_threads(3)
    with threadpool_limits(limits=1,user_api='blas'):run(o)
