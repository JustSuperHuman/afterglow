"""Soft wrist envelope in the palm frame for retargeted motions.
Use distinct radial, ulnar and flexion travel. Separate forearm roll so
that pronating the forearm cannot swap the axes of the carpal envelope.
"""
import numpy as np
from studio import W,PAIR,SIDES,relative,norm,position,rotvec
from shoulder_path import shortest
from grounded import subtree
def attenuate(x,start,span):
    t=np.maximum(0.,x-start)
    return t-np.tanh(t/span)*span
def ease_angle(radius,knee=0.78):
    return 1.-attenuate(radius,knee,1.-knee)/np.maximum(radius,1e-7)
def shape(m,a,side,sign,rules):
    ext,flex,radial,ulnar,slope,edge=rules
    node=a.idx[side+'Hand']
    R=relative(m,node,a.idx[side+'ForeArm'])
    # Pull the shaft into the hand frame. +Y is extension, +Z radial.
    u=sign*R[:,0]
    r=np.maximum(np.linalg.norm(u[:,1:],axis=1),1.e-9)
    phi=np.rad2deg(np.arctan2(r,R[:,0,0]))
    ex,ab=(-u[:,1:]*(phi/r)[:,None]).T
    offset=ab-slope*ex
    # A softly tilted ellipse retains the diagonal wrist motion. There is
    # no hard stop at the boundary, including at the change of direction.
    radius=np.hypot(ex/np.where(ex>0,ext,flex),offset/np.where(offset>0,radial,ulnar))
    scale=ease_angle(radius,edge)
    selected=np.flatnonzero(scale<1.-1.e-7)
    if not len(selected):return 0.
    t=np.deg2rad(phi[selected]*scale[selected])
    p=u[selected]
    aim=np.column_stack((np.cos(t)*sign,p[:,1:]*(np.sin(t)/r[selected])[:,None]))
    straight=np.zeros_like(p);straight[:,0]=sign
    update=shortest(straight,p)@shortest(aim,straight)
    action=m[selected,node,:3,:3]
    turn=action@update@action.swapaxes(1,2)
    pivot=position(m[selected,node],a.jp[node])
    ix=np.asarray(subtree(a,side+'Hand'))
    blocks=m[selected[:,None],ix]
    blocks[:,:,:3,:3]=turn[:,None]@blocks[:,:,:3,:3]
    blocks[:,:,:3,3]=pivot[:,None]+np.einsum('nij,nkj->nki',turn,blocks[:,:,:3,3]-pivot[:,None])
    m[selected[:,None],ix]=blocks
    return phi*(1.-scale)
def apply(a,m,settings,details=False):
    M=m.astype(float)
    for side,sign in zip(SIDES,[1.,-1.]):
        v=shape(M,a,side,sign,settings)
        if details:
            print(a.who,side,'wrist corrections',int((v>.25).sum()),'degrees',np.percentile(v,[50,85,90,95,100]).round(2),flush=True)
    return M

def bank_adjust(o):
    from pose_bank import bank
    from batched_response import coefficients
    from bend_view import ready
    from palms import clusters
    import torch,json
    from collision import set_num_threads
    torch.set_num_threads(4);set_num_threads(6)
    for who in o.who:
        a=ready(who,o.tag)
        m,w,l=bank(a,o.cap)
        rows=np.flatnonzero([s.startswith(('test/holdout/','secondary/capture/'))for s in l])
        M=apply(a,m[rows],o.settings,True)
        m[rows]=M
        w[rows]=coefficients(a,M,14)
        if o.save:
            folder=W/'perform'/'battery'/o.dest
            folder.mkdir(exist_ok=True,parents=True)
            dst=folder/(who+'-long.npz')
            assert not dst.exists()
            np.savez(dst,joints=a.joints,keys=a.names,mat=m,w=w,labels=l)
        if o.verify:
            for side in SIDES:
                tab=clusters(a,side,m,w,l,rows,False)
                (W/'metrics'/f'{who}-{o.dest}-{side}-palms.json').write_text(json.dumps(tab))
        del a
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('dest')
    p.add_argument('--cap',default='take35')
    p.add_argument('--who',nargs='+',choices=PAIR,default=PAIR)
    p.add_argument('--settings',nargs=6,type=float,default=[78.,74.,32.,43.,.162,.78])
    p.add_argument('--verify',action='store_true')
    p.add_argument('--save',action='store_true')
    bank_adjust(p.parse_args())

