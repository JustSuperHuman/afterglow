"""Trace crease shading against the angle-weighted geometric neighborhood."""
from astrawaist_densefinish import *
from smooth_light import face_normal

torch.set_num_threads(2)
set_num_threads(2)


def evaluated(p):
    p.geometric=to_np(face_normal(tensor(p.q),indices(p.full)))
    i,j,k=p.faces.T
    area=np.cross(p.q[:,j]-p.q[:,i],p.q[:,k]-p.q[:,i])
    scale=np.linalg.norm(area,axis=2)
    normal=area/scale[:,:,None].clip(1e-9)
    def summary(N):
        n=norm(N[:,i]+N[:,j]+N[:,k])
        cos=np.sum(normal*n,axis=2)
        B=cos*scale/p.A.numpy()
        return B,cos
    return summary


def trace(a,r,o):
    p=accepted_patch(a)
    rows=chosen_rows(o)
    t=stacked(a,[o.layer]) if o.layer else empty()
    cache=target_fields(a,p,t,True)
    local_pose(a,p,cache,r,rows)
    calc=evaluated(p)
    start,C=calc(p.N)
    physical,Cp=calc(p.geometric)
    J=(p.ft&(start<0.))
    ri,ti=np.where(J)
    for t in np.unique(ti):
        k=np.flatnonzero(J[:,t])
        d=int(np.argmin(start[k,t]))
        i=k[d]
        print('face',t,'events',len(k),'at',p.rows[i],'projected',round(start[i,t],4),
             round(physical[i,t],4),'cos',round(C[i,t],3),round(Cp[i,t],3),
             'vertex mismatch',np.rad2deg(np.arccos(np.sum(
                     p.N[i,p.faces[t]]*p.geometric[i,p.faces[t]],axis=1).clip(-1.,1.))).round(1).tolist(),flush=True)
    for k in (0.,.10,.25,.5,1.):
        N=norm((1.-k)*p.N+k*p.geometric)
        b,c=calc(N)
        print('physical fraction',k,'reverse',int((p.ft&(b<0.)).sum()),
            'created',int((p.ft&(b<0.)&~J).sum()),
            'flat',int((p.ft&(b<.13)).sum()),'cos<.6',int((p.ft&(c<.6)).sum()),flush=True)


if __name__=='__main__':
    ap=parser()
    ap.add_argument('--layer')
    o=ap.parse_args()
    a=ready(o.who,o.reference)
    trace(a,Reader(a,o.timeline),o)
