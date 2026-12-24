"""Broaden the medial trough between the erectors, retaining both muscular crests."""
import argparse
import gc

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from astrawaist_plate import BASE
from clay import vertex_normals
from studio import PAIR, norm, step
from touch_up import start


def posterior(a, factor=1.):
    mr = a.who == PAIR[0]
    x,y,z=a.p.T*1000.
    u=abs(x)
    lo=a.hy*1000.+(71. if mr else 144.)
    hi=a.hh*1000.+(7. if mr else -181.)
    # Interpolate a height field over the posterior projection, avoiding a
    # bias towards dense centreline vertices or longitudinal fabric folds.
    sample=(u<115.)&(y>lo-49.)&(y<hi+49.)&(z<(2. if mr else 40.))
    xy=np.c_[x[sample],y[sample]]
    gx=np.arange(-95.,96.)
    gy=np.arange(np.floor(lo-24.),np.ceil(hi+25.))
    surface=LinearNDInterpolator(xy,z[sample])
    h=surface(gx[None,:],gy[:,None])
    if not np.isfinite(h).all():
        X,Y=np.meshgrid(gx,gy)
        holes=~np.isfinite(h)
        h[holes]=z[sample][cKDTree(xy).query(np.c_[X[holes],Y[holes]])[1]]
    # Smooth across the spinous line and feather towards the paired ridges.
    # The back's longitudinal curve and the lateral profile stay in place.
    broad=gaussian_filter(h,(1.8,16.2 if mr else 13.2))
    detail=gaussian_filter(h,(1.8,1.45))
    shift=broad-detail
    lower=step((y-lo)/(44. if mr else 41.))
    upper=step((hi-y)/(55. if mr else 40.))
    lateral=step((50.-u)/35.)
    influence=lower*upper*lateral*sample
    core=np.flatnonzero(influence>1.e-6)
    coords=np.vstack([y[core]-gy[0],x[core]-gx[0]])
    delta=map_coordinates(shift,coords,order=3,mode='nearest')
    # Maintain fullness where the two ridges turn laterally.
    delta=np.minimum(delta,0.)+.52*np.maximum(delta,0.)
    dp=np.zeros_like(a.p)
    dp[core,2]=influence[core]*delta*factor*(.93 if mr else .66)*.001
    n0=vertex_normals(a.p,a.f)
    n1=vertex_normals(a.p+dp,a.f)
    author=a.N[a.first]
    dn=norm(author+n1-n0)-author
    mask=sample&(u<64.8)&(y>lo)&(y<hi)
    dn[~mask]=0.
    ids=np.where((np.abs(dp).max(1)>1.e-8)|(np.abs(dn).max(1)>1.e-5))[0]
    assert (mask[ids]).all()
    print(a.who,'points',len(ids),'movement mm',(np.percentile(dp[ids,2],[0,10,50,90,100])*1000.).round(3),
          'peak normal angle',np.round(np.degrees(2.*np.arcsin(.5*np.linalg.norm(dn[ids],axis=1).max())),2))
    # Measure the actual trough depth over a 60 mm chord.
    rows=np.arange(np.ceil(lo/20.)*20.,hi,20.)
    h2=LinearNDInterpolator(xy,z[sample]+1000.*dp[sample,2])
    def table(S):
        q=S(np.array([-30.,0.,30.])[None],rows[:,None])
        return q[:,1]-.5*(q[:,0]+q[:,2])
    print(np.c_[rows,table(surface),table(h2)].round(2),flush=True)
    empty=np.empty((0,len(ids),3),'f')
    return dict(ix=ids,rawIndex=a.first[ids],names=np.empty(0,'U'),
                p=empty,n=empty,baseP=dp[ids].astype('f'),baseN=dn[ids].astype('f'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dest')
    parser.add_argument('--src',default='base')
    parser.add_argument('--who',choices=PAIR)
    parser.add_argument('--factor',type=float,default=1.)
    opt=parser.parse_args()
    assert opt.dest.startswith('waistAstra')
    for who in ([opt.who] if opt.who else PAIR):
        a,folder=start(who,BASE[who] if opt.src=='base' else opt.src,opt.dest)
        np.savez_compressed(folder/(opt.dest+'-Back.npz'),**posterior(a,opt.factor))
        del a
        gc.collect()
