"""Paired points on both leaves of a bent joint.
Project opposing triangles along the short axis of the bend at a regular
spacing. Every sample remains attached to its material triangle during a fit.
"""
from studio import *
from numba import njit,prange
from section import project
from domain import Patch

@njit(cache=True,parallel=True)
def surfaces(poses,tri,along,dx,dz,nx,nz):
    h=np.full((len(poses),nx,nz,2),1.e6,dtype=np.float32)
    ids=np.full((len(poses),nx,nz,2),-1,dtype=np.int32)
    bary=np.zeros((len(poses),nx,nz,2,3),dtype=np.float32)
    for row in prange(len(poses)):
        v=poses[row]
        for idx in range(len(tri)):
            a,b,c=tri[idx]
            dist=(along[a]+along[b]+along[c])/3.
            if abs(dist)<6 or abs(dist)>208.:continue
            ax,ay,az=v[a];bx,by,bz=v[b];cx,cy,cz=v[c]
            ax=ax/dx+nx//2;bx=bx/dx+nx//2;cx=cx/dx+nx//2
            az=-az/dz;bz=-bz/dz;cz=-cz/dz
            if max(az,bz,cz)<1 or min(az,bz,cz)>nz:continue
            ux=bx-ax;uz=bz-az;wx=cx-ax;wz=cz-az
            det=ux*wz-uz*wx
            if abs(det)<.003:continue
            k=0 if dist>0 else 1
            for x in range(max(0,int(np.ceil(min(ax,bx,cx)))),min(nx,int(max(ax,bx,cx))+1)):
                for z in range(max(1,int(np.ceil(min(az,bz,cz)))),min(nz,int(max(az,bz,cz))+1)):
                    u=((x-ax)*wz-(z-az)*wx)/det
                    if u<-.0001 or u>1.0001:continue
                    w=(ux*(z-az)-uz*(x-ax))/det
                    if w<-.0001 or u+w>1.0001:continue
                    m=1.-u-w
                    val=(m*ay+u*by+w*cy)*(1.-2.*k)
                    if val>h[row,x,z,k]:continue
                    h[row,x,z,k]=val
                    ids[row,x,z,k]=idx
                    bary[row,x,z,k,0]=m
                    bary[row,x,z,k,1]=u
                    bary[row,x,z,k,2]=w
    return h,ids,bary

def pairs(v,p,along,spacing=5.,depth=5.):
    nx=2*int(np.ceil(95/spacing))+1
    nz=int(np.ceil(188/depth))
    h,ids,bary=surfaces(np.ascontiguousarray(v,'f'),p.faces,along.astype('f'),spacing,depth,nx,nz)
    good=(ids.min(axis=-1)>=0)&(np.abs(h).max(axis=-1)<50.)
    where=np.where(good)
    r,x,z=where
    y=h[where]
    index=p.faces[ids[where]]
    d=(bary[where]*along[index]).sum(axis=-1)
    return r,(x-nx//2)*spacing,z*depth,y.sum(1),y[:,0],index,bary[where],d

def measure(a,p,style,columns,detail=False):
    from section import geometry
    v,labels=geometry(a,p,style,columns)
    d=(p.p-1000*a.head(p.bones[2]))@norm(a.head(p.bones[1])-a.head(p.bones[2]))
    row,x,z,gap,upper,idx,wt,y=pairs(v,p,d,5.,5.)
    off={(PAIR[0],'Elbow'):20,(PAIR[1],'Elbow'):10,(PAIR[0],'Knee'):-5,(PAIR[1],'Knee'):0}[a.who,p.group]
    for r,label in enumerate(labels):
        area=(row==r)&(abs(x-off)<=25)&(abs(y).min(1)>12)&(z<154)
        if not area.any():continue
        print(a.who,p.id,a.tag,label,'pairs',int(area.sum()),'gaps',np.percentile(gap[area],[0,10,50,90,100]).round(1),
              '< 4mm',round(100*np.mean(gap[area]<4),1),flush=True)
        if detail:
            print('z   x  ',*(str(int(i)) for i in np.arange(off-40,off+41,10)))
            for j in range(10,141,10):
                values={x[l]:gap[l]for l in np.where((row==r)&(z==j))[0]}
                if values:print('%3d'%j,'  ',' '.join('%3d'%round(values[i])if i in values else '  -'for i in np.arange(off-40,off+41,10)))
if __name__=='__main__':
    import argparse,torch
    from bend_view import ready
    from numba import set_num_threads
    torch.set_num_threads(5);set_num_threads(8)
    ap=argparse.ArgumentParser()
    ap.add_argument('tags',nargs='+')
    ap.add_argument('--style',default='actual')
    ap.add_argument('--who',choices=PAIR)
    ap.add_argument('--side',choices=SIDES,default='Left')
    ap.add_argument('--groups',nargs='+',default=['Elbow','Knee'])
    ap.add_argument('--columns',type=int,nargs='+',default=[2,3,4,5])
    ap.add_argument('--detail',action='store_true')
    opt=ap.parse_args()
    for who in ([opt.who] if opt.who else PAIR):
        for tag in opt.tags:
            a=ready(who,tag)
            a.tag=tag
            for group in opt.groups:measure(a,Patch(a,group,opt.side),opt.style,opt.columns,opt.detail)
            del a
