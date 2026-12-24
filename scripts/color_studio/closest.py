"""Signed closest surface measurements for rigid attachments over the skinned body.
Vertices, edges and triangular interiors are all considered. Coordinates are in mm.
"""
from collision import Surface,refit,njit,prange,set_num_threads
import numpy as np

@njit(cache=True)
def closest(p,tri,nodes,boxes,point,ans):
    x=point[0];y=point[1];z=point[2]
    k=0
    stack=np.empty(56,np.int32)
    bounds=np.empty(56,np.float64)
    best=1.e20
    n=1;stack[0]=0;bounds[0]=0.
    ux=0.;uy=0.;uz=0.;facing=1.
    while n>0:
        n-=1
        if bounds[n]>=best:continue
        k=stack[n]
        l=nodes[k,0]
        if l:
            for child in (np.int64(l),np.int64(k+1)):
                dx=max(0.,boxes[child,0]-x,x-boxes[child,3])
                dy=max(0.,boxes[child,1]-y,y-boxes[child,4])
                dz=max(0.,boxes[child,2]-z,z-boxes[child,5])
                r=dx*dx+dy*dy+dz*dz
                stack[n]=child;bounds[n]=r;n+=1
            if bounds[n-2]<bounds[n-1]:
                bounds[n-1],bounds[n-2]=bounds[n-2],bounds[n-1]
                stack[n-1],stack[n-2]=stack[n-2],stack[n-1]
            continue
        for j in range(nodes[k,2],nodes[k,2]+nodes[k,3]):
            i1,i2,i3=tri[j]
            ax=p[i1,0]-x;ay=p[i1,1]-y;az=p[i1,2]-z
            bx=p[i2,0]-x;by=p[i2,1]-y;bz=p[i2,2]-z
            cx=p[i3,0]-x;cy=p[i3,1]-y;cz=p[i3,2]-z
            hx=bx-ax;hy=by-ay;hz=bz-az
            vx=cx-ax;vy=cy-ay;vz=cz-az
            aa=hx*hx+hy*hy+hz*hz;ab=hx*vx+hy*vy+hz*vz;bb=vx*vx+vy*vy+vz*vz
            det=aa*bb-ab*ab
            if det<=1.e-12:continue
            u=-(ax*hx+ay*hy+az*hz);v=-(ax*vx+ay*vy+az*vz)
            t=(u*bb-v*ab)/det;w=(v*aa-u*ab)/det
            if t>=0. and w>=0. and w+t<=1.:
                dx=ax+t*hx+w*vx;dy=ay+t*hy+w*vy;dz=az+t*hz+w*vz
                r=dx*dx+dy*dy+dz*dz
            else:
                t=min(1.,max(0.,u/aa));w=min(1.,max(0.,v/bb))
                dx=ax+t*hx;dy=ay+t*hy;dz=az+t*hz
                r=dx*dx+dy*dy+dz*dz
                ex=ax+w*vx;ey=ay+w*vy;ez=az+w*vz
                h=ex*ex+ey*ey+ez*ez
                if h<r:r=h;dx=ex;dy=ey;dz=ez
                hx2=cx-bx;hy2=cy-by;hz2=cz-bz
                t=min(1.,max(0.,-(bx*hx2+by*hy2+bz*hz2)/(hx2*hx2+hy2*hy2+hz2*hz2)))
                ex=bx+t*hx2;ey=by+t*hy2;ez=bz+t*hz2
                h=ex*ex+ey*ey+ez*ez
                if h<r:r=h;dx=ex;dy=ey;dz=ez
            if r<best:
                nx=hy*vz-hz*vy;ny=hz*vx-hx*vz;nz=hx*vy-hy*vx
                best=r
                facing=1. if dx*nx+dy*ny+dz*nz<0. else -1.
                if r<=1.e-11:
                    ux=nx/np.sqrt(det);uy=ny/np.sqrt(det);uz=nz/np.sqrt(det)
                else:
                    a=-facing/np.sqrt(r)
                    ux=dx*a;uy=dy*a;uz=dz*a
    ans[0]=facing*np.sqrt(best);ans[1]=ux;ans[2]=uy;ans[3]=uz

@njit(cache=True,parallel=True)
def evaluate(q,f,nodes,test):
    result=np.empty((len(test),test.shape[1],4),np.float64)
    for b in prange(len(q)):
        boxes=refit(q[b],f,nodes)
        for j in range(test.shape[1]):
            closest(q[b],f,nodes,boxes,test[b,j],result[b,j])
    return result

