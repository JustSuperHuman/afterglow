"""Rasterize any GLB primitive into its own UV charts. Fields are measured in skin-space mm."""
import math,cv2
import numpy as np
from numba import njit,prange,set_num_threads
from atelier import data,norm,prim
set_num_threads(8)

@njit(cache=True,fastmath=True)
def _scatter(px,f,v,h,w):
    k=v.shape[1]
    out=np.zeros((h,w,k),np.float32)
    valid=np.zeros((h,w),np.uint8)
    for face in f:
        i,j,b=face
        ox,oy=px[i,0],px[i,1]
        dx,dy=px[j,0]-ox,px[j,1]-oy
        ex,ey=px[b,0]-ox,px[b,1]-oy
        det=dx*ey-dy*ex
        if abs(det)<1.e-8: continue
        x0=math.ceil(min(ox,ox+dx,ox+ex)-1e-5)
        y0=math.ceil(min(oy,oy+dy,oy+ey)-1e-5)
        x1=math.floor(max(ox,ox+dx,ox+ex)+1e-5)
        y1=math.floor(max(oy,oy+dy,oy+ey)+1e-5)
        a=ey/det
        r=-ex/det
        c=-dy/det
        s=dx/det
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                u=a*(x-ox)+r*(y-oy);t=c*(x-ox)+s*(y-oy)
                if u>=-.00001 and t>=-.00001 and u+t<=1.00001:
                    yi=y%h;xi=x%w
                    valid[yi,xi]=1
                    for m in range(k):out[yi,xi,m]=(1.-u-t)*v[i,m]+u*v[j,m]+t*v[b,m]
    return out,valid

def raster(uv,f,values,h,w=None):
    if w is None:w=h
    px=uv.astype(np.float64)*[w,h]-.5
    return _scatter(px,np.ascontiguousarray(f,dtype='i'),np.ascontiguousarray(values,dtype='f').reshape(len(px),-1),h,w)

def atlas(g,i,h,w=None,extra=None):
    pos,uv,f=data(g,i)
    v=pos if extra is None else np.column_stack([pos,extra])
    return raster(uv,f,v,h,w)

def gutter(valid,width=18):
    """indices for extending island interiors into the mipmap apron"""
    ny,nx=valid.shape
    masks=(valid==0).astype('uint8')
    d,labels=cv2.distanceTransformWithLabels(masks,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    fringe=np.flatnonzero((d>0)&(d<=width))
    source=np.flatnonzero(valid.ravel())[labels.ravel()[fringe]-1]
    return fringe,source

def dilate(values,edge):
    out=values.reshape(values.shape[0]*values.shape[1],-1)
    out[edge[0]]=out[edge[1]]
    return values

def scale(field):
    du=np.linalg.norm(cv2.Sobel(field[:,:,:3],cv2.CV_32F,1,0,ksize=3,scale=1./8.),axis=2)
    dv=np.linalg.norm(cv2.Sobel(field[:,:,:3],cv2.CV_32F,0,1,ksize=3,scale=1./8.),axis=2)
    return du,dv

@njit(cache=True,fastmath=True,inline='always')
def _hash(x,y,z,seed):
    s=(x*0x1f123bb5+y*0x5422fbbd+z*0x6c8e9cf5+seed*0x34aa8f2d)&0xffffffff
    s=((s^(s>>16))*0x7feb352d)&0xffffffff
    s=((s^(s>>15))*0x846ca68b)&0xffffffff
    s^=s>>16
    return s/2147483648.-1.

@njit(cache=True,fastmath=True,inline='always')
def _field(x,y,z,s):
    i=math.floor(x);j=math.floor(y);k=math.floor(z)
    a=x-i;b=y-j;c=z-k
    a=a*a*(3-2*a);b=b*b*(3-2*b);c=c*c*(3-2*c)
    u=(1-a)*_hash(i,j,k,s)+a*_hash(i+1,j,k,s)
    v=(1-a)*_hash(i,j+1,k,s)+a*_hash(i+1,j+1,k,s)
    w=(1-a)*_hash(i,j,k+1,s)+a*_hash(i+1,j,k+1,s)
    r=(1-a)*_hash(i,j+1,k+1,s)+a*_hash(i+1,j+1,k+1,s)
    return ((1-c)*((1-b)*u+b*v)+c*((1-b)*w+b*r))*2.70

@njit(cache=True,fastmath=True,parallel=True)
def _noise(pts,f,s):
    out=np.empty(len(pts),np.float32)
    for i in prange(len(pts)):
        x=pts[i,0]*f;y=pts[i,1]*f;z=pts[i,2]*f
        # Orthogonal lattice rotation prevents striation parallel to a UV boundary.
        out[i]=_field((2*x+2*y-z)/3,(2*x-y+2*z)/3,(x-2*y-2*z)/3,s)
    return out

def noise(xyz,mm,seed):
    return _noise(xyz.reshape(-1,xyz.shape[-1]),1/mm,seed).reshape(xyz.shape[:-1])

def elevate(n,h,du,dv,scale=1.):
    """Combine micron relief with source tangent normals in place (OpenGL +Y)."""
    sx=cv2.Sobel(h,cv2.CV_32F,1,0,ksize=3,scale=-.125*scale)/np.clip(du,.05,.68)
    sy=cv2.Sobel(h,cv2.CV_32F,0,1,ksize=3,scale=.125*scale)/np.clip(dv,.05,.68)
    for y in range(0,len(n),288):
        sl=slice(y,y+288)
        v=n[sl].astype('f')-127.5
        v[...,2]+=v[...,0]*sx[sl]
        v[...,1]+=v[...,0]*sy[sl]
        n[sl]=np.rint(norm(v)*127.5+127.5).clip(0,255).astype('uint8')
