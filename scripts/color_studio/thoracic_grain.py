"""Separate the old sculpt from the pore and follicle frequency bands.
Build a tangent-space map in the original UV charts for the new pectoral
surface. Keep organic variation and the relief on the centre of the pec.
"""
from silk import *
from field import scale,elevate,raster
from pectoral_skin import band
import argparse

def surface(q,o):
    x,y,z=q.T
    u=np.abs(x+3.6)
    t=1471.-y
    r=np.arctan2(u,z-14.)*57.29578
    side=band(r,29.,42.,94.,125.)*band(t,8.,76.,208.,266.)*step((292.-u)/67.)
    trough=step((u-76.)/57.)*step((257.-u)/40.)*band(t,46.,98.,194.,227.)*step((z-28.)/37.)
    chest=band(t,-6.,60.,204.,239.)*step((z-59.)/49.)*step((218.-u)/46.)
    sternum=step((51.-u)/31.)
    centre=chest*(o.centre+sternum*.16+bell(t-179.,27.)*.162)
    top=band(u,107.,174.,255.,343.)*band(t,-73.,-28.,78.,147.)
    pit=band(t,38.,78.,162.,213.)*band(u,157.,218.,256.,322.)*step((134.-r)/31.)
    back=band(t,66.,109.,291.,332.)*step((253.-u)/75.)*step((-z-3.)/57.)
    wing=back*band(r,91.,120.,156.,175.)
    mask=np.maximum.reduce([side*o.side,trough*o.side,centre,top*o.cap,pit*o.side,wing*o.back,back*.222])
    local=bell(t-130.,13.)*bell(u-114.,16.)*step((z-121.)/27.)
    return (np.minimum(mask,1.)*(1.-.64*local)).astype('f')

def retexture(L,i,o):
    img=pigment(L.g,i,'normal')
    h,w=img.shape[:2]
    p,U,f=data(L.g,i)
    P,valid=raster(U,f,p,h,w)
    edge=gutter(valid,20)
    dilate(P,edge)
    du,dv=scale(P)
    # Slope on the local tangent basis. Subtract only a low-pass response.
    # A short prefilter limits bleeding next to complex islands.
    src=img[:,:,:3].astype('f')-127.5
    slope=src[:,:,1:]/np.maximum(src[:,:,:1],38.)
    low=cv2.GaussianBlur(slope,(0,0),o.radius)
    micro=cv2.GaussianBlur(slope,(0,0),1.86)
    hi=np.clip(slope-micro,-.119,.119)
    mid=np.clip(micro-low,-.026,.026)
    coat=np.zeros((h,w),'f')
    amount=np.zeros_like(coat)
    for y in range(0,h,120):
        sl=slice(y,y+120)
        X,Y,Z=P[sl].transpose(2,0,1)
        use=(valid[sl]>0)&(abs(X)<370.)&(Y>1125.)&(Y<1554.)
        if not use.any():continue
        q=P[sl][use].copy()
        a=surface(q,o)
        amount[sl][use]=a
        cutis=noise(q,.694,177)
        tiny=noise(q,.317,631)
        melanin=.77*noise(q,3.043,7)+.63*noise(q,1.612,32)
        pore=step((cutis+.32*tiny-.73)/1.51)**2
        coat[sl][use]=(.0034*melanin+.0033*tiny+.0038*cutis-.026*pore+.0029*noise(q,.528,358))
    dilate(coat,edge)
    a=amount[:,:,None]
    updated=mix(slope,hi*.79+mid*.38,a)
    # Deposit a common relief field on both sides of the chart transition.
    # Convert the same small height change into slopes in millimetres.
    updated[:,:,1]+=cv2.Sobel(coat,cv2.CV_32F,1,0,ksize=3,scale=-.125*o.grain)*amount/np.clip(du,.08,.88)
    updated[:,:,0]+=cv2.Sobel(coat,cv2.CV_32F,0,1,ksize=3,scale=.125*o.grain)*amount/np.clip(dv,.08,.88)
    region=amount>.0001
    q=updated[region]
    N=norm(np.column_stack([np.ones(len(q),'f'),q]))
    img[:,:,:3][region]=color(N*127.5+127.5)
    dilate(img,edge)
    strong=amount>.83
    print(i,int(region.sum()),'sites, RMS slope in prior groove', np.round([np.sqrt((v[strong]**2).mean()) for v in (slope,updated)],4),flush=True)
    L.add(i,'normal',img,('Thorax' if i==1 else 'Deltoid')+' · microrelief')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source');p.add_argument('dest')
    for k,t in [('centre',.496),('side',1.09),('cap',.762),('back',.658),('radius',7.8),('grain',.89)]:
        p.add_argument('--'+k,type=float,default=t)
    o=p.parse_args()
    L=Layer('mr-color',o.dest,o.source)
    for i in (1,2):
        retexture(L,i,o)
        gc.collect()
    L.save()

