"""Ms Color. Continuous facial pigment, directional fibres, and a matching upper neck tile."""
from dermis import *
from eyes import optical
import gc

def neck(L):
    # 0 is the CC collar. 10 bridges the high-detail head atlas to it.
    skin_tile(L,0)
    h,w=640,4096
    pos,uv,tri=data(L.g,10)
    b=cv2.resize(load(L.source,22),(w,h),interpolation=cv2.INTER_CUBIC)
    r=cv2.resize(load(L.source,23),(w,h),interpolation=cv2.INTER_CUBIC)
    n=np.empty_like(r);n[:]=[255,128,128]
    xyz,valid=raster(uv,tri,pos,h,w)
    edge=gutter(valid,16)
    dilate(xyz,edge)
    relief=paint(xyz,b,r,valid,True,neck=True)
    dilate(relief,edge)
    du,dv=scale(xyz)
    elevate(n,relief,du,dv,.98)
    for img in [b,n,r]:dilate(img,edge)
    L.triple(10,'Nape',n,b,r,.74)
    L.update(10,spec=.624)

def head(L):
    b=load(L.source,18)
    rough=load(L.source,19)
    h,w=b.shape[:2]
    assert h==8192 and w==8192
    points,uv,faces=data(L.g,7)
    # The upper and lower blink lids are given their own atlas in lids.py.
    p,valid=raster(uv,faces,points,h)
    print('valid',valid.sum(),flush=True)
    edge=gutter(valid,12)
    dilate(p,edge)
    relief=paint(p,b,rough,valid,True,True)
    # Direction of growth on the swept-back sections follows the hairline to
    # the knot. Break the periodic spacing at both the curl and strand scales.
    for row in range(0,h,168):
        sl=slice(row,row+168)
        marked=valid[sl].astype(bool)
        color_map=b[sl,:,:3]
        g=rough[sl,:,1]
        marked&=(g>154)
        if not marked.any():continue
        q=np.ascontiguousarray(p[sl][marked])
        x,y,z=q.T
        vals=color_map[marked].astype('f')
        r=g[marked].astype('f')
        region=step((r-154)/18.)*step((y-1550)/48)
        hair=step((74-vals[:,2])/34)*region
        scalp=np.arctan2(x*.98,z+23.+.26*(y-1760.))
        az=np.arctan2((y-1683.)*.81,np.sqrt(x*x+(z-61.)**2))
        flow=scalp+.024*np.sin(4*az+3*scalp)+.092*np.sin(az*2.73)+.012*noise(q,12.15,62)
        turn=np.arctan2(y-1813.,(z-11.)*.86)
        behind=step((y-1778)/32.)
        hue=noise(q,8.52,11)
        v=flow*600.
        t=turn*310.
        weave=1.43*np.sin(v*.29+np.sin(4*az)*3.2)+.96*np.sin(v+3.24*hue)+.48*np.sin(v*1.93+5*az)
        wrap=np.sin(t*1.82+3*hue)+1.24*np.sin(t*.81+11*az)+.57*np.sin(t*2.73+2*hue)
        curl=mix(weave,wrap,behind)
        silk=hair*(.88*curl+.47*noise(q,.71,18)+.58*hue)
        # The little gaps in the rear of the source updo expose its skin-coloured
        # underlay. Tint the embedded back only, excluding ear and hairline margins.
        under=step((35.-z)/41.)*step((y-1620)/53)*region*step((vals[:,2]-51)/32.)
        under*=1.-step((75.-abs(x))/(-16.)+1.)*step((1695-y)/36.)
        shade=23.+silk*2.35
        deep=np.stack([shade+1.,shade,shade],1)
        vals=mix(vals,deep,.85*under[:,None])
        color_map[marked]=color(vals*(1.-.055*hair[:,None])+silk[:,None]*1.87)
        g[marked]=color(mix(r,146.5+3.91*curl+7.85*hue,hair*.85))
        relief[sl][marked]+=silk*.023
    dilate(relief,edge)
    n=np.empty((h,w,3),'uint8');n[:]=[255,128,128]
    # Overlap derivative rows for memory-efficient Sobel without strip boundaries.
    for start in range(0,h,304):
        s0=max(0,start-2);s1=min(h,start+306)
        du,dv=scale(p[s0:s1])
        buf=n[s0:s1].copy()
        buf[:]=[255,128,128]
        elevate(buf,relief[s0:s1],du,dv,1.34)
        n[start:start+304]=buf[start-s0:start-s0+304]
    # Preserve the exact cutout silhouette. Dilate pigment, never alpha.
    channel=b[:,:,3].copy()
    for img in [n,b,rough]:dilate(img,edge)
    b[:,:,3]=channel
    del channel,edge,relief,p,valid
    gc.collect()
    L.triple(7,'Complexion and chignon',n,b,rough,.724)
    L.update(7,spec=.582)
    from lids import lids
    lids(L)

if __name__=='__main__':
    tag=sys.argv[1]
    optical(PAIR[1],'eyes2')
    L=Layer(PAIR[1],tag)
    neck(L)
    head(L)
    L.save()
