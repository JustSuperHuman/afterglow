"""Performance knit, compression bands, inset panels and heat-applied brand marks.
Every seam and cuff is specified in millimetres in the neutral mesh's own coordinates.
"""
from atelier import *
from field import raster,dilate,gutter,noise,elevate
from dermis import skin_tile
from scipy.spatial import cKDTree
from color_finish import laplace
from color_maps import nearest

def border(L):
    a=L.base
    a.weld()
    votes=np.zeros(len(a.p))
    marks=[]
    for i in range(4):
        pos,uv,tri=data(a.g,i)
        grid=(load(L.source,i*3+2)[:,:,1]>177).astype('uint8')
        if L.f and i==1:
            grid[633:853,1780:2310]=1
            grid[2880:3032,2450:2570]=1
        sign=sample(grid,uv)>0
        np.add.at(votes,a.welded[a.slice(i)],2.*sign-1.)
        if not sign.any():continue
        ends=np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]])
        l,r=ends[sign[ends[:,0]]&~sign[ends[:,1]]].T
        t=np.full((len(l),1),.5,dtype='f')
        for j in range(9):
            hit=sample(grid,uv[l]+t*(uv[r]-uv[l]))>0
            t+=np.where(hit,1.,-1.)[:,None]*2.**(-j-2)
        marks.append(pos[l]+t*(pos[r]-pos[l]))
    dist=cKDTree(np.vstack(marks)).query(a.p*1000)[0]*np.where(votes>0,1.,-1.)
    lap=laplace(len(a.p),a.edges,1/np.maximum(a.length,.0005))
    for _ in range(5):dist+=.34*(lap@dist)
    return dist[a.welded].astype('f')

def knit(p,d,ink,f):
    x,y,z=p.T
    u=abs(x+(0. if f else 4.5))
    y0=841 if f else 792
    front=64. if f else 29.
    top=step((y-1142.)/33.)
    # Arc length rather than screen-space coordinates keeps the knit bonded to the surface.
    track=np.arctan2(x+(0. if f else 4.5),z-front)
    a=track*(166. if f else 148.)
    waist=step((y-(936 if f else 903))/39)*step((1143-y)/58.)
    rib=step((y-1172.)/36)*step((1296-y)/69)
    width=7.45+22.8*waist+10.65*rib
    roll=step((d+.35)/1.29)
    facing=step((width-d+.72)/1.31)
    trough=bell(d-width,.868)
    welt=bell(d-width+1.3,1.34)
    # Two independent rows of interlocked thread around the garment perimeter.
    run=a+.485*(y-y0)+.431*z
    seam=bell(d-width-1.43,.487)*(.63+.37*np.cos(run*2.09))
    seam+=bell(d-width+2.32,.49)*(.63+.37*np.cos(run*2.09+2.82))
    binding=bell(d-1.57,.586)*(.64+.36*np.sin(run*2.45))
    pleat=step((d-1.4)/1.7)*step((width-d-1.81)/1.1)
    warp=np.cos(5.34*d)*pleat
    # Inset mesh at the outer leg and under the arms. Narrow bonded seam,
    # staggered ventilation holes, low-contrast satin shoulders, ochre bar tack.
    t=step((y-y0)/216)
    frontleg=(85 if f else 71)-44.5*t+6.0*np.sin(3.6*t)
    sideoff=frontleg-(z+3.1*np.sin(.023*y))
    breadth=62.5-27*t
    cr=step((y-1228)/190.)
    bra=94.+25.5*cr-28.*np.sin(cr*3.13)
    delta=mix(sideoff,bra-z,top)
    thickness=mix(breadth,51.+4*cr,top)
    limit=step((u-(106 if f else 84))/27.)*step((d-width-.685)/3.4)*step((1464.-y)/72.)
    channel=np.minimum(delta,thickness-delta)
    inset=step((channel+1.1)/1.7)*limit
    pipe=bell(channel,1.14)*limit
    double=bell(channel+1.97,.58)*limit
    thread=bell(channel-2.57,.45)*(.57+.43*np.cos(y*2.25))*limit
    q=step((channel-3.2)/3.1)*limit
    off=(y-y0)*.355
    row=np.floor(off+.5)
    hx=3.64*((z/3.64+.5*row+.5)%1.-.5)
    hy=(off-row)/.355
    holes=bell(np.hypot(hx,hy),.817)*q
    # A small, matched accent in the same gold used on the headband.
    level=mix(y-y0-33.,y-1277.,top)
    gold=step((1.74-abs(delta-4.85))/1.15)*step((11.9-abs(level+delta*.34))/1.6)*limit
    gold+=step((1.31-abs(delta-9.24))/.89)*step((6.85-abs(level+delta*.34+3.45))/1.59)*limit
    gold=np.minimum(gold,1.)
    # Broad channels in the weave catch distant light. Individual loops resolve up close.
    fine=noise(p,.377,428)
    yarn=noise(p,1.827,230)
    nap=noise(p,16.45,419)
    wave=1.12*np.sin(951.*track+.37*y+.73*np.sin(4.21*y))+.66*np.cos(625.*track-4.05*y)
    wave+=.53*fine+.35*yarn
    knit=wave*(1.-.52*facing)
    compression=step((d-width+1.4)/7.)*step((width+42.-d)/36)
    gathered=np.sin(d*.77+.074*a+.39*nap)*bell(d-width-6.31,6.57)*step((u-24)/44)
    stress=(1.-top)*bell(u-119,56)*step((z-69)/47)*step((d-width)/11)
    folds=(.42*np.sin(.25*y+.087*u+nap*.5)+.58*np.cos(.37*y+.124*u+.94*nap))
    # Seam and fibre relief in actual millimetres, converted with the individual chart scale.
    height=.617*roll+.21*facing-.271*trough+.077*welt+.092*seam+.059*binding+.033*warp
    height+=.032*knit+.022*yarn+.047*nap+.192*pipe-.083*double+.071*thread-.196*holes
    height+=.17*gold+.12*ink+.243*gathered*compression+.176*folds*stress
    height*=step((d+1.28)/1.31)
    tone=26.2+.89*nap+1.18*yarn+3.84*knit+5.92*facing+3.83*warp+5.84*welt-12.8*trough
    tone+=7.12*inset-15.6*holes+5.75*pipe-7.12*double+12.3*thread+15.5*seam+6.35*binding
    tone+=1.35*gathered*compression+2.44*stress*folds
    base=np.stack([tone+5.5+2.*inset,tone+2.2,tone],1)
    base=mix(base,np.array([33.,176.,228.],'f'),gold[:,None])
    base=mix(base,np.array([229.,237.,239.],'f')+(fine*1.52)[:,None],ink[:,None])
    rough=191.+8.12*knit+3.66*nap-17*inset+13*holes-18*pipe+9*double-9.6*seam+6.8*facing-58*ink-47*gold
    return base,rough,height

def textile(L,i,a,valid,n,b,r,sd,edge,du,dv):
    f=L.f
    pos,uv,tri=data(L.g,i)
    field=sd[L.base.slice(i)]
    if field.max()<=0:return
    raw,_=raster(uv,tri,field,len(b))
    d=raw[:,:,0].copy()
    d[valid==0]=-92.
    dilate(d,edge)
    interior=cv2.distanceTransform(valid,cv2.DIST_L2,3)
    d+=step((interior-4.)/31.)*(blur(d,11)-d)
    del interior,raw
    original=r[:,:,1]>171
    ink=np.zeros(valid.shape,'f')
    if f and i==1:
        for box in (np.s_[633:853,1780:2310],np.s_[2880:3032,2450:2570]):
            ink[box]=np.clip((b[box][:,:,0].astype('f')-23.)/206.,0.,1.)
            original[box]=True
        ink=blur(ink,.56)
    clean=cv2.dilate(original.astype('uint8'),np.ones((5,5),'uint8'))==0
    missing=(~clean)&(valid>0)&(d<.86)
    if missing.any():
        pure=(valid>0)&clean&(d<-.91)&(d>-29.)
        if pure.any():
            _,prop=nearest(pure)
            for img in (b,n,r):img[missing]=img.reshape(-1,img.shape[2])[prop[missing]]
            del prop
    height=np.zeros_like(d)
    contact=(d>-5.5)&(valid>0)
    for start in range(0,len(n),128):
        sl=slice(start,start+128)
        ix=contact[sl]
        if not ix.any():continue
        xyz=a[sl,:,:3][ix];dist=d[sl][ix]
        pigment,rough,relief=knit(xyz,dist,ink[sl][ix],f)
        height[sl][ix]=relief
        coverage=step((dist+.254)/.564)
        skin=b[sl,:,:3][ix].astype('f')*(1.-.159*bell(dist,1.39)[:,None])
        b[sl,:,:3][ix]=color(mix(skin,pigment,coverage[:,None]))
        r[sl,:,1][ix]=color(mix(r[sl,:,1][ix].astype('f'),rough,coverage))
    dilate(height,edge)
    cloth=np.full(n.shape,[255,128,128],'uint8')
    elevate(cloth,blur(height,.65),du,dv,1.22)
    fade=step((d+1.74)/2.1)
    for start in range(0,len(n),256):
        sl=slice(start,start+256)
        n[sl]=color(mix(n[sl].astype('f'),cloth[sl].astype('f'),fade[sl,:,None]))
    print('tile',i,'cloth coverage',int(contact.sum()),flush=True)

def nails(L):
    # Soft longitudinal nail ridges and a satin cuticle response.
    n,b,r=L.source_triple(4)
    size=2048
    y,x=np.indices((size,size),dtype='f')
    rng=np.random.default_rng(883)
    broad=cv2.resize(rng.standard_normal((32,78),dtype='f'),(size,size),interpolation=cv2.INTER_CUBIC)
    streak=cv2.resize(rng.standard_normal((37,size),dtype='f'),(size,size),interpolation=cv2.INTER_CUBIC)
    line=np.sin(.354*x+.04*y+.91*broad)*.49+blur(streak,1.76)*.926
    n=normal(.034*streak+.117*line+.68*broad,1.32)
    mr=cv2.resize(r,(size,size),interpolation=cv2.INTER_AREA)
    mr[:,:,1]=color(104+7.7*broad+5.34*line)
    L.triple(4,'Nail plates',n,b,mr,.53)
    L.update(4,spec=.68)

def outfit(who,tag,tiles=None):
    L=Layer(who,tag)
    sd=border(L)
    for i in tiles or ([1,2,3,0] if L.f else [1,2,3]):skin_tile(L,i,sd)
    if not tiles:nails(L)
    L.save()

if __name__=='__main__':
    for who in PAIR if sys.argv[1]=='pair' else [sys.argv[1]]:outfit(who,sys.argv[2],[int(v) for v in sys.argv[3:]])
