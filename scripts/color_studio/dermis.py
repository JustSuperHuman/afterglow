"""Nonrepeating pigment, roughness, pore and follicle bakes. Source colours stay in sRGB."""
from atelier import *
from field import noise,atlas,gutter,dilate,raster,scale,elevate

def paint(p,base,rough,valid,female,face=False,neck=False):
    # All frequencies are in millimetres on the unrepeated reference surface.
    h,w=base.shape[:2]
    relief=np.zeros((h,w),'f')
    for y0 in range(0,h,192):
        sl=slice(y0,y0+192)
        m=valid[sl].astype(bool)
        if not m.any(): continue
        xyz=np.ascontiguousarray(p[sl,:,:3][m])
        x,y,z=xyz.T
        a=np.abs(x if female else x+4.4)
        b=base[sl,:,:3][m].astype('f')
        r=rough[sl,:,1][m].astype('f')
        red=b[:,2];blue=b[:,0]
        skin=step((red-(58 if female else 94))/(43 if female else 59))*step((red-blue-8)/33.)
        if face and female:
            skin*=step((172-r)/27)
        if neck:skin[:]=1
        # A nested vascular structure, melanin and sparse follicles. Pigment,
        # relief and reflectance occupy related, but non-identical, frequencies.
        tissue=.61*noise(xyz,21.52,91)+.59*noise(xyz,9.8,92)+.43*noise(xyz,4.27,93)
        melanin=.77*noise(xyz,3.043,7)+.63*noise(xyz,1.612,32)
        cutis=noise(xyz,.694,177)
        tiny=noise(xyz,.317,631)
        speck=noise(xyz,.429,48)
        pores=step((cutis+.32*tiny-.73)/1.51)**2
        grain=.53*tiny+.57*speck
        keratin=step((2.02-melanin)/2.11)
        spot=step((.74*noise(xyz,1.05,19)+.51*speck+.28*melanin-1.75)/1.06)
        blush=tissue*.78+.37*melanin
        freckles=1.2
        strength=.86 if female else .67
        oil=0.
        if face:
            front=step((z-(90 if female else 69))/53.)
            cheeks=bell(a-45,32)*bell(y-1655,23)*front
            nose=bell(x+(0 if female else 4),19)*bell(y-1652,36)*front
            brow=bell(a-25,49)*bell(y-1718,27)*front
            lips=bell(a,32)*bell(y-(1613 if female else 1609),11)*front
            chin=bell(a,38)*bell(y-1579,22)*front
            sockets=bell(a-36,24)*bell(y-(1682 if female else 1689),10)*front
            oil=7*brow+14*nose+7*cheeks+13*lips+4*chin
            strength=(.89 if female else .65)*(1.-.75*sockets-.54*lips+.17*nose)
            freckles=.89+1.44*cheeks+.62*nose
            blush+=cheeks*1.69+nose*.81-.29*sockets
        else:
            xarm=np.abs(x)
            knee=bell(y-(464 if female else 485),47)*step((z+28)/75)
            elbow=bell(xarm-(473 if female else 492),56)*step((y-1325)/40)
            palm=step((xarm-(747 if female else 791))/106)
            foot=step((124-y)/85.)
            blush+=.91*knee+.68*elbow+.96*palm+.61*foot
            oil=3.2*knee+3.8*elbow+4*bell(y-1420,119)
            strength=strength*(1.-.45*palm-.52*foot)
        # Modest tonal shifts preserve the artist's tattoos, lips and facial identity.
        tone=(.94*tissue+1.27*melanin+.72*grain-4.5*pores-spot*13.4*freckles)
        if female: tone*=.86
        shift=tone[:,None]+blush[:,None]*np.array([-1.25,-.89,.91],'f')
        if female:
            shift[:,0]-=.6
            shift[:,2]+=.84
        else:
            shift[:,0]-=1.47
            shift[:,2]-=.62
        # Micro-roughness and shallow depressions carry extra information even in
        # otherwise flat colour patches, with less grain at the lips and eyelids.
        microsurface=144.5 if female else 141.2
        gloss=(r*.26+microsurface*.74)-oil+3.45*tissue+3.61*melanin+2.27*grain+12.1*pores
        response=skin*gloss+(1.-skin)*r
        b=b+shift*skin[:,None]
        if face and not female:
            # A close shave, slightly denser from the sideburn to the jaw and under the chin.
            jaw=step((1650.-.60*(55.-np.minimum(55.,a))-y)/20.)*step((y-1522.)/64.)*step((z-40.)/44.)
            jaw*=step((a-18)/20)+step((1594-y)/9)*step((38-a)/20)
            upper=bell(a-13,16)*bell(y-1628,7.8)*step((z-133)/17.)
            corners=bell(a-30,9.5)*bell(y-1615,19)*step((z-107)/29.)
            weight=np.clip(.73*jaw+.94*upper+.43*corners,0.,1.)*skin
            seeds=step((.78*speck+.61*cutis-.77)/1.16)
            b-=(weight*(4.9+21*seeds))[:,None]*np.array([.63,.87,1.04],'f')
            response+=weight*3.1
        rough[sl,:,1][m]=color(response)
        base[sl,:,:3][m]=color(b)
        height=strength*(.0059*melanin+.0041*tissue+.0061*grain-.027*pores-.006*spot+.0025*cutis)
        relief[sl][m]=skin*height
    return relief

def fade(p,valid,base,rough,height):
    # Anchor the clipper fade on the head itself. The cover mesh can then recede
    # into sparse strands without a visible seam or a polygonal bottom edge.
    from scipy.interpolate import PchipInterpolator
    outline=PchipInterpolator([-106,-71,-52,-33,-19,-7,3,16,33,45,54,65,74,85,96,115,145,196],
                        [1557,1560,1564,1579,1612,1651,1671,1689,1698,1695,1681,1666,1679,1702,1722,1738,1749,1749])
    desired=np.zeros(valid.shape,'f')
    for y0 in range(0,len(base),256):
        sl=slice(y0,y0+256)
        m=valid[sl].astype(bool)&(p[sl,:,1]>1548.)
        if not m.any():continue
        xyz=np.ascontiguousarray(p[sl,:,:3][m])
        x,y,z=xyz.T
        u=abs(x+4.8)
        strand=noise(xyz*np.array([1.,.49,1.],'f'),.37,120)
        broad=noise(xyz,1.42,133)
        fiber=step((strand+.115*broad+.68)/1.48)
        d=y-outline(z).astype('f')+.47*broad+.76*strand
        # The ear projects out of the silhouette, independent of the cap.
        ear=step((u-71.)/7.)*step((1711-y)/18.)*step((z+11)/9)*step((62.-z)/12.)
        slope=step((z+39)/42)
        opacity=step((d+2.)/(83.-45*slope))**.67*(1.-ear)
        short=np.clip(.87*opacity+.175*step((d+1.)/19.),0,1)*(1.-ear)
        short*=.77+fiber*.195+.047*broad
        b=base[sl,:,:3][m].astype('f')
        fallback=(1.-step((b[:,2]-74)/75))*step((d+31)/22)*step((20-d)/15)
        b=mix(b,np.array([111.,138.,194.],'f'),fallback[:,None])
        shade=18+9.7*fiber+3.8*broad
        hair=shade[:,None]+np.array([0.,1.5,6.],'f')
        base[sl,:,:3][m]=color(mix(b,hair,short[:,None]))
        original=rough[sl,:,1][m].astype('f')
        rough[sl,:,1][m]=color(mix(original,171.+7.*fiber,short))
        desired[sl][m]=short
        height[sl][m]+=short*(.047*strand+.013*broad)
    return desired

def skin_tile(L,i,sd=None):
    f=L.f
    n,b,r=L.source_triple(i)
    pos,uv,tri=data(L.g,i)
    h,w=b.shape[:2]
    a,valid=raster(uv,tri,pos,h,w)
    edge=gutter(valid,18)
    dilate(a,edge)
    relief=paint(a,b,r,valid,f,face=(i==0 and not f),neck=(i==0 and f))
    if i==0 and not f:
        import brow
        fade(a,valid,b,r,relief)
        brow.style(b,r,relief)
    dilate(relief,edge)
    du,dv=scale(a)
    elevate(n,relief,du,dv,.98 if f else .72)
    if sd is not None:
        from activewear import textile
        textile(L,i,a,valid,n,b,r,sd,edge,du,dv)
    for v in (n,b,r):dilate(v,edge)
    label=('Neck' if f else 'Face','Torso','Arms','Legs')[i]
    L.triple(i,label,n,b[:,:,:3],r,.74 if f else .695)
    L.update(i,spec=.624 if f else .626)

def face_mr(name):
    L=Layer(PAIR[0],name)
    skin_tile(L,0)
    L.save()

if __name__=='__main__':
    face_mr(sys.argv[1])
