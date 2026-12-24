"""Sculpt primary planes before fitting pose-space motion. Dimensions in mm."""
import numpy as np
from scipy.interpolate import RectBivariateSpline

def step(v):
    t=v.clip(0.,1.)
    return t*t*(3.-2.*t)
def g(x,mu,sig):return np.exp(-.5*((x-mu)/sig)**2)
def band(x,a,b,c,d):return step((x-a)/(b-a))*step((d-x)/(d-c))

# The table describes a single continuous sheet of the chest wall. The first
# column seats the sternum. Rows run from the upper fibres down to the ribs.
spans=np.array([0,12,29,52,77,103,127,149,168,187,211],float)
levels=np.array([15,36,60,84,108,126,143,154,165,178,190,205,227],float)
profile=np.array([
 [107,111,113,113,108,102, 97, 94, 91, 90,89],
 [131,136,142,143,140,131,122,112,102, 98,96],
 [145,152,159,162,160,151,140,128,116,107,99],
 [153,162,169,172,170,162,151,138,126,117,106],
 [157,166,172,175,174,167,155,139,121,108,95],
 [157,166,172,175,174,165,151,130,109, 93,77],
 [156,164,169,172,169,158,139,115, 91, 75,58],
 [153,160,165,168,164,150,127,102, 80, 64,49],
 [149,154,157,158,153,138,114, 92, 72, 54,41],
 [147,147,146,145,141,127,105, 85, 65, 42,25],
 [150,152,151,148,139,125,101, 78, 58, 33,14],
 [155,159,158,154,143,127,103, 79, 57, 30,11],
 [160,163,161,155,145,129,103, 76, 54, 28, 9]
],float)
fan=RectBivariateSpline(levels,spans,profile)

def planar(s,base):
    opt=s.o
    origins=s.p
    ref=origins+base
    x,y,z=ref.T
    # Use the intrinsic body coordinates rather than world-space masks
    # on the posed surface. A patch never jumps between adjacent limbs.
    u=np.sqrt((x+3.55)**2+1.1)
    t=-y
    r=np.arctan2(u,z-15.)*57.29578
    side=np.tanh((x+3.55)/14.)
    ax=band(r,34.,53.,104.,132.)*band(t,30.,94.,165.,249.)
    pectoral=band(t,8.,57.,187.,221.)*step((189.-u)/40.)*step((z-48.)/37.)
    # Project along the local normal to the chest plane. Pure depth
    # substitution can wrinkle the curved edge close to the lateral border.
    v=u.clip(0.,211.)
    h=t.clip(15.,227.)
    target=fan.ev(h,v)
    slope=fan.ev(h,v,dy=1)
    drop=fan.ev(h,v,dx=1)
    shift=np.clip(target-z,-19.,19.)*pectoral*opt.plate
    shift/=1.+.65*slope**2+.36*drop**2
    dx=-.65*side*slope*shift
    dy=.36*drop*shift
    dz=shift
    # A broad muscular insertion on the upper arm and the medial border
    # of the deltoid. The deltoid narrows towards its distal insertion.
    cap=band(u,114.,159.,275.,345.)*band(t,-66.,-24.,105.,157.)
    groove=(u-164.-.89*(t-19.))
    front=step((z-14.)/59.)
    line=band(t,-18.,13.,80.,124.)*band(u,98.,152.,251.,298.)
    size=opt.deltoid
    dz+=size*front*(cap*(10.7*g(u,243.,43.)*g(t,19.,43.)-3.5*g(t-90.+.30*(u-226.),0.,10.)*g(u,264.,40.))-6.8*line*g(groove,0.,11.8))
    dy+=size*cap*g(t,-14.,33.)*(6.6*g(u,246.,51.)-2.8*g(u,172.,18.)-3.6*g(u,321.,14.))
    dx+=size*side*cap*(2.6*g(u,243.,45.)*g(t,-13.,46.))
    # Posterior deltoid, shallow glenoid interval and the teres ridge.
    rear=step((-z-30.)/49.)
    dz+=size*rear*cap*(-7.8*g(u,226.,43.)*g(t,27.,32.)+5.5*g(t-78.+.39*(u-177.),0.,11.)*g(u,210.,41.))
    dz+=size*rear*opt.teres*band(t,15.,37.,151.,196.)*band(u,57.,100.,215.,253.)*(
        -6.*g(u,128.,34.)*g(t,78.,27.)+3.6*g(t-103.+.48*(u-125.),0.,9.)*g(u,146.,42.)-6.*g(t-126.+.47*(u-126.),0.,11.8)*g(u,148.,41.))
    # Across the sidewall, a crest sloping into the waist. Sculpt a shallow
    # interval below it for the first three exposed serratus digitations.
    lat=band(t,52.,118.,272.,381.)*band(r,62.,87.,146.,171.)*step((238.-u)/52.)
    latline=r-(94.+.164*(t-153.))
    group=g(t,198.,71.)
    width=opt.wing
    growth=width*lat*(6.2*g(latline,0.,21.)*group+2.1*g(t,263.,41.)-3.5*g(latline,-23.,7.))
    dx+=side*growth*np.sin(np.deg2rad(r))
    dz+=growth*np.cos(np.deg2rad(r))
    dz+=width*rear*band(u,25.,65.,164.,210.)*band(t,72.,135.,249.,331.)*(
        -5.8*g(u-128.+.28*(t-175.),0.,30.)+4.*g(t-179.+.58*(u-92.),0.,13.)*g(u,98.,42.))
    ribs=band(t,136.,183.,268.,330.)*band(r,40.,55.,78.,99.)
    relief=(t+1.62*(r-65.))
    relief=(1.95*g(relief,190.,9.)+2.55*g(relief,224.,10.)+2.1*g(relief,257.,10.)-
        1.7*g(relief,207.,6.5)-1.65*g(relief,240.,6.5))
    dx+=side*opt.serratus*ribs*relief*.89
    dz+=opt.serratus*ribs*relief*.56
    # Smooth superposed primary shapes while leaving the sternum, central
    # back groove and small-scale muscular relief around the waist alone.
    ref=ref+np.stack([dx,dy,dz],axis=1)*s.zone[:,None]
    blend=np.maximum.reduce([ax*.884,pectoral*.49*step((u-7.)/51.),lat*.54,ribs*.36,cap*.26])
    ref+=(s.soft.smooth(ref,opt.buff)-ref)*blend[:,None]*s.zone[:,None]
    sheet=np.maximum.reduce([ax*1.,pectoral*.92*step((u-2.)/32.),lat*.71,ribs*.43,cap*.52])
    s.sheet=sheet*s.zone
    s.cover=np.maximum(s.cover,s.sheet)
    # Taper inside the part of the upper arm that folds back on itself
    # during full protraction. Preserve the outside of the cap.
    loft=step((61.-s.t)/72.)
    edge=step((237.+loft*48.-s.u)/81.)
    halo=step((335.-s.u)/55.)*loft*.76
    grip=np.maximum(edge,halo)
    s.hold=1.-opt.protect*(1.-grip)
    s.cover*=s.hold
    base=(ref-origins)*s.hold[:,None]
    if opt.arc:
        # Round off the transition just beneath the pectoralis insertion.
        # Move a patch with its material landmarks through the whole reach.
        s.fold=band(s.u,89.,134.,186.,221.)*band(s.t,64.,129.,190.,249.)*step((s.z-19.)/56.)
        shape=origins+base
        arc=opt.arc
        c=step((s.z-71.)/68.)*step((205.-s.u)/86.)
        shape[:,2]-=arc*c*(4.25*g(s.t,136.,55.)*g(s.u,78.,56.)+.99*g(s.t,98.,47.))
        shape[:,2]+=arc*c*1.3*g(s.t,67.,32.)
        shape[:,1]+=arc*c*3.8*g(s.u,115.,58.)*g(s.t,160.,54.)
        roundoff=s.soft.smooth(shape,12.4)-shape
        shape+=roundoff*(.90*s.fold*arc)[:,None]
        roundoff=s.soft.smooth(shape,7.5)-shape
        shape+=roundoff*(.86*s.fold*arc)[:,None]
        # Blend the superior and inferior lat into the external oblique.
        low=band(r,67.,88.,137.,155.)*band(s.t,178.,246.,353.,405.)
        shape+=(s.soft.smooth(shape,20.)-shape)*(.81*low*arc)[:,None]
        shape[:,0]+=side*arc*low*(5.6*g(s.t,277.,44.)-2.1*g(s.t,337.,29.))
        s.cover=np.maximum(s.cover,np.maximum(low,s.fold))
        base=shape-origins
        s.trim=(s.soft.smooth(shape,14.)-shape)
    return base

def pose(s,position):
    # Remove the high curvature residual introduced by changing scapular
    # orientation. The rigid part of each motion passes through unchanged.
    o=s.o
    if o.ease==0.:return position
    mask=s.sheet
    smooth=s.soft.smooth(position,18.)
    return position+(smooth-position)*(mask*o.ease)[None,:,None]

def protect(s,M,new,move,R,base):
    o=s.o
    disp=(new-move)*s.hold[None,:,None]
    if o.proximity==0.:return disp
    delta=(R@base[...,None])[...,0]
    for sign,name in [(1.,'Left'),(-1.,'Right')]:
        def joint(tag):
            j=s.a.idx[name+tag]
            return M[:,j,:3,:3]@s.a.jp[j]+M[:,j,:3,3]
        vec=joint('ForeArm')-joint('Arm')
        d=vec/np.linalg.norm(vec,axis=1,keepdims=True)
        # At extremes of protraction or adduction, retain tissue clearance
        # rather than extending the lateral mass towards the humerus.
        forward=step((d[:,2:3]-.25)/.62)
        across=step((.35-sign*d[:,:1])/.47)
        inward=step((.103-sign*d[:,:1])/.37)
        back=step((-.13-d[:,2:3])/.51)
        lateral=step((sign*s.x-34.)/134.)*band(s.t,-31.,39.,206.,278.)
        contact=forward*step((s.z+8.)/76.)+back*step((17.-s.z)/73.)
        risk=(.24*inward+across*(.23+.76*contact)).clip(0.,1.)
        disp-=(disp+delta)*(lateral*o.proximity*risk)[...,None]
    if o.arc:
        q=s.p+base+move+disp
        # Account for joint shear after mixing the bind-space changes.
        # A surface filter operates on differences in curvature, so the
        # neutral pose remains untouched.
        excess=(s.soft.smooth(q,14.)-q)-s.trim
        disp+=excess*(s.fold*o.arc*.92)[None,:,None]
    return disp

def options(p):
    for key,num in [('arc',0.),('protect',0.),('proximity',0.),('teres',1.),('plate',0.),('buff',8.3),('wing',1.),('serratus',1.),('deltoid',1.),('ease',.62)]:
        p.add_argument('--'+key,type=float,default=num)
