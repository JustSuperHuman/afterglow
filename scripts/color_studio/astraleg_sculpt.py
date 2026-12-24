"""Anatomical relief on the Color shins and feet.

All quantities in this file are in mm until sparsification. The treatment uses
the existing knee, ankle and toe keys. Each new displacement is recorded once
per welded vertex and carried back through the material transfer tool.
"""
from astraleg_views import (argparse, BASE, CAP, PAIR, SIDES, SOURCES, W, Skin,
                            clips, gallery, gc, norm, np, ready, to_np, torch)
from domain import Patch
from fit import apply_patch
from motion import helper_rotations,hinges
from pose_bank import bank
from rig import control_names
from section import project
from studio import dual_skin, mul3, quat, step, tensor, unit
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.interpolate import PchipInterpolator
import time
import json


def dot(x,y):
    return (x*y).sum(-1)


def bell(*v):
    return np.exp(-sum(t*t for t in v))


def axis(x,y,z):
    return np.stack(np.broadcast_arrays(x,y,z),-1)


def bounded(x,left,right,feather):
    return step((x-left)/feather)*step((right-x)/feather)


def heat(p,f,radius):
    """A screened cotangent solve. Two passes remove only the short wavelengths."""
    count=len(p)
    i,j,k=f.T
    t=np.cross(p[j]-p[i],p[k]-p[i])
    area=np.linalg.norm(t,axis=1).clip(.01)
    mass=sum(np.bincount(u,area,minlength=count) for u in f.T)/6
    mass=mass.clip(.2)
    e=np.concatenate([f,np.roll(f,-1,1),np.roll(f,-2,1)],0)
    i,j,k=e.T
    cot=dot(p[i]-p[k],p[j]-p[k])/np.tile(area,3)
    A=sparse.csr_matrix((.5*cot,(i,j)),shape=(count,count))
    A=A+A.T
    L=sparse.diags(A.sum(1).A1)-A
    solver=splu((sparse.diags(mass)+L*(radius**2)).tocsc())
    def apply(q):
        y=q.reshape(-1,count,3).transpose(1,0,2).reshape(count,-1)
        x=solver.solve(y*mass[:,None])
        return x.reshape(count,-1,3).transpose(1,0,2).reshape(q.shape)
    return apply


def surface(vertices,faces):
    v=tensor(vertices)
    i,j,k=torch.as_tensor(faces,dtype=torch.int64).T
    cross=torch.linalg.cross(v[...,j,:]-v[...,i,:],v[...,k,:]-v[...,i,:])
    normal=torch.zeros_like(v)
    for u in (i,j,k):normal.index_add_(-2,u,cross)
    return to_np(unit(normal))


def pose_map(a,ids,m,w):
    """The actual dual/linear blend and affine map used by studio.Skin."""
    raw=a.first[ids]
    T=dual_skin(tensor(m[...,:3,:]),tensor(quat(m[...,:3,:3])),
                torch.as_tensor(a.J[raw].astype(np.int64)),tensor(a.W[raw]),tensor(a.D[raw]))
    fields=a.morphs('POSITION')[:,ids]
    cols=np.where(np.any(fields,axis=(1,2)))[0]
    delta=(tensor(w[:,cols])@tensor(fields[cols].reshape(len(cols),-1))).reshape(len(m),-1,3)
    points=tensor(a.p[ids])+delta
    return to_np(T[...,:3]),to_np(mul3(T[...,:3],points)+T[...,3])*1000.


def mapping(ids,n):
    lut=np.full(n,-1)
    lut[ids]=np.arange(len(ids))
    return lut


def submesh(mask,faces):
    ids=np.flatnonzero(mask)
    tri=mapping(ids,len(mask))[faces[mask[faces].all(1)]]
    return ids,tri


def inverse(R):
    t=R.swapaxes(-1,-2)
    return np.linalg.solve(t@R+np.eye(3,dtype='f')*.0015,t)


def transform(R,x):
    return np.einsum('...ij,...j->...i',R,x)


def normal_poses(a,side,names):
    """Use hinge keys, the production clips, and angularly diverse other takes."""
    stops=[int(k.split('Knee')[-1]) for k in names if k.startswith('Bend')]
    angles=sorted(set(stops+[8.,25.,39.,54.,73.,91.,105.,121.,130.,147.,154.]))
    m0=helper_rotations(a,hinges(a,angles,'Knee'),a.profile)
    m=[a.bind(),m0]
    w=[np.zeros((1,len(a.names))),np.stack([a.weights(row)for row in m0])]
    importance=[0.]+[.8]*len(m0)
    for slug,mat,coefs in clips(a):
        ids=[0,14,19,24,29,35,40,48,59] if slug in ('squat','lunge','switch') else [1,30,59]
        m.append(mat[ids])
        w.append(coefs[ids])
        importance.extend([1.35]*len(ids))
    mat,coefs,_=bank(a,'pathTrialJ')
    X=coefs[:,[a.names.index(name) for name in names]].astype(float)
    dist=np.full(len(mat),1.e6)
    ids=[]
    j=int(np.argmax(dot(X,X)))
    for k in range(76):
        ids.append(j)
        dist=np.minimum(dist,dot(X-X[j],X-X[j]))
        j=int(dist.argmax())
    m.append(mat[ids]);w.append(coefs[ids])
    importance.extend([.27]*len(ids))
    M=np.concatenate(m)
    return a.canonical(M,side+'Leg'),np.concatenate(w),np.array(importance)


def normal_fit(a,b,delta):
    # Keep the original custom normals, including any intentional deviations
    # from the geometric normal. Regress only the geometric difference.
    moved=np.any(np.abs(delta)>.00002,axis=(0,2))
    zone=moved.copy()
    for _ in range(2):
        zone[np.unique(b.f[zone[b.f].any(1)])]=True
    ix,f=submesh(zone,b.f)
    ids=b.ids[ix]
    m,w,imp=normal_poses(a,b.side,b.names)
    drivers=w[:,b.cols]
    diff=[]
    for begin in range(0,len(w),12):
        sl=slice(begin,begin+12)
        R,q=pose_map(a,ids,m[sl],w[sl])
        dx=delta[0,ix]+(drivers[sl].astype('f')@delta[1:,ix].reshape(len(b.names),-1)).reshape(q.shape)
        posed=q+transform(R,dx)
        T=inverse(R)
        diff.append(norm(transform(T,surface(posed,f)))-norm(transform(T,surface(q,f))))
    data=np.concatenate(diff)
    result=np.zeros_like(delta)
    result[0,ix]=data[0]
    # Squats couple ankle and knee angles. Do not let that correlation
    # introduce a knee-controlled highlight on a toe (or the reverse).
    # Fit each overlapping neighbourhood using only the local joint drivers.
    y=b.p[ix,1]
    forward=b.dz[ix]
    knee=step((y-148.)/42.)
    upper=step((y-416.)/48.)
    midfoot=step((forward+109.)/32.)*step((135.-y)/46.)
    digits=step((forward-2.)/26.)
    fields=[(('Knee',),upper),
            (('Knee','Ankle'),knee*(1.-upper)),
            (('Ankle',),(1.-knee)*(1.-midfoot)),
            (('Ankle','Toes'),midfoot*(1.-digits)),
            (('Toes',),digits)]
    alpha=np.array([.025 if n.startswith('Bend') else .074 for n in b.names])
    for groups,amount in fields:
        active=np.flatnonzero(amount>0.)
        if not len(active):continue
        cols=np.asarray([j for j,n in enumerate(b.names) if any(k in n for k in groups)])
        F=drivers[:,cols]
        lhs=F.T*imp[None]
        pinv=np.linalg.solve(lhs@F+np.diag(alpha[cols]),lhs)
        change=(data[:,active]-data[0,active]).reshape(len(m),-1)
        responses=(pinv.astype('f')@change).reshape(len(cols),len(active),3)
        result[np.ix_(1+cols,ix[active])]+=responses*amount[None,active,None]
    return result


class Leg:
    def __init__(self,a,side):
        self.side=side
        self.s=1 if side=='Left' else -1
        self.male=a.who==PAIR[0]
        self.names=sum((control_names(a,g,side) for g in ('Knee','Ankle','Toes')),[])
        self.cols=[a.names.index(k)for k in self.names]
        self.stops=[int(k.split('Knee')[-1]) for k in self.names if k.startswith('Bend')]
        active=((a.p[:,0]*self.s>.001)&(a.p[:,1]<a.knee+.21)
               &(a.first>=a.offsets[1])&(a.first<a.offsets[4]))
        self.ids,self.f=submesh(active,a.f)
        self.p=a.p[self.ids]*1000
        self.ref=surface(self.p,self.f)
        self.foot=a.head(side+'Foot')*1000.
        self.knee=a.head(side+'Leg')*1000.
        self.toe=a.head(side+'ToeBase')*1000.
        self.x,self.y,self.z=((self.p-self.foot)*[self.s,1,1]).T
        self.d=self.p[:,1]-self.knee[1]
        self.h=self.y/(self.knee[1]-self.foot[1])
        self.dz=self.p[:,2]-self.toe[2]
        # Guard support points, nail plates and proximal parts that overlap
        # other authors' sculpts. Even a full bend stays inside this domain.
        nail=a.p[(a.p[:,1]<.090)&(a.p[:,0]*self.s>0)&
                 (a.first>=a.offsets[4])&(a.first<a.offsets[5])]*1000
        near=cKDTree(nail).query(self.p)[0]
        self.fade=(step((self.p[:,1]-5.5)/10.)*step((near-2.4)/5.6)
                   *step((108.-self.d)/50.))
        self.delta=np.zeros((len(self.names)+1,len(self.p),3))

    def add(self,delta,name=''):
        i=1+self.names.index(name) if name else 0
        self.delta[i]+=delta

    def gain(self,shape):
        return 'Response'+self.side+shape

    def hinge(self,angle):
        return 'Bend'+self.side+'Knee'+str(angle)


def calf_section(b):
    # Measured transverse midpoints, relative to each ankle. The two original
    # scans have different sagittal offsets and shafts of different curvature.
    heights=[0,32,60,98,151,202,246,278,310,342,374,404,431,460,508]
    if b.male:
        cx=[-12,-8,-5,-2,2,2,0,-3,-3,-3,-3,-2,-5,-7,-10]
        cz=[19,13,11,8,3,1,-3,-7,-8,-7,-2,10,24,36,37]
    else:
        cx=[-3,2,2,7,11,12,11,10,8,7,8,6,0,-6,-9]
        cz=[21,19,14,6,-6,-13,-23,-28,-33,-36,-38,-37,-31,-22,-10]
    u=b.x-PchipInterpolator(heights,cx)(np.clip(b.y,0,508))
    w=b.z-PchipInterpolator(heights,cz)(np.clip(b.y,0,508))
    angle=np.degrees(np.arctan2(u,w))
    direction=norm(.67*b.ref+.33*norm(axis(b.s*u,0,w)))
    return angle,direction


def calf(b):
    h=b.h
    th,axis0=calf_section(b)
    def arc(c):
        return (th-c+180.)%360.-180.
    def strip(c,w,x,y):
        return bell(arc(c)/w,(h-x)/y)
    # A broad medial gastrocnemius reaches lower and narrows towards the
    # common tendon. A shorter lateral belly leaves the soleus visible.
    medial=-142.-28.*(.65-h)
    lateral=143.+45.*(.69-h)
    heads=3.7*strip(medial,36.,.621,.154)+2.9*strip(lateral,34.,.67,.14)
    divide=.79*strip(177.+14.*(.69-h),13.,.679,.149)
    bevel=(1.31*strip(medial+3.,34.,.437+.0012*arc(medial),.074)
          +1.01*strip(lateral-3.,34.,.503-.00125*arc(lateral),.082))
    edge=.82*strip(-102.-27.*(.63-h),14.,.592,.124)+.9*strip(106.,14.,.652,.163)
    rear=(heads-divide-bevel-edge)*bounded(h,.26,.946,.146)
    # The anterior crest is a shallow S above a broad, nearly planar medial
    # tibial surface. The tibialis anterior tapers to a tendon on its outer edge.
    crest=-10.-11.*step((.46-h)/.27)+6.*step((h-.61)/.23)
    shin=1.45*strip(crest,12.5,.54,.261)-.69*strip(crest-19.,20.,.53,.24)
    ta=crest+30.-11.*step((.49-h)/.22)
    front=2.24*strip(ta,20.,.641,.22)-.52*strip(ta+22.,11.,.59,.20)
    front+=.88*strip(ta+40.,18.,.63,.242)
    front+=1.47*strip(82.+17.*(.73-h),16.,.674,.177)
    front-=.89*strip(68.+12.*(.68-h),10.,.615,.193)
    front+=.65*strip(16.-32.*(.44-h),14.,.322,.16)
    shin=(shin+front)*bounded(h,.113,.945,.167)
    soleus=(1.57*strip(-119.,23.,.396,.145)+1.84*strip(116.,25.,.432,.159)
            +.74*strip(86.,18.,.375,.18)-.79*strip(94.,12.,.504,.173))
    soleus*=bounded(h,.075,.781,.141)
    scale=1. if b.male else .78
    b.add((scale*(rear+shin+soleus))[:,None]*axis0)
    # Transfer bulk to the visible sides while the deep flexion keys carry
    # the already fitted contact surfaces at the back of the knee.
    posterior=step((abs(th)-68.)/49.)*step((h-.24)/.18)
    for stop in b.stops:
        transfer=step((stop-19.)/66.)
        swell=step((stop-24.)/76.)*(1.-step((stop-130.)/28.))
        side=(strip(89.,28.,.585,.19)+strip(-91.,28.,.554,.205))*bounded(h,.186,.95,.15)
        response=(.79*side*swell-rear*transfer-soleus*posterior*step((stop-70.)/65.))
        b.add((scale*response)[:,None]*axis0,b.hinge(stop))
    # Positive plantarflexion shortens and widens the distal calf. Keep this
    # response away from the thigh contact patch in the tucked poses.
    effort=(.94*strip(-111.,34.,.38,.143)+1.03*strip(116.,34.,.389,.17)
            -.47*strip(15.,24.,.571,.22))*bounded(h,.108,.791,.17)
    effort*=1.-posterior*.9
    b.add((scale*effort)[:,None]*axis0,b.gain('AnkleFlex'))


def hinge_sculpt(a,b,fine=False):
    p=Patch(a,'Knee',b.side)
    use=(p.p[:,1]>b.knee[1]-218.)&(p.p[:,1]<b.knee[1]+191.)
    idx,f=submesh(use,p.faces)
    ids=p.ix[idx]
    dest=mapping(b.ids,len(a.p))[ids]
    assert (dest>=0).all()
    m=np.concatenate([a.bind(),helper_rotations(a,hinges(a,b.stops,'Knee'),a.profile)])
    w=np.stack([a.weights(t)for t in m])
    R,pts=pose_map(a,ids,m,w)
    origin,frame,ang=project(a,p,m)
    q=(pts-origin[:,None])@frame
    X,Y,Z=q.transpose(2,0,1)
    x,y,z=(q[0]).T
    male=b.male
    angle=ang[:,None]
    load=step((angle-12.)/99.)
    front=step((z-(44. if male else -8.))/29.)
    back=step(((-2. if male else -47.)-z)/23.)
    cuff=step((abs(x)-31.)/23.)
    side=cuff*bell((z-(22. if male else -29.))/45.)
    # Let the original pressure fit own both sides of the fold once bent.
    contact=step(((31. if male else -10.)-z)/35.)
    protect=1.-contact*step(angle/49.)
    weight=step((y+147.)/65.)*step((121.-y)/43.)
    # Plane out clumps and scan chatter at the patella, condyles and fossa.
    # Smooth in the bent geometry before returning to the skinned basis.
    # The right transverse coordinate is mirrored into the same lateral
    # convention as the left. Restore outward winding after the reflection.
    N=surface(q,f)*b.s
    smooth=heat(q[0],f,11.8)
    low=smooth(q)
    residual=low-q-smooth(low-q)
    normal=norm(.31*N+.69*smooth(N))
    fair=dot(residual,normal)
    strength=(.89*front+.72*side+.97*back+.23).clip(0.,1.06)*protect
    strength*=.67+.33*bell((y-4.)/97.)
    relief=fair*strength
    # A gently flattened shield with broader upper facets. The centre
    # descends relative to the femur as the skin slides over its front.
    dx=X-((-7.2 if male else 2.)+(.044 if male else .027)*(13.-Y))
    dy=Y-((24.-18.*load)if male else (30.-14.*load))
    u=dx+.063*dy
    v=dy-.047*dx
    height=24.4 if male else 23.5
    width=18.+8.5*step((v+25.)/40.)
    cap=np.exp(-((u/width)**2+(v/height)**2)**1.37)
    top=bell(u/22.,(v-31.)/12.)
    ligament=bell((u+.06*(v+34.))/12.,(v+41.)/23.)
    notch=bell((abs(u)-22.)/11.,(v+31.)/20.)
    tubercle=bell((u-2.)/15.,(v+64.)/16.)
    amount=(1.84+1.25*load)*cap-.61*top
    amount+=(.39+.65*load)*ligament-.29*notch+.71*tubercle
    # Ease the central, vertical spike into the broader patellar plane.
    amount-=bell(u/11.,(v-1.)/31.)*(.78+.48*load)
    amount-=.55*bell((abs(u)-31.)/12.,(v-5.)/21.)
    relief+=amount*front*(1. if male else .895)
    fossa=bell((x-(0. if male else 3.))/25.,(y+2.)/22.)
    tendon=bell((abs(x)-32.-.15*y)/15.,(y-27.)/40.)
    relief+=(.82*fossa+.83*tendon)*back*(1.-step(angle/48.))
    move=normal*relief[...,None]
    # A hard medial corner appears under load, particularly on Ms. Broaden
    # its silhouette by moving the whole edge in the transverse direction.
    if not male:
        inside=bell((X+59.)/29.,(Y-8.)/22.,(Z+17.)/39.)
        blend=bell((X+57.)/26.,(Y-26.)/19.,(Z+30.)/33.)
        outside=bell((X-60.)/24.,(Y-6.)/22.,(Z+24.)/34.)
        deep=load*(.39+.61*step((angle-49.)/82.))
        move[...,0]+=deep*(9.3*inside-1.48*blend-2.02*outside)
        move[...,2]-=deep*2.25*inside
        if fine:
            # Carry the breadth of the medial condyle across the tilted
            # line of the joint in the last third of flexion.
            edge=bell((X+64.)/21.,(Y-12.5+.23*(Z+29.))/10.5,(Z+30.)/27.)
            dome=bell((X+57.)/24.,(Y-26.+.18*(Z+21.))/12.5,(Z+22.)/28.)
            move[...,0]+=deep*step((angle-76.)/46.)*(1.86*edge-.83*dome)
    else:
        inside=bell((X+63.)/21.,(Y-5.)/20.,(Z-20.)/35.)
        move[...,0]+=load*1.93*inside
    dv=transform(inverse(R),move@frame.swapaxes(-1,-2))*weight[None,:,None]
    b.delta[0,dest]+=dv[0]
    for i,stop in enumerate(b.stops):
        b.delta[1+b.names.index(b.hinge(stop)),dest]+=dv[i+1]-dv[0]


def ankle(b,fine=False):
    x,y,z=b.x,b.p[:,1],b.z
    male=b.male
    scale=1. if male else .83
    # Heel, Achilles and the small hollows between tendon and malleoli.
    # The two scans differ in the ankle offset relative to the skeleton.
    track=PchipInterpolator([20.,55.,86.,136.,184.,247.],
          [-9.,-10.,-10.,-6.,-1.,3.] if male else [0.,-.4,-2.,3.,8.,13.])
    a=x-track(np.clip(y,20.,247.))
    rear=step((5.-z)/22.)*step((251.-y)/61.)
    taper=step((y-31.)/46.)
    cord=bell(a/(10.+3.*step((y-128.)/68.)),(y-118.)/85.)*taper
    notch=bell((abs(a)-15.)/8.4,(y-112.)/59.)*taper
    cradle=bell(a/24.,(y-33.)/21.)-.53*bell(a/18.,(y-57.)/16.)
    tendon=(1.54*cord-1.68*notch+1.42*cradle)*rear
    # The fibular tip sits lower and posterior to the tibial prominence.
    # Reduce fullness just above it, letting the underlying ridge continue up.
    u=x-(1. if not male else -8.)
    t=y-(84. if male else 81.)
    c=z-(10. if male else 14.)+.22*t
    outer=step((u-13.)/15.)
    inner=step((-u-13.)/15.)
    fibula=outer*(2.69*bell(c/16.,t/19.)-1.22*bell((c-1.)/19.,(t-26.)/19.)
                 -.81*bell((c+16.)/12.,(t+11.)/19.)+.95*bell((c+1.)/11.,(t-45.)/42.))
    tibia=inner*(1.83*bell((z-25.)/17.,(t-17.5)/19.)
                -.98*bell((z-9.)/13.,(t-6.)/22.)+.79*bell((z-19.)/14.,(t-53.)/37.))
    # Extensor tendons and the inclined retinaculum, avoiding the horizontal
    # scan crease. Follow the course of tibialis anterior to the medial foot.
    anterior=step((z-19.)/28.)*bounded(y,40.,226.,34.)
    ta=x-((-17. if male else -11.)+.129*(y-89.)-.29*(z-58.))
    tendon_ta=bell(ta/8.6,(y-103.)/79.)
    ext=bell((ta-15.)/7.8,(y-89.)/48.)
    bridge=bell((y-86.+.126*x)/11.,ta/27.)
    raised=(1.27*tendon_ta+.78*ext+.57*bridge)*anterior
    complete=tendon+scale*(fibula+tibia+raised)
    # Blend the original scan ridges over a small scale without rounding
    # out the two bony landmarks or the calcaneal pad.
    ids,f=submesh((y<272.)&(z<142.),b.f)
    smooth=heat(b.p[ids],f,6.8)
    q=b.p[ids]
    low=smooth(q)
    fair=dot(low-q-smooth(low-q),b.ref[ids])
    mask=bounded(y,20.,197.,38.)*step((118.-z)/46.)
    complete[ids]+=fair*mask[ids]*(.54+.35*anterior[ids])
    if fine and male:
        # The male scan has a flat spot between two horizontal rings near
        # the bottom of the anterior shin. Continue the vertical tendon
        # contours across that interruption.
        high=heat(q,f,14.3)
        roll=high(q)
        residual=dot(roll-q-high(roll-q),b.ref[ids])
        band=bell((y-107.)/21.)*step((z-10.)/27.)
        complete[ids]+=.72*band[ids]*(residual-.56*fair)
    b.add((complete*bounded(y,6.,267.,24.))[:,None]*b.ref)
    flex=.37*rear*cord-.42*anterior*tendon_ta-.32*scale*(fibula+tibia)
    b.add((flex*bounded(y,15.,251.,39.))[:,None]*b.ref,b.gain('AnkleFlex'))


def foot(b):
    x,y,z=b.x,b.p[:,1],b.z
    male=b.male
    # Match the five digital rays of each mesh. Taper the raised planes
    # well before the nail plates. No direct change to the weight-bearing sole.
    u=x-(0. if male else 3.4)
    d=z-(0. if male else 4.2)
    top=step((b.ref[:,1]-.10)/.62)*step((107.-y)/39.)*step((d-50.)/40.)
    t=np.clip((d-61.)/111.,0.,1.)
    ehl=u-(-12.-39.*t)
    hallux=bell(ehl/7.8,(d-108.)/53.)
    amount=1.02*hallux-.36*bell((ehl-8.)/6.9,(d-128.)/37.)
    amount+=.65*bell((u+45.)/12.,(d-136.)/17.)
    # Subtle slips crossing the dorsum. Varying the falloff retains the
    # softer contour above the two smaller toes.
    for p,q,strength,stop in [(-3.,-25.,.79,160.),(3.5,-6.,.73,154.),
                               (9.,12.,.62,146.),(16.,27.,.54,140.)]:
        ray=p*(1.-t)+q*t
        amount+=strength*bell((u-ray)/6.5,(d-119.)/38.)*step((stop+15.-d)/24.)
    # The digital joints rise slightly above the shaft. Blend that shape
    # outward to the rounded sides, leaving the webbing and tips alone.
    domes=np.zeros_like(x)
    for mid,depth,width,length,strength in [
            (-52.,182.,13.5,13.,1.22),(-26.,182.,8.2,9.,1.16),
            (-6.,176.,7.5,8.5,1.04),(11.,166.,7.,8.,.88),(27.,152.,6.,7.,.77)]:
        domes+=strength*bell((u-mid)/width,(d-depth)/length)
        domes-=.37*strength*bell((u-mid)/width,(d-depth+13.)/7.)
    lift=(amount+domes)*top*(1. if male else .81)
    b.add(lift[:,None]*b.ref)
    # Tension changes during toe extension. The front of the foot compresses
    # on the rear leg of a split squat. Keep the flexion crease mobile.
    relief=bell((d-151.-.13*u)/17.,(y-33.)/16.)*top
    b.add((.65*domes*top+.79*relief)[:,None]*b.ref,b.gain('ToesBend'))


def forefoot(a,b,fine=False):
    # Gentle fullness at the digital bases and a little medial arch lift as
    # the toes extend during the trailing stance. Leave the pads on the floor.
    u=b.x-(0. if b.male else 3.4)
    d=b.z-(0. if b.male else 4.2)
    y=b.p[:,1]
    web=bell((u+36.)/13.,(d-185.)/14.,(y-15.)/10.)
    b.add((.91*web*b.ref[:,0]**2)[:,None]*b.ref)
    if fine:
        # Round both sides of the hallux and the inner face of the second
        # digit, keeping the small interspace at the base of the toes.
        inner=bell((u+37.)/8.,(d-189.)/12.,(y-16.)/10.)
        outer=bell((u+66.)/12.,(d-185.)/14.,(y-15.)/11.)
        pad=.72*bell((u+51.)/13.,(d-181.)/13.,(y-23.)/11.)
        pad+=.55*bell((u+24.)/9.8,(d-186.)/9.,(y-19.)/11.)
        pad+=.45*bell((u+5.)/9.,(d-180.)/9.,(y-17.)/10.)
        pad*=step((b.ref[:,1]+.2)/.75)
        b.add((pad+(.72*inner+.87*outer)*b.ref[:,0]**2)[:,None]*b.ref)
    arch=bell((u+32.)/23.,(d-73.)/32.,(y-18.)/24.)*step((y-5.)/13.)
    b.add(axis(0,-1.54*arch,0),b.gain('ToesBend'))
    # Fair the compressed root of the hallux in its posed geometry.
    # Regress the change in a material frame across the whole split squat.
    slug='lunge' if b.side=='Left' else 'switch'
    m,w=next((M,C)for label,M,C in clips(a)if label==slug)
    sel=[0,13,23,30,42,59]
    m=a.canonical(m[sel],b.side+'Foot')
    w=w[sel]
    ix,f=submesh((b.dz>-62.)&(y<84.),b.f)
    R,q=pose_map(a,b.ids[ix],m,w)
    change=(b.delta[:,ix]*b.fade[ix][None,:,None]).astype('f')
    offset=change[0]+(w[:,b.cols]@change[1:].reshape(len(b.names),-1)).reshape(q.shape)
    q+=transform(R,offset)
    smooth=heat(b.p[ix],f,4.6)
    low=smooth(q)
    dx=(low-q)-.72*smooth(low-q)
    reach=bounded(b.dz,-18.,43.,17.)*step((y-10.)/13.)*step((65.-y)/24.)
    reach*=.48+.52*step((-u-21.)/25.)
    goal=transform(inverse(R),dx)*reach[ix][None,:,None]
    cols=[b.names.index(b.gain(k)) for k in ('ToesBend','ToesPress')]
    F=w[:,np.array(b.cols)[cols]].astype(float)
    inv=np.linalg.solve(F.T@F+np.diag([.18,.043]),F.T)
    drivers=(inv@goal.reshape(len(q),-1)).reshape(2,len(ix),3)
    b.delta[np.ix_(1+np.array(cols),ix)]+=.81*drivers


def build(a,b,opt):
    if 'calf' in opt.parts:calf(b)
    if 'hinge' in opt.parts:hinge_sculpt(a,b,opt.fine)
    if 'ankle' in opt.parts:ankle(b,opt.fine)
    if 'foot' in opt.parts:foot(b)
    if opt.toe_motion:forefoot(a,b,opt.fine)
    b.delta*=b.fade[None,:,None]
    delta=(b.delta*opt.strength).astype('f')
    if opt.iters:
        from astraleg_elastic import relax
        for part in ('hinge','ankle'):
            if part in opt.parts:relax(a,b,delta,part,opt.iters)
        if opt.toe_motion:relax(a,b,delta,'toes',opt.iters,opt.fine)
    if opt.toe_response:
        path=BASE/opt.toe_response/a.who/f'legAstraToes-{b.side}.npz'
        if path.is_file():
            with np.load(path) as d:
                assert np.array_equal(a.first[d['ix']],d['rawIndex'])
                ids=mapping(b.ids,len(a.p))[d['ix']]
                assert np.min(ids)>=0 and np.all(b.fade[ids]>0)
                for name,changes in zip(d['names'],d['p']):
                    delta[1+b.names.index(name),ids]+=changes*1000.
    delta[np.abs(delta).max(-1)<.0002]=0.
    dn=normal_fit(a,b,delta)
    dn[:,b.fade<=0]=0.
    dn[np.abs(dn).max(-1)<.00032]=0.
    used=(np.abs(delta).max((0,2))>0.)|(np.abs(dn).max((0,2))>0.)
    ids=b.ids[used]
    assert a.p[ids,1].max()<a.knee+.112
    active=np.any(delta[1:]!=0,axis=(1,2))|np.any(dn[1:]!=0,axis=(1,2))
    metrics=dict(vertices=len(ids),physical=int(np.any(delta!=0,axis=(0,2)).sum()),
                 minHeight=float(a.p[ids,1].min()),maxHeight=float(a.p[ids,1].max()),
                 maxRest=float(np.linalg.norm(delta[0],axis=-1).max()),
                 maxDriver=float(np.linalg.norm(delta[1:],axis=-1).max()))
    data=dict(ix=ids,rawIndex=a.first[ids],names=np.array(b.names)[active],
              baseP=delta[0,used]*.001,baseN=dn[0,used],
              p=delta[1:][active][:,used]*.001,n=dn[1:][active][:,used])
    return data,metrics


def run(opt):
    assert opt.dest.startswith('legAstra') and opt.dest.isalnum()
    torch.set_num_threads(3)
    review=BASE/opt.dest
    review.mkdir(exist_ok=True,parents=True)
    for who in ([opt.who]if opt.who else PAIR):
        t=time.monotonic()
        if opt.publish:
            from touch_up import start
            a,folder=start(who,SOURCES[who],opt.dest)
        else:
            a=ready(who,SOURCES[who])
            folder=review/who
            folder.mkdir(exist_ok=True)
        summary={}
        for side in opt.sides:
            b=Leg(a,side)
            data,info=build(a,b,opt)
            file=folder/f'legAstra-{side}.npz'
            np.savez_compressed(file,**data)
            apply_patch(a,file)
            summary[side]=info
            print(who,side,info,'sec',round(time.monotonic()-t,1),flush=True)
            if opt.views and (side=='Left' or opt.both):
                gallery(a,side,review,False,opt.views)
            del b
        (review/(who+'-sculpt.json')).write_text(json.dumps(summary,indent=2))
        del a
        gc.collect()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--sides',nargs='+',choices=SIDES,default=SIDES)
    p.add_argument('--strength',type=float,default=1.)
    p.add_argument('--toe-response')
    p.add_argument('--toe-motion',action='store_true')
    p.add_argument('--fine',action='store_true')
    p.add_argument('--iters',type=int,default=0)
    p.add_argument('--parts',nargs='+',default=['calf','hinge','ankle','foot'])
    p.add_argument('--views',nargs='+')
    p.add_argument('--both',action='store_true')
    p.add_argument('--publish',action='store_true')
    run(p.parse_args())
