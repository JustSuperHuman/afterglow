"""Skin-space material for the axilla and thorax. The skin shader is evaluated
on the original UV charts so the rig can carry its own light and shadow.
"""
from silk import pigment,over_layer
from atelier import *
from field import noise
import argparse

def band(x,a,b,c,d):
    return step((x-a)/(b-a))*step((d-x)/(d-c))

def skin(q,b,amount=.981,central=.49,back=.53):
    x,y,z=q.T
    t=1471.-y
    u=abs(x+3.85)
    arc=np.arctan2(u,z-15.)*57.29578
    # Keep the lettering and the coloured ink on the upper arm.
    shoulder=band(t,36.,85.,212.,261.)*step((229.-u)/34.)
    lateral=band(arc,37.,49.,83.,107.)*band(t,39.,95.,239.,319.)
    sternum=band(t,12.,81.,191.,243.)*step((57.-arc)/19.)
    crease=bell(t-178.,32.)*step((36.-arc)/15.)
    flank=band(arc,63.,97.,139.,155.)*band(t,88.,138.,353.,428.)
    backplane=band(arc,101.,139.,165.,181.)*band(t,73.,113.,290.,388.)
    ink=band(-x,8.,18.,131.,151.)*band(t,2.,30.,100.,119.)*step((z-80.)/33.)
    ink=np.maximum(ink,step((u-198.)/32.)*step((122.-t)/44.))
    spot=np.exp(-((u-115.)/23.)**2-((t-153.)/20.)**2)*step((z-127.)/26.)
    ink=np.maximum(ink,step((154.-u)/22.)*step((115.-t)/15.)*step((-z-34.)/32.))
    boundary=step((spot-.054)/.40)
    preserve=np.maximum(ink,boundary*step((139.-b[:,1])/17.)*step((spot-.332)/.349))
    weight=np.maximum.reduce([amount*lateral,central*sternum,.62*crease,flank*back,backplane*back*.74])
    weight=np.maximum(weight,shoulder*step((arc-37.)/11.)*step((101.-arc)/21.)*.875)
    weight=np.maximum(weight,boundary*(.82+.037*step((148.-b[:,1])/15.)))
    weight=np.maximum(weight,.93*bell(arc-124.,18.)*bell(t-339.,21.))
    weight=np.minimum(weight,1.)*(1.-preserve)
    use=weight>1.e-6
    if not use.any():return b
    p=np.ascontiguousarray(q[use])
    a=arc[use];v=t[use];m=u[use]
    # Low-frequency skin tone, with a soft warm shift under the arm and
    # separate, physical-scale, non-periodic pore, follicle and pigment fields.
    vascular=.61*noise(p,21.52,91)+.59*noise(p,9.8,92)+.43*noise(p,4.27,93)
    melanin=.77*noise(p,3.043,7)+.63*noise(p,1.612,32)
    cutis=noise(p,.694,177)
    tiny=noise(p,.317,631)
    speck=noise(p,.429,48)
    pores=step((cutis+.32*tiny-.73)/1.51)**2
    freckles=step((.74*noise(p,1.05,19)+.51*speck+.28*melanin-1.75)/1.06)
    recess=bell(a-76.,16.)*bell(v-134.,46.)
    shade=3.2*bell(a-42.,28.)-2.5*bell(a-135.,21.)-6.*recess
    shade-=2.4*bell(m,21.)*step((47.-a)/13.)
    shade+=.74*noise(p,37.62,726)+1.72*vascular+1.71*melanin
    shade+=.88*tiny+.72*speck-5.23*pores-16.38*freckles
    blood=.78*vascular+.37*melanin+1.32*recess
    fresh=np.array([102.3,135.34,199.34],'f')+shade[:,None]+blood[:,None]*np.array([-1.25,-.89,.91],'f')
    # Keep the grain in the old transfer. A few scan flecks over the
    # posterior ribs are much brighter than the surrounding pigment.
    boost=step((b[use,1]-146.)/21.)*bell(a-120.,22.)*bell(v-342.,29.)
    w=np.maximum(weight[use],boost)
    b[use]=mix(b[use],fresh,w[:,None])
    return b

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--amount',type=float,default=.981)
    p.add_argument('--central',type=float,default=.49)
    p.add_argument('--back',type=float,default=.53)
    opt=p.parse_args()
    L=Layer('mr-color',opt.name,'exhibit')
    over_layer(L,1,lambda q,b:skin(q,b,opt.amount,opt.central,opt.back),'Torso · skin pigment',1022.,1522.)
    L.save()
