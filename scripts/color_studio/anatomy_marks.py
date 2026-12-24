"""Surface landmarks in the moving plane of each limb. Distances in mm."""
from carving import G,band,step,np,vector,norm

def plane_limit(x,minimum,maximum,width):
    # An increasing field preserves the order of the tissue layers.
    return width*(np.logaddexp(0,(minimum-x)/width)-np.logaddexp(0,(x-maximum)/width))

def kneecap(rest,v,n,h,angle,male,opt):
    x,y,z=rest.T
    X,Y,Z=v.transpose(2,0,1)
    bend=step((angle-6)/117)
    core=band(y,191.,88.)
    # Follow the tendon from its attachment to the quadriceps. As the skin
    # stretches over the femur the cap descends in its groove relative to it.
    center=(-6.8 if male else 3.2)+.066*(16-Y)
    a=X-center
    b=Y-((21.-18.*bend) if male else (28.-16.*bend))
    # Keep transitions soft and asymmetric. The lower half tapers to an apex.
    c=a+.055*b
    d=b-.056*a
    upper=step((d+27.)/44.)
    breadth=(19.8+8.*upper)*(1. if male else .965)
    height=26.5 if male else 24.7
    r=(np.abs(c)/breadth)**2.32+(np.abs(d)/height)**2.42
    cap=np.exp(-r*1.02)
    edge=G((r-.99)/.82)
    under=G((d+28.)/12.,c/25.)
    quad=G(c/(16.+3.*bend),(d-47.)/36.)
    valley=G(c/22.,(d-34.)/11.)
    tendon=G((c+.06*(d+23.))/11.,(d+42.)/22.)
    tubercle=G((c-2.)/13.5,(d+65.)/14.)
    flank=G((abs(c)-23.)/11.,(d+36.)/20.)
    # Shallow grooves either side, with the quadriceps insertion sitting
    # higher on the outer side and lower on the inner side.
    muscle=G((c+31.+.06*(d-40.))/18.,(d-46.)/32.)
    outer=G((c-35.-.12*(d-36.))/16.,(d-57.)/48.)
    plane=G((abs(c)-32.)/10.,(d-6.)/24.)
    relief=(3.98+1.34*bend)*cap+1.22*edge-.78*under+1.72*quad-1.12*valley
    relief+=(1.91+2.00*bend)*tendon+1.5*tubercle-.97*flank
    relief+=1.55*muscle+1.6*outer-1.64*plane
    front=step((z-(47. if male else -6.))/30.)*band(y,155,75)
    # Leave the small concavity at the sides of the patellar ligament.
    relief*=front*(1. if male else .878)
    # Paired, offset contours of the medial and lateral condyles and the
    # transition down to the head of the fibula.
    med=G((x+(61. if male else 59.))/16.,(Y-5.)/21.,(z-(28. if male else -20.))/35.)
    lat=G((x-(48. if male else 54.))/18.,(Y-7.)/22.,(z-(22. if male else -22.))/32.)
    fib=G((x-(50. if male else 56.))/15.,(Y+32.)/15.,(z-(20. if male else -22.))/27.)
    relief+=(2.14*med+2.58*lat+1.42*fib)*(1. if male else .88)*band(y,116.,47.)
    axis=norm(n*.65+vector(0,0,.35*front+0*X))
    mark=axis*relief[...,None]
    # Broad planing blends the old stretched muscle striations and softens
    # the two little peaks where calf and thigh close over the back of the leg.
    cond=step((abs(x)-29.)/26.)*band(y,175.,67.)
    posterior=step(((-z)+(14. if male else -12.))/40.)
    dent=(.18+(.58 if male else .82)*bend)*G(y/117.)*np.maximum(front,cond)
    dent+=(.23+.43*bend)*G((y-102.)/77.)*cond
    dent*=1.-.9*posterior*step((46.-abs(x))/18.)
    correction=h*dent[...,None]
    # Shift a little width towards the central plane of flexion over the
    # broad back of each muscle. This also rounds the end of the silhouette.
    if male:
        dx=-(2.6*G((x-58)/24.,(y+59.)/56.,(z+16.)/37.)-2.3*G((x+56.)/22.,(y-37.)/54.,(z-12.)/43.))*bend
        dx+=2.22*G((x-42.)/24.,(y-34.)/68.,(z-30.)/44.)*bend
    else:
        # The muscle bellies have different widths. Round the point on the
        # inside of the thigh and ease into the shorter medial calf head.
        shape=step((angle-15.)/82.)
        center=-3.0-5.25*np.tanh(Y/48.)
        radius=62.+10.*step((abs(Y)-4.)/74.)+8.*step((-Z-96.)/103.)
        around=shape*band(y,231.,85.)
        dx=.85*plane_limit(X,center-radius,center+radius,5.8)*around
        dx+=-7.72*G((x+55.)/24.,(y+55.)/51.,(z+39.)/38.)*bend
        dx+=2.65*G((x+66.)/28.,(y-15.)/48.,(z+29.)/39.)*bend
        dx+=2.65*G((x-52.)/18.,(y-30.)/51.,(z+19.)/52.)*bend
    move=vector(dx,0,0)
    # Compress both leaves of the crease towards one another. A single
    # continuous warp acts on both leaves instead of offsetting their normals.
    back=-Z-(18. if male else 50.)
    close=step((angle-61.)/64.)*G(back/66.,Y/43.)*band(y,174.,74.)
    if not male:close*=.57*G(X/57.)
    offset=2.+.017*X
    dy=-(Y-offset)*close*(.46 if male else .24)
    dz=-close*(6.7 if male else 2.9)
    fold=vector(.01*X*close,dy,dz)
    return (mark*opt.depth+correction*opt.fair+move*opt.plane+fold*opt.contact)*core[None,:,None]

def olecranon(rest,v,n,h,angle,male,opt):
    x,y,z=rest.T
    X,Y,Z=v.transpose(2,0,1)
    core=band(y,182.,74.)
    bend=step((angle-9.)/115.)
    # The crest follows the ulna towards the wrist, while the flatter face
    # of the triceps tendon slides over its proximal edge.
    cx=(30.-7.8*bend if male else 4.+.9*bend)
    a=X-cx
    b=Y-(2.-8.*bend)
    front=step((z-(4. if male else 26.))/27.)*band(y,142.,65.)
    crest=a-.148*b
    tip=G(crest/17.8,b/18.7)
    broad=G((a-.07*b)/27.,(b-2.)/24.)
    ridge=G((a+.09*b)/10.,(b+39.)/32.)
    triceps=G((a-.108*b)/17.,(b-37.)/34.)
    dip=G((abs(a-.11*b)-21.)/10.,(b-26.)/22.)
    groove=G((a-21.)/9.,(b+3.)/16.)
    anconeus=G((a+19.)/13.,(b+16.)/24.)
    relief=(2.63+2.93*bend)*tip+1.82*broad+2.1*ridge+1.23*triceps-1.08*dip-.94*groove+1.1*anconeus
    relief*=front*(1. if male else .81)
    side=step((abs(x-(21. if male else 13.))-17.)/22.)
    epic=G((x-(65. if male else 57.))/16.,(Y-(6.+6.*bend))/17.,(z-(-7. if male else 27.))/24.)
    other=G((x+(28. if male else 32.))/14.,(Y-6.)/19.,(z-(-18. if male else 18.))/22.)
    relief+=(1.79*epic+1.5*other)*band(y,92.,46.)
    mark=norm(n*.71+vector(0,0,.29*front+0*X))*relief[...,None]
    # Broad side planes around the epicondyles. Preserve the ridge through
    # the centre and remove the little corner carried down from the source.
    margin=(side*.85+front*.26)*band(y,135.,63.)
    rear=step(((-36. if male else 5.)-z)/23.)
    correction=h*((.31+.56*bend)*margin*(1.-.96*rear))[...,None]
    if male:
        # Smooth the oblique posterior view across the whole arm.
        cx=18.-3.*np.tanh((Y+5.)/42.)
        radius=51.+10.8*step((abs(Y+4.)-6.)/64.)+7.*step((-Z-75.)/101.)
        dx=.94*plane_limit(X,cx-radius,cx+radius,4.8)*bend
        dx+=1.27*G((x-63.)/21.,(y-1.)/27.,(z+13.)/24.)*bend
        dx-=2.1*G((x+29.)/22.,(y-3.)/22.,(z+16.)/32.)*bend
    else:
        dx=-1.62*G((x-60.)/21.,(y+8.)/36.,(z-20.)/25.)*bend
    move=vector(dx,0,0)
    # Inner fold. In deep flexion a narrow seam runs between the pressed
    # forearm and biceps. Vary the centreline laterally to avoid a straight cut.
    back=-Z-(47. if male else 19.)
    strength=step((angle-48.)/68.)*band(y,166.,71.)
    close=strength*G(back/(69. if male else 54.),Y/(41. if male else 36.))
    pivot=(-6.4 if male else 1.)+.078*(X-(25. if male else 12.))
    if male:
        central=1.-.91*step((abs(X-21.)-24.)/27.)
        dy=-(Y-pivot)*close*(.47*central+.10)
        dz=-close*(8.65*central+1.85)
        # Taper the ulnar side of the forearm into a round, lower ledge.
        offset=G((x-59.)/24.,(y+32.)/44.,(z+9.)/28.)
        dy-=2.15*offset*bend
        oblique=G((x-57.)/37.,(y-109.)/45.,(z+45.)/53.)
        correction+=h*(.87*bend*oblique)[...,None]
    else:
        dy=-(Y-pivot)*close*.29
        dz=-close*4.4
    fold=vector((X-(23. if male else 14.))*close*.016,dy,dz)
    return (mark*opt.depth+correction*opt.fair+move*opt.plane+fold*opt.contact)*core[None,:,None]
