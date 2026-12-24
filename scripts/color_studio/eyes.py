"""Iris fibres, sclera falloff and a clear tear layer for the existing eye meshes."""
from atelier import *

def tissue(theta,radius,seed,rate=300,levels=9):
    rng=np.random.default_rng(seed)
    values=rng.standard_normal((levels,rate),dtype='f')
    polar=cv2.remap(values,theta*(rate/(2.*np.pi)),radius*(levels-1),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)
    return polar

def iris(L,slot):
    female=L.f
    size=2048
    seed=83+slot*37
    source=load(L.source,17 if female else 16 if slot==7 else 17)
    h,w=source.shape[:2]
    src=cv2.resize(source,(size,size),interpolation=cv2.INTER_LANCZOS4).astype('f')
    y,x=(np.indices((size,size),dtype='f')+.5)
    cx,cy=(1024.,994.) if female else (1028.,1024.)
    diam=305 if female else 250
    x=(x-cx)/diam;y=(y-cy)/diam
    r=np.hypot(x,y)
    phi=np.arctan2(y,x)
    offset=tissue(phi,r,seed,52,4)
    theta=phi+.012*offset+.027*np.sin(r*5+phi*4)
    bands=tissue(theta,r,seed+2,92,4)
    fine=tissue(theta,r,seed+3,472,6)
    rain=tissue(theta,r,seed+5,259,3)
    thread=tissue(phi,r,seed+7,622,12)
    # Pigment, contraction rings and crypts radiating from a round pupil.
    pupil=.372 if female else .378
    a=step((r-pupil+.025)/.05)
    warm=step((.766+.055*bands-r)/.257)
    rings=np.sin(r*62+offset*1.81+rain*.55)*step((r-.63)/.19)
    corona=bell(r-.548-.037*bands-.014*rain,.061)
    web=.63*bands+.74*rain+.59*fine+.27*thread+.22*rings
    if female:
        core=[23,36,58];rim=[31,47,67]
        root=[21,45,83];edge=[11,14,23]
        intensity=8.6;limbal=.821
    else:
        core=[94,91,54];rim=[126,117,88]
        root=[62,92,108];edge=[42,36,26]
        intensity=19.3;limbal=.842
    dr=step((r-.37)/.42)
    color0=mix(np.array(core,'f'),np.array(rim,'f'),dr[...,None])
    field=web*intensity+corona*(13 if female else 23)+bell(r-.75,.18)*5
    result=mix(color0,np.array(root,'f'),(.65*warm)[...,None])+field[...,None]
    result=np.maximum(5,result)
    result=mix(result,np.array(edge,'f'),step((r-limbal+.013*bands)/.151)[...,None])
    result=mix(np.array([8,6,5],'f'),result,a[...,None])
    legacy=src.copy()
    if female:
        # The supplied sclera is a uniform neutral fill. A warm red falloff
        # toward the canthi and branching fine capillaries break up that flat area.
        blood=step((r-1.02)/1.21)
        capillaries=np.square(step((np.abs(tissue(theta,r,seed+1,118,13))-1.56)/.66))*blood
        sclera=mix(np.array([195,205,215],'f'),np.array([138,151,181],'f'),blood[...,None])
        sclera-=capillaries[...,None]*[13,16,3]
        sclera+=np.clip(offset*1.95+fine*.78,-6,6)[...,None]
        src=.963*sclera
    else:
        washed=step((1.181-r)/.149)
        src=mix(src,np.array([152.,169.,195.],'f'),washed[...,None])
        src=mix(src,np.array([188.,199.,213.],'f'),.32)
    # Simulate light scattering at the upper lid at the intrinsic atlas scale,
    # leaving specular reflections to the actual studio lights.
    white=step((r-.972+.007*bands)/.072)
    if not female:
        response=.11*step((r-pupil-.07)/.13)*step((.94-r)/.1)
        result=mix(result,legacy,response[...,None])
    image=mix(result,src,white[...,None])
    depth=step((-y+.12)/1.1)
    image*=1.-(.162*depth+.064*bell(r-1.05,.12))[...,None]
    image+=bell(r-.45,.113)[...,None]*[1.2,2.4,4.1]
    # Smooth tear film over a discreet iris relief. Never bake an immobile catchlight.
    label='Umber' if female else ('Glacier R' if slot==7 else 'Glacier L')
    L.add(slot,'color',color(image),label+' · radial iris')
    response=step((r-.94)/.18)
    mr=np.full((size,size,3),255,'uint8')
    mr[:,:,1]=color(43+13*response+1.65*thread)
    L.add(slot,'rough',mr,label+' · tear film')
    L.update(slot,roughnessFactor=1.,spec=.79 if female else .65)
    if not female:
        L.update(slot+1,roughnessFactor=.097,baseColorFactor=[.025,.024,.028,.007],spec=.94,doubleSided=False)

def optical(who,tag):
    L=Layer(who,tag)
    if L.f:
        iris(L,6)
        for mat in [8,9]:
            L.update(mat,baseColorFactor=[.011,.006,.003,1.],roughnessFactor=.645,spec=.34)
    else:
        for m in [7,9]:iris(L,m)
        L.update(5,roughnessFactor=.62,spec=.32)
        L.update(6,baseColorFactor=[.946,.544,.141,1.],roughnessFactor=.28,metallicFactor=.985)
        L.update(14,baseColorFactor=[.89,.486,.092,1.],roughnessFactor=.336,metallicFactor=.96)
        for m in [15,16]:L.update(m,roughnessFactor=.394,spec=.72)
        L.update(17,roughnessFactor=.46,spec=.66)
    L.save()
if __name__=='__main__':
    for who in PAIR:optical(who,sys.argv[1])
