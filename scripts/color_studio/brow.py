"""Author tapered hair tufts in the supplied CC head UVs. All curves are in atlas coordinates."""
from atelier import *
from scipy.interpolate import PchipInterpolator

U=np.array([60,86,99,128,163,197,238,281,343,400,461,505,553,609,641,676])
A=np.array([1346,1312,1301,1292,1283,1276,1273,1271,1262,1259,1259,1267,1285,1307,1320,1328])
B=np.array([1346,1387,1404,1417,1409,1388,1369,1350,1331,1327,1320,1319,1328,1339,1336,1328])

def arc(side,u):
    du=(6.2+2.*np.sin(.021*u)) if side>0 else 0.
    t=np.clip(u-(side>0)*3,60,676)
    head=PchipInterpolator(U,A)(t)+du
    sole=PchipInterpolator(U,B)(t)+du
    return (head+sole)*.5,(sole-head)*.5

def stroke(side,rng):
    # Several natural growth directions. Coarser hair grows up on the inner
    # third, away from the glabella in the middle, down and out at the tail.
    h,w=342,736
    S=4
    img=np.zeros((h*S,w*S),'uint8')
    curve=np.linspace(0.,1.,10,dtype='f')
    for _ in range(1220):
        u=rng.uniform(90,589)
        prob=.118+.78*step((u-80)/117)*step((653-u)/190)
        if rng.random()>prob:continue
        fraction=step((u-83)/245)
        tail=step((u-313)/223)
        a=rng.uniform(-.96,1.)
        reach=rng.uniform(.56,1.26)
        inner=step((210-u)/145)
        a0=np.clip(a+.18+inner*.58,-.93,1.13)
        a2=a*.42-.03-inner*.78+.20*tail+rng.normal(0.,.18)
        a1=mix(a0,a2,.54)-.38+rng.normal(0.,.16)
        length=(67+54*fraction)*reach
        d=(.24+.71*fraction)*length
        if u>504:d=min(d,648-u+rng.normal(0,9))
        x=u+curve*d+np.sin(curve*np.pi)*(rng.normal(0.,3.)-5.*inner)
        t=(1-curve)**2*a0+2.*curve*(1.-curve)*a1+curve**2*a2
        mid,rad=arc(side,x)
        loc=mid+t*rad*.792+np.sin(curve*4.2+rng.uniform(0,6))*1.4+rng.normal(0.,3.1)
        if rng.random()<.045:loc+=rng.normal(0.,5.3)
        pts=np.rint(np.stack((x,loc-1160),1)*S).astype('i')
        shade=int(rng.uniform(163,255))
        thickness=rng.uniform(.40,1.04)
        for j in range(9):
            px=int(max(1,round(S*thickness*(.48+.52*np.sin((j+1)*.336)))))
            cv2.line(img,pts[j],pts[j+1],shade,px,cv2.LINE_AA)
    return cv2.resize(img,(w,h),interpolation=cv2.INTER_AREA).astype('f')/255

def style(b,rough,height):
    rng=np.random.default_rng(173)
    for side in [-1,1]:
        yy,xx=np.indices((342,736),dtype='f')
        ix=(2048+side*xx).astype('i')
        iy=yy.astype('i')+1160
        layer=b[iy,ix].astype('f')
        mid,rad=arc(side,xx)
        # Recover skin coloured margins right up to the hairline.
        vy=(yy+1160)-mid
        u=np.clip((vy+rad+25)/(2.*rad+54),0,1)
        a=np.clip(mid-1.12*rad-23,1160,1501).astype('i')
        d=np.clip(mid+1.1*rad+22,1160,1501).astype('i')
        skin=blur(mix(b[a,ix].astype('f'),b[d,ix].astype('f'),u[...,None]),4.7)
        pat=blur(rng.standard_normal(xx.shape,dtype='f'),.58)
        skin+=pat[...,None]*3.6
        mask=step((rad*1.1+26-abs(vy))/20)*step((xx-49)/28)*step((690-xx)/34)
        smudge=mix(layer,skin,(mask*.84)[...,None])
        coat=stroke(side,rng)
        # Blend individual strands with a small ambient shadow at the roots.
        coverage=blur(coat,4.6)
        tone=smudge*(1.-.237*coverage[...,None])
        pigment=np.array([31.,37.,46.],'f')+np.clip(pat[...,None],-.82,.92)*15
        b[iy,ix]=color(mix(tone,pigment,coat[...,None]*.97))
        rough[iy,ix,1]=color(mix(rough[iy,ix,1].astype('f'),158.,coat))
        height[iy,ix]+=coat*.065+coverage*.157

if __name__=='__main__':
    a=Model(PAIR[0],weld=False)
    img=load(a.g,1)
    style(img,load(a.g,2),np.zeros(img.shape[:2],'f'))
    cv2.imwrite(str(W/'review/mr-brow.png'),img[1180:1450,1330:2760])
