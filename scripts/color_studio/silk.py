"""Unify exposed cross-atlas skin colours at the clavicle and orbital margins."""
from atelier import *
from field import atlas,noise,gutter,dilate
import gc
def pigment(g,slot,kind='color'):
    H,K=target(g.gltf['materials'][slot],kind)
    return load(g,H[K]['index'])

def supraclavicular(q,b):
    x,y,z=q.T
    u=np.abs(x)
    # Keep the chest script and the scarlet transfer at the shoulder intact.
    light=step((b[:,2]-104.)/55.)*step((b[:,1]-54.)/40.)
    collar=step((y-1414.)/32.)*step((1547.-y)/33.)*step((248.-u)/64.)
    lateral=step((u-36.)/43.)
    exposure=.34+.65*lateral
    front=.69+.31*step((z+8.)/41.)
    mask=light*front*collar*exposure
    # Progressive tint from the throat toward the outer cap of deltoid.
    slope=step((u-84.)/126.)*step((z+11.)/113.)*(1.-.25*step((y-1456.)/47.))
    tint=np.array([104.2,133.45,196.7],'f')+slope[:,None]*np.array([10.6,14.8,14.0],'f')
    shade=1.27*noise(q,20.6,73)+.91*noise(q,9.8,36)
    shade+=1.12*noise(q,2.39,417)+.672*noise(q,.981,72)+1.87*noise(q,.422,101)
    valley=bell(y-(1466.+(u-110.)*.086),4.77)*bell(z-80.,46.)*bell(u-104.,77.)
    tone=tint+(shade-valley*1.13)[:,None]
    # Restore a little of the original surface illumination, guarding the
    # scattered red and gray outliers along the material transition.
    tint_error=b[:,1]-tint[:,1]
    tone+=np.clip(tint_error*.09,-.93,.93)[:,None]
    return mix(b,tone,mask[:,None])

def over_layer(L,mat,func,title,ylo,yhi):
    b=pigment(L.g,mat)
    h,w=b.shape[:2]
    p,valid=atlas(L.g,mat,h,w)
    edge=gutter(valid,12)
    for l in range(0,h,102):
        sl=slice(l,l+102)
        y=p[sl,:,1]
        select=(valid[sl]>0)&(y>ylo)&(y<yhi)
        if not select.any():continue
        q=np.ascontiguousarray(p[sl][select])
        vals=b[sl,:,:3][select].astype('f')
        b[sl,:,:3][select]=color(func(q,vals))
    alpha=b[:,:,3].copy() if b.shape[-1]==4 else None
    dilate(b,edge)
    if alpha is not None:b[:,:,3]=alpha
    L.add(mat,'color',b,title)
    del b,p,valid,edge
    gc.collect()
def orbital(q,b):
    x,y,z=q.T;u=abs(x+.24)
    oblique=(u-39.5)/16.
    # A warm orbital rim by the tear duct and outer commissure. Keep the
    # dark upper lash line, lift only the lower edge and the corner shadows.
    k=step((u-17.)/5.)*step((62.-u)/5.)*step((z-134.)/12.)
    away=y-1680.2-1.95*oblique
    low=step((.65-away)/2.3)
    edge=step((abs(oblique)-.65)/.27)
    eyes=k*step((8.76-abs(away))/2.55)
    corner=bell(u-22.4,3.86)*bell(y-1678.4,2.16)*k
    dark=step((96.-b[:,2])/64.)
    skin=np.array([44.,61.,106.],'f')
    b=mix(b,skin,(eyes*dark*(.125+.333*low+.355*edge))[:,None])
    b=mix(b,np.array([55.,65.,119.],'f'),(.43*corner)[:,None])
    below=bell(away+5.3,2.5)*eyes
    return b+below[:,None]*np.array([.18,.52,1.62],'f')

def veil(L):
    T=pigment(L.g,6)
    h,w=T.shape[:2]
    y,x=np.indices((h,w),dtype='f')
    x=(x+.5-w*.5)/305.;y=(y+.5-994.)/305.
    r=np.hypot(x,y)
    # The canthus darkens before the margin of the sclera, and the upper
    # lid shelters the eye more strongly than the lower lid.
    white=step((r-.91)/.154)
    corner=step((abs(x)-1.08)/1.16)
    upper=step((.07-y)/.77)
    lower=step((y-.47)/.57)
    tint=white*(.08+.082*corner+.11*upper+.026*lower)+.059*upper
    image=T.astype('f')*(1.-tint[...,None])
    image+=white[...,None]*corner[...,None]*np.array([-.63,.34,5.7],'f')
    L.add(6,'color',color(image),'Umber · limbal transition')
    del x,y,image,T
    # Gradual cut in density across the outer lash fans.
    for mat in [8,9]:
        strip=pigment(L.g,mat)
        h,w=strip.shape[:2]
        v,u=np.indices((h,w),dtype='f');u=(u+.5)/w;v=(v+.5)/h
        tip=step((np.minimum(1.-u,u)-.006)/.14)
        a=strip[:,:,3].astype('f')
        a*=(.14+.86*tip)*(.902+.098*step((v-.14)/.72))
        if mat==9:a*=.92
        strip[:,:,3]=color(a)
        L.add(mat,'color',strip,'Silk lashes · '+('upper'if mat==8 else 'lower'))
        L.update(mat,baseColorFactor=([.023,.012,.007,1.] if mat==8 else [.032,.015,.009,1.]),roughnessFactor=.64)
    b=pigment(L.g,5)
    h,w=b.shape[:2]
    v,u=np.indices((h,w),dtype='f')
    grp=(v/(h/4)).astype('i')
    u=u/w
    inside=np.where(grp<2,u,1.-u)
    lower=(grp%2==1).astype('f')
    near=step((.32-inside)/.29);outer=step((inside-.71)/.24)
    t=step(((v/(h/4)-grp)-.54)/.36)
    target=np.array([53.,66.,112.],'f')
    replace=(.48*near+.31*outer+.22*t*lower)
    L.add(5,'color',color(mix(b.astype('f'),target,replace[...,None])),'Lids · waterline')

if __name__=='__main__':
    tag=sys.argv[1]
    for who in sys.argv[2:] or PAIR:
        L=Layer(who,tag,'preview2')
        if L.f:
            veil(L)
            over_layer(L,7,orbital,'Hairline and orbital skin',1663.,1697.)
        else:
            for k,title in enumerate(['Head','Torso','Upper limbs']):
                over_layer(L,k,supraclavicular,title+' · connected shoulder pigment',1413.,1548.)
        L.save()
        del L
        gc.collect()

