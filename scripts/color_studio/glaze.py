"""Pigment registration across the head, neck and shoulders.
Work in physical millimetres on mesh charts so borders follow the skin.
"""
from atelier import *
from field import noise,atlas,gutter,dilate
from scipy.interpolate import PchipInterpolator
import gc

def mr_head(q,b):
    x,y,z=q.T
    u=abs(x+4.5)
    # Color falloff parallel to the top of the ear, no dark remnant of the
    # superseded undercut below the headband. Keep the external ear intact.
    distance=PchipInterpolator([-115.,-62.,-39.,-13.,0.,16.,26.,41.,48.,57.,66.,70.,82.,97.,118.,193.],
            [1559.,1563.,1574.,1629.,1672.,1691.,1694.,1693.,1687.,1670.,1662.,1666.,1696.,1724.,1746.,1754.])(z).astype('f')
    grain=noise(q*np.array([1.,.39,1.],'f'),.355,262)
    broad=noise(q,2.121,543)
    fiber=step((grain+.185*broad+.52)/1.42)
    hair=step((y-distance+1.12*grain+.41*broad+3.8)/(32.-11*step((z-12.)/24)))**.78
    hair*=.807+fiber*.205+.025*broad
    edge=step((u-54.)/13.)*step((z+23)/26)*step((99.-z)/20.)
    # The outer rim can project over the scalp here.
    edge*=1.-step((u-74.)/7.)*step((1696.-y)/19.)*step((z+5)/10)*step((59.-z)/11)
    weight=step((y-1669.)/19.)*step((1742.-y)/14.)*edge
    weight=np.maximum(weight,bell(z-37.,16.)*step((y-1681.)/11.)*step((1738.-y)/18.)*edge)
    base=np.array([105.,134.,195.],'f')+(grain*1.37+broad*2.38)[:,None]
    mixb=mix(b,base,np.clip((190.-b[:,2])/73.+.386,0.,1.)[:,None])
    density=18.5+fiber*9.1+broad*2.84
    dark=density[:,None]+np.array([.45,1.,4.85],'f')
    return mix(b,mix(mixb,dark,np.clip(hair,0.,1.)[:,None]),weight[:,None])

def mr_neck(q,b):
    x,y,z=q.T
    muscle=step((y-1298.)/144)*step((1598.-y)/85.)
    muscle*=step((214.-abs(x))/105.)
    # Avoid changing the ink and its red highlights.
    mask=step((b[:,2]-124)/52.)*step((b[:,1]-73)/37.)*step((b[:,0]-60)/21.)*step((b[:,2]-b[:,0]-12)/49.)
    upper=step((y-1402.)/67)
    amount=muscle*mask*(.366+.334*upper)
    wave=noise(q,39.,471)*1.42+noise(q,11.2,277)*1.04
    melanin=noise(q,3.44,72)*1.47+noise(q,1.78,148)*.864
    fine=noise(q,.482,53)
    texture=wave+melanin+fine*1.16
    tone=np.array([103.,132.,195.],'f')+texture[:,None]
    tone+=bell(y-1445.,45.)[:,None]*np.array([-.86,-.71,1.47],'f')
    # Retain the slow value changes of the reference while reducing mottled red.
    value=(b[:,1]-132.)*.26
    return mix(b,tone+value[:,None],amount[:,None])

def ms_hair(q,b):
    x,y,z=q.T
    # Paint the inside of the hair shell as well as the visible cards.
    zone=step((y-1608)/26.)*step((7.-z)/25.)*step((abs(x)*-.22-z+15.)/14.)
    zone*=step((91.-np.abs(x))/17.)*step((1841.-y)/37.)
    tint=step((b[:,2]-35.)/26.)
    scalp=np.arctan2(x*.98,z+23.+.26*(y-1760.))
    tufts=noise(q,8.4,76)
    swirl=1.33*np.sin(scalp*183+tufts*2.4)+.92*np.sin(scalp*536+tufts*4.)
    low=17.4+2.06*swirl+tufts*2.3+1.23*noise(q,.483,169)
    shade=low[:,None]+np.array([1.1,.36,0.],'f')
    return mix(b,shade,(zone*tint)[:,None])

def ms_neck(q,b):
    x,y,z=q.T
    t=step((y-1352.)/96)*step((1572.-y)/67.)*step((157.-abs(x))/62.)
    t*=step((b[:,2]-70)/46)*step((b[:,2]-b[:,0]-30.)/32.)
    scatter=1.36*noise(q,17.3,332)+noise(q,2.3,771)+.863*noise(q,.55,121)
    tint=np.array([56.5,82.,131.],'f')+scatter[:,None]
    return mix(b,tint,(t*.531)[:,None])

def tone(L,mat):
    m=L.g.gltf['materials'][mat]
    b=load(L.g,m['pbrMetallicRoughness']['baseColorTexture']['index'])
    h,w=b.shape[:2]
    p,valid=atlas(L.g,mat,h,w)
    edge=gutter(valid,13)
    for row in range(0,h,152):
        sl=slice(row,row+152)
        y=p[sl,:,1]
        region=(valid[sl]>0)&(y>1296.)
        if mat==7:region&=((p[sl,:,2]<8.)&(y>1599.))|(y<1576.)
        if mat==0 and not L.f:region&=y<1744.
        if not region.any():continue
        q=np.ascontiguousarray(p[sl][region])
        vals=b[sl,:,:3][region].astype('f')
        if L.f:
            if mat==7:vals=ms_hair(q,vals)
            vals=ms_neck(q,vals)
        else:
            if mat==0:vals=mr_head(q,vals)
            vals=mr_neck(q,vals)
        b[sl,:,:3][region]=color(vals)
    if b.shape[-1]==4:
        c=b[:,:,3].copy()
        dilate(b,edge)
        b[:,:,3]=c
    else:dilate(b,edge)
    L.add(mat,'color',b,('Pigment · '+m['name']).replace('Dance MrColor','Ms Color' if L.f else 'Mr Color'))
    del p,b,valid,edge
    gc.collect()

def cap(L):
    # Thin the overlaid clipper fibres close to the temple and fade them
    # naturally into the continuous skin-space base.
    m=L.g.gltf['materials'][12]
    b=load(L.g,m['pbrMetallicRoughness']['baseColorTexture']['index'])
    h,w=b.shape[:2]
    p,valid=atlas(L.g,12,h,w)
    edge=gutter(valid,16)
    dilate(p,edge)
    x,y,z=p.transpose(2,0,1)
    below=1671.+step((z+55)/77.)*45.
    b[:,:,3]=color(b[:,:,3]*step((y-below+18.)/27.6))
    L.add(12,'color',b,'Taper · short fibres')

if __name__=='__main__':
    target,src,tag=sys.argv[1:]
    for who in PAIR if target=='pair' else [target]:
        layer=Layer(who,tag,src)
        if not layer.f:cap(layer)
        for mat in ([0,1,10,7] if layer.f else [0,1]):tone(layer,mat)
        layer.save()
        del layer

