"""The cap carries only the short upper fibres. The fade itself is continuous across the head."""
from atelier import *
from field import atlas,noise,gutter,dilate

def scalp(L):
    n=2048
    p,v=atlas(L.g,12,n)
    edge=gutter(v,13)
    dilate(p,edge)
    x,y,z=p.transpose(2,0,1)
    original=cv2.resize(load(L.source,19),(n,n),interpolation=cv2.INTER_CUBIC)
    mask=original[:,:,3].astype('f')/255
    close=noise(p*np.array([1.,.41,1.],'f'),.415,19)
    shift=noise(p,.885,53)
    fleck=close+.34*shift
    d=step((y-1652.-step((z+39)/61)*42.)/55)
    d*=step((mask-.36)/.619)
    alpha=step((d-.01)/.83)+.348*fleck*step(d/.36)
    shade=24.+5.65*close+2.5*shift
    cap=color(np.stack([shade,shade+1.35,shade+5.25,alpha*255],2))
    dilate(cap,edge)
    L.add(12,'color',cap,'Clipper · tapered undercut')
    L.update(12,roughnessFactor=.74,spec=.28,alphaCutoff=.54)

def locks(L):
    img=load(L.source,18)
    h,w=img.shape[:2]
    # Map individual filament highlights to the direction of the source locks.
    rng=np.random.default_rng(821)
    y,x=np.indices((h,w),dtype='f')
    def band(n,swirl):
        v=cv2.resize(rng.standard_normal((n,w),dtype='f'),(w,h),interpolation=cv2.INTER_CUBIC)
        return cv2.remap(v,x+swirl,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
    turn=cv2.resize(rng.standard_normal((7,55),dtype='f'),(w,h),interpolation=cv2.INTER_CUBIC)
    grain=band(14,1.65*turn+1.04*np.sin(y*.014+x*.032))
    locks=band(6,turn*3.15)
    fiber=grain*.55+.45*locks
    a=img[:,:,3].astype('f')/255.
    # Keep the original density at the roots and all long flyaways.
    amount=.93+.09*fiber-.026*turn
    img[:,:,3]=color(img[:,:,3]*amount)
    response=step((1.-a)/.89)
    base=img[:,:,:3].astype('f')
    low=np.maximum(12,base*.71+np.array([5.,5.,4.5],'f')+fiber[...,None]*6.7+response[...,None]*3.7)
    img[:,:,:3]=color(low)
    L.add(11,'color',img,'Umber · separated hair fibres')
    bump=blur(fiber,.46)*.54+blur(a,1.2)*1.55
    L.add(11,'normal',normal(bump,1.45),'Anisotropic strand relief',.715)
    L.update(11,roughnessFactor=.585,spec=.32,alphaCutoff=.347)

def band(L):
    base=load(L.g,20).astype('f')
    h,w=base.shape[:2]
    ink=step((183.-base[:,:,2])/135.)
    rng=np.random.default_rng(570)
    y,x=np.indices((h,w),dtype='f')
    cotton=rng.standard_normal((h,w),dtype='f')
    salt=blur(cotton,.72)
    twist=cv2.resize(rng.standard_normal((51,183),dtype='f'),(w,h),interpolation=cv2.INTER_CUBIC)
    rib=np.sin(1.367*x+.33*np.cos(y*.94)+.21*twist)*np.cos(y*.83)
    loops=.78*np.cos(x*.7-.35*np.cos(y*.822)+.3*salt)+.43*np.cos(x*.69+y*1.38+.4*salt)+rib
    thread=np.cos(x*1.62-y*.87)
    hem=bell(abs(y-385.)-102,3.3)
    binding=step((abs(y-385.)-104.)/4.)
    yarn=bell(abs(y-385.)-97,1.8)*(.39+.61*step(np.sin(x*.57)*2.1+.35))
    grain=1.+.047*loops+.074*salt+.019*cotton+.012*twist-.148*hem+.048*yarn-.048*binding
    fabric=np.array([24.,183.,237.],'f')*grain[...,None]
    paint=np.array([20.,22.,25.],'f')+(4*thread+1.9*salt)[...,None]
    L.add(13,'color',color(mix(fabric,paint,ink[...,None])),'Saffron · woven band')
    h=.293*loops+.226*salt+.078*cotton
    relief=(h+.12*twist)*(1-ink)+.2*thread*ink+2.2*blur(ink,1.9)-1.32*hem+.84*yarn+.46*binding
    L.add(13,'normal',normal(relief,1.92),'Embroidered wordmark and stitched edge',.855)
    mr=np.full(base.shape,255,'uint8')
    mr[:,:,1]=color(190.+7*loops+9*salt-43*ink)
    L.add(13,'rough',mr,'Band · fabric and ink')
    L.update(13,spec=.55,roughnessFactor=1.)

if __name__=='__main__':
    L=Layer(PAIR[0],sys.argv[1])
    scalp(L)
    locks(L)
    band(L)
    L.save()
