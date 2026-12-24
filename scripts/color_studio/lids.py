"""Fit the four blink strips to their own UVs. Retain every eyelid control."""
from atelier import *
from field import noise

def lids(L):
    p,uv,f=data(L.g,5)
    # The original strip samples unrelated islands on alternate vertices.
    # Parametrize the two 65-by-9 lid surfaces over each iris explicitly.
    assert len(p)==4*65*9
    group,t,k=np.indices((4,65,9))
    u=.024+.952*t/64.
    v=(group+.08+.84*k/8.)/4.
    unwrapped=np.stack([u,v],-1).reshape(-1,2)
    L.part(5,TEXCOORD_0=unwrapped,separate=True,reverse=True)
    L.part(9,reverse=True)
    h,w=768,2048
    y,x=np.indices((h,w),dtype='f')
    g=np.floor(y/(h/4))
    top=(g%2==0).astype('f')
    i=np.clip((x/w-.024)/.952,0,1)
    t=np.clip(((y/(h/4)-g)-.08)/.84,0,1)
    rng=np.random.default_rng(871)
    fine=blur(rng.standard_normal((h,w),dtype='f'),1.4)
    pores=blur(rng.standard_normal((h,w),dtype='f'),3.2)
    tone=cv2.resize(rng.standard_normal((27,131),dtype='f'),(w,h),interpolation=cv2.INTER_CUBIC)
    moist=step((t-.845)/.12)
    base=np.array([57.,83.,131.],'f')-(top*9)[...,None]
    height=1.35*pores+.17*fine+bell(t-.92,.085)*1.58
    shade=1.-.098*step((t-.17)/.69)-.35*top*step((t-.66)/.27)-.128*bell(i,.16)-.08*bell(i-1.,.11)
    base=base*shade[...,None]+(pores*8.5+tone*1.46)[...,None]
    water=np.array([61.,72.,128.],'f')-(top*19)[...,None]
    base=mix(base,water,(moist*(1.-top*.83))[...,None])
    n=normal(height,.47)
    mr=np.full(n.shape,255,'uint8')
    mr[:,:,1]=color(135+tone*3.4-53*moist+top*5.65)
    L.triple(5,'Lids',n,color(base),mr,.57)
    L.update(5,spec=.63)
    # The original guard skirts extend almost 19 cm into the head. Terminate
    # the fully concealed region inside the orbit. Keep the visible lens untouched.
    lens,_,_=data(L.g,6)
    deep=np.maximum(147.-lens[:,2],0.)
    lens[:,2]=np.maximum(lens[:,2],147.)-16*np.tanh(deep/16.)
    L.part(6,POSITION=lens*.001)
if __name__=='__main__':
    L=Layer(PAIR[1],sys.argv[1])
    lids(L);L.save()
