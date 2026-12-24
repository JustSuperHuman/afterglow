"""Register the existing lit test to the exact posed shoulder surface, in camera space."""
from astraskin_raised_views import *
from setlist import track,press,arnold
def project(settings,points,scale=1536):
    target,az,elevation,span,lens=settings
    a,b=np.radians((az,elevation))
    view=np.array([np.sin(a)*np.cos(b),-np.cos(a)*np.cos(b),np.sin(b)])
    right=np.array([np.cos(a),np.sin(a),0])
    up=np.cross(view,right)
    q=points[..., [0,2,1]]*[1.,-1.,1.] - target
    distance=lens/36.*span
    depth=q@view
    f=scale/span/(1.-depth/distance)
    uv=(q@np.stack([right,-up]).T)*f[...,None]
    return np.column_stack([uv+np.array([.5*scale*9./16,.5*scale]),depth*1000.]).astype('f')
def pos(p,key,cam=1):
    move=press if key.startswith('press')else arnold
    frame=int(key[len(move.slug):])
    with np.load(W/'perform'/'fashion148'/p.who/(move.slug+'.npz')) as clip:
        spine=clip['mat'][frame,clip['names'].tolist().index('Spine2')]
        settings=track(p.who,move,cam,frame/(len(clip['w'])-1))
    j=p.names.tolist().index(key)
    def mapped(q):
        world=q*1.e-3@spine[:3,:3].T+spine[:3,3]
        return project(settings,world)
    points=mapped(p.q[j])
    z,buf=raster(points,p.f,p.c,np.arange(len(p.f),dtype='f'),1536,864)
    ix=np.where(z>-1.e4,buf[:,:,3],-1).astype(np.int32)
    dev=p.q[j]-p.q0[j]
    rel=dot(dev,p.n[j])
    return SimpleNamespace(px=points,z=z,index=ix,r=buf[:,:,:3],dev=dev,disp=rel,face=rel[p.f].mean(1)[ix],
                           prior=mapped(p.q0[j]),q=p.q[j],n=p.n[j],j=j)
def lit(frame):
    path=W/'studio/film148/mr-color/5-press/2'/f'{frame:04d}.png'
    return cv2.imread(str(path))
def locate(p,frame):
    m=pos(p,'press'+str(frame),1)
    img=lit(frame)
    Y=cv2.GaussianBlur(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype('f'),(0,0),1.2)
    spot=(m.index>=0)&(abs(m.face)>.1)&(np.abs(m.r[:,:,0])<145)&(abs(m.r[:,:,1])<85)
    yy,xx=np.nonzero(spot)
    x0,x1,y0,y1=xx.min()-38,xx.max()+37,yy.min()-58,yy.max()+32
    out=[]
    code=img.copy()
    g=(m.face/12.).clip(-1,1)*.8*(m.index>=0)
    code=(code*(1.-abs(g[:,:,None]))+np.where(g[:,:,None]>0,[20.,105.,251.],[232.,181.,47.])*abs(g[:,:,None])).astype('B')
    levels=img.copy()
    for j in [0,1]:
        v=m.r[:,:,j]
        for t in np.arange(-120,121,20):
            mask=(v>=t).astype('B')
            edge=(cv2.dilate(mask,np.ones((2,2),'B'))-mask)>0
            levels[edge&spot]=([55.,241.,244.]if not j else [255.,131.,54.])if t==0 else([81.,174.,186.]if not j else[176.,108.,53.])
    for src in [img,code,levels]:
        tile=src[y0:y1,x0:x1]
        out.append(cv2.resize(tile,None,fx=2.7,fy=2.7,interpolation=cv2.INTER_LINEAR))
    sheet=np.hstack(out)
    cv2.imwrite(str(OUT/f'mr-press-{frame}-register.jpg'),sheet,[cv2.IMWRITE_JPEG_QUALITY,96])
    print('bbox',frame,x0,y0,x1,y1)
    for y in range(int(yy.min()),int(yy.max()),8):
        selected=np.flatnonzero(spot[y])
        if len(selected)<8:continue
        X0,X1=int(selected.min()),int(selected.max())
        x=int(selected[Y[y,selected].argmax()])
        nadir=selected[m.face[y,selected].argmin()]
        v=np.rint([x,y,Y[y,x],*m.r[y,x],m.face[y,x],nadir,m.face[y,nadir],*m.r[y,nadir][:2]]).astype(int)
        print(*v)
if __name__=='__main__':
    p=read('mr-color')
    for f in (34,59):locate(p,f)
