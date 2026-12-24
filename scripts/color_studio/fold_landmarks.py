"""Silhouettes, section profiles and skin coordinates around each moving elbow.
Coordinate axes are anatomical and independent of camera heading and pose bank.
"""
from armhang import *
from domain import Patch
from section import project,section
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
import gc
from clay import raster
def ray(v,f,cam,up,origin,width,k=416):
    axis=norm(cam)
    right=norm(np.cross(up,axis));top=norm(np.cross(axis,right))
    R=np.stack([right,top,axis],-1)
    p=(v-origin)@R*k/width
    p[:,0]+=k*.5;p[:,1]=k*.5-p[:,1]
    z,g=raster(p.astype('f'),f.astype('i'),v.astype('f'),np.zeros(len(f),'f'),k,k)
    return z,g[:,:,:3]
def sample(a,who,m,w,o):
    p=Patch(a,'Elbow',o.side)
    raw=1000.*a.p[p.ix]
    ids=p.ix
    f=p.faces
    I=1 if o.side=='Left' else -1
    B=a.head(o.side+'ForeArm')*1e3
    x,y,z=(raw-B).T
    u=np.column_stack((-y,-x*I,-z))
    V,N=Skin(a,ids).evaluate(m,w)
    V=1000.*to_np(V);N=to_np(N)
    b,T,d=project(a,p,m)
    local=(V-b[:,None])@T
    print('origin',who,np.round(B,1),'theta',d.round(1))
    panels=[]
    for idx,(q,key) in enumerate(zip(local,o.keys)):
        pts=V[idx]
        tt=T[idx];tx,ty,tz=tt.T
        off=np.array([12. if who==PAIR[1] else 19.,0.,-o.shift])
        center=b[idx]+tt@off
        normals=N[idx] if o.source else vertex_normals(pts,f)
        photos=[];color=np.zeros(len(f))
        if o.color:
            color=np.mean(u[f,o.color-1],axis=1)/80.
        for view in o.view:
            phi=np.deg2rad(view)
            axis=-np.cos(phi)*tx+np.sin(phi)*tz
            tile=render(pts,normals,f,color,center,axis,ty,o.width,o.px,o.aa)
            if o.inspect:
                plane,pos=ray(pts,f,axis,ty,center,o.width,o.px)
                np.savez(W/'metrics'/f'{o.name}-{who[:2]}-{key.replace("/","_")}-{view}.npz',pos=pos,skin=u,pts=pts,p=raw,idx=a.first[ids],xyz=q,axis=axis,T=tt,center=center,width=o.width,px=o.px)
            cv2.putText(tile,key+'  '+str(round(d[idx]))+' deg '+str(view),(13,25),cv2.FONT_HERSHEY_DUPLEX,.5,(50,206,255),1,cv2.LINE_AA)
            photos.append(tile)
        if o.table:
            for r in [130,105,80,55,30,15,5,-5,-15,-30,-55,-80,-105,-130]:
                cross=section(q,f,u,1,r).reshape(-1,6)
                if not len(cross):continue
                x,z=cross[:,0],cross[:,2]
                ln=np.round([x.min(),x.max(),z.min(),z.max()],1)
                k=cross[[x.argmin(),x.argmax(),z.argmin(),z.argmax()],3:]
                print(key,r,'xz',ln,'material',k.round().astype(int).tolist())
        panels.append(np.hstack(photos))
    return np.vstack(panels)
def run(o):
    cv2.setNumThreads(2);set_num_threads(4);torch.set_num_threads(2)
    for who in ([o.who] if o.who else PAIR):
        o.keys=[k.replace('flexion','curl' if who==PAIR[0] else 'wide')for k in basekeys]
        views=[]
        for tag in o.tags:
            a=ready(who,tag)
            m,w=select(a,o.keys,motion=o.motion)
            screen=sample(a,who,m,w,o)
            cv2.putText(screen,tag,(12,screen.shape[0]-12),cv2.FONT_HERSHEY_DUPLEX,.58,(190,190,190),1,cv2.LINE_AA)
            views.append(screen)
            del a;gc.collect()
        cv2.imwrite(str(W/'review'/f'{o.name}-{who[:2]}.png'),np.hstack(views))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('tags',nargs='+')
    p.add_argument('--who',choices=PAIR);p.add_argument('--side',default='Left')
    p.add_argument('--keys',nargs='+',default=['release/0','release/52','flexion/32','flexion/60'])
    p.add_argument('--view',type=int,nargs='+',default=[-24,0,36,90])
    p.add_argument('--motion',default='staged19')
    p.add_argument('--source',action='store_true');p.add_argument('--inspect',action='store_true');p.add_argument('--table',action='store_true')
    p.add_argument('--color',type=int,default=0)
    for k,v in [('px',410),('aa',2),('shift',35),('width',340)]:p.add_argument('--'+k,type=int,default=v)
    opts=p.parse_args();basekeys=opts.keys.copy()
    with threadpool_limits(limits=1,user_api='blas'):run(opts)

