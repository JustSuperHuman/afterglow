"""Matched cameras on the shoulder, biceps and elbow. The diagnostic grid is
in rest-space millimetres and material meridians, so the same intervals can be
compared under any rotation. No overlay is stored in a character asset.
"""
from thorax_view import *
from clay import raster
from scipy.interpolate import PchipInterpolator
from cycle_eval import Reader
from threadpoolctl import threadpool_limits

def sectors(a,side,P):
    sg=1 if side=='Left' else -1
    A=a.head(side+'Arm')*1000.
    B=a.head(side+'ForeArm')*1000.
    scale=300./np.linalg.norm(B-A)
    x,y,z=((P-A)*[sg,1.,1.]*scale).T
    def interp(v):
        return PchipInterpolator([5.,63.,104.,150.,190.,226.,259.,308.],v)(np.clip(x,5.,308.))
    fem=a.who==PAIR[1]
    yc=interp([-18,-10,-9,-13,-15,-16,-15,-12] if fem else [-24,-24,-17,-19,-20,-21,-23,-23])
    zc=interp([-7,-15,-19,-22,-27,-31,-31,-25] if fem else [21,21,17,7,6,9,13,14])
    Y=y-yc
    Z=(z-zc)*(.92 if fem else .8)
    return x,y,z,Y,Z

def grid(a,side,P,img,v,f,mid,axis,up,width,px):
    x,y,z,Y,Z=sectors(a,side,P)
    uv=np.c_[x,Y,Z]
    axis=norm(axis)
    right=norm(np.cross(up,axis))
    top=norm(np.cross(axis,right))
    basis=np.array([right,top,axis]).T
    p=(v-mid)@basis*px/width
    p[:,0]+=px/2;p[:,1]=px/2-p[:,1]
    d,g=raster(p.astype('f'),f.astype('i'),uv.astype('f'),np.zeros(len(f),'f'),px,px)
    X,U,V=g[:,:,:3].transpose(2,0,1)
    T=np.rad2deg(np.arctan2(V,U))
    inside=(d>-1e4)&(X<303)&(X>-58)
    out=img.astype(float)
    def mark(t,span,radius,c):
        mix=step((radius-abs((t+span*.5)%span-span*.5))/radius)*inside
        out[:]=out*(1.-.75*mix[:,:,None])+np.array(c)*(.75*mix[:,:,None])
    mark(X,30.,2.3,[246,170,63])
    mark(X,90.,3.1,[233,92,4])
    mark(T,30.,3.7,[69,183,248])
    mark(T,90.,4.85,[46,70,245])
    return np.rint(out).astype('uint8')

def renderPanel(o):
    rows=[]
    for tag in o.tags:
        a=ready(o.who,tag)
        side=o.side
        if o.bank:m=Reader(a,o.bank).matrices(np.asarray(o.keys,int))
        else:m=inputs(a,o.keys,clips=o.clips)
        M=a.canonical(m,'Spine2')
        w=coefficients(a,M,1)
        use=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
        if not o.full:use&=(a.p[:,1]>a.hh-.65)
        ids=np.flatnonzero(use)
        lut=np.full(len(use),-1);lut[ids]=np.arange(len(ids))
        f=lut[a.f[use[a.f].all(1)]]
        P=a.p[ids].astype(float)*1.e3
        q,n=Skin(a,ids).evaluate(M,w)
        q=to_np(q);n=to_np(n)
        pos=position(M,a.jp)
        shoulder=pos[:,a.idx[side+'Arm']]
        elbow=pos[:,a.idx[side+'ForeArm']]
        mid=shoulder*(1.-o.aim)+elbow*o.aim+np.array(o.offset)
        up=np.array([0.,1.,0.])
        for i,k in enumerate(o.keys):
            panels=[]
            if o.geo:n[i]=vertex_normals(q[i],f)
            for yaw in o.views:
                az=np.deg2rad(yaw)
                axis=np.array([np.sin(az),o.rise,np.cos(az)])
                img=render(q[i],n[i],f,np.zeros(len(f)),mid[i],axis,up,o.width,o.px,aa=o.aa)
                if o.grid:img=grid(a,side,P,img,q[i],f,mid[i],axis,up,o.width,o.px)
                panels.append(img)
            row=np.hstack(panels)
            cv2.putText(row,tag+' '+k,(5,18),cv2.FONT_HERSHEY_DUPLEX,.43,(92,200,255),1,cv2.LINE_AA)
            rows.append(row)
    idx=np.arange(len(rows)).reshape(len(o.tags),len(o.keys)).T.ravel()
    path=W/'review'/(o.id+'.jpg')
    assert cv2.imwrite(str(path),np.vstack([rows[i]for i in idx]),[cv2.IMWRITE_JPEG_QUALITY,97])
    print(path,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('id');p.add_argument('tags',nargs='+')
    p.add_argument('--who',default='mr-color');p.add_argument('--side',default='Left')
    p.add_argument('--keys',nargs='+',default=['curl/0','curl/59','press/34','press/59'])
    p.add_argument('--bank');p.add_argument('--clips',default='staged34')
    p.add_argument('--views',nargs='+',type=float,default=[0.,39.,83.,128.])
    p.add_argument('--offset',type=float,nargs=3,default=[0.,.012,0.])
    p.add_argument('--grid',action='store_true');p.add_argument('--geo',action='store_true')
    p.add_argument('--full',action='store_true')
    for k,v in dict(px=305,aa=2,width=.488,rise=.043,aim=.452).items():p.add_argument('--'+k,type=type(v),default=v)
    torch.set_num_threads(3);set_num_threads(3);cv2.setNumThreads(2)
    with threadpool_limits(limits=1,user_api='blas'):
        renderPanel(p.parse_args())
