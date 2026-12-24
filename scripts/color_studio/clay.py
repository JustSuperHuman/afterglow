"""Small orthographic renderer for high-frequency surface defects in moving limbs."""
import sys
import numpy as np
import cv2
from numba import njit
from studio import W, PAIR, Model, Skin, position, norm, to_np
from quality import classify

@njit(cache=True)
def raster(p,f,n,col,h,w):
    buf=np.full((h,w),-1.e5,np.float32)
    out=np.zeros((h,w,4),np.float32)
    for r in range(len(f)):
        a,b,c=f[r,0],f[r,1],f[r,2]
        x,y,d=p[a,0],p[a,1],p[a,2]
        xx,yy,j=p[b,0],p[b,1],p[b,2]
        xxx,yyy,k=p[c,0],p[c,1],p[c,2]
        xa,ya,xb,yb=xx-x,yy-y,xxx-x,yyy-y
        den=xa*yb-xb*ya
        if abs(den)<.00001: continue
        lo=max(0,int(np.ceil(min(x,xx,xxx))))
        hi=min(w,int(np.floor(max(x,xx,xxx)))+1)
        if hi<=lo: continue
        for v in range(max(0,int(np.ceil(min(y,yy,yyy)))),min(h,int(max(y,yy,yyy))+1)):
            for u in range(lo,hi):
                s=((u-x)*yb-(v-y)*xb)/den
                t=((v-y)*xa-(u-x)*ya)/den
                if s<-.00001 or t<-.00001 or s+t>1.00001:continue
                o=1-s-t
                z=d*o+j*s+k*t
                if z<=buf[v,u]:continue
                buf[v,u]=z
                for l in range(3):
                    out[v,u,l]=n[a,l]*o+n[b,l]*s+n[c,l]*t
                out[v,u,3]=col[r]
    return buf,out

@njit(cache=True)
def ao(z,r):
    h,w=z.shape
    shade=np.ones((h,w),np.float32)
    for k in range(10):
        ang=np.pi*2*k/10
        for st in (3,8,19,42,83):
            d=max(st*r/480,1)
            dy=int(round(np.sin(ang)*d))
            dx=int(round(np.cos(ang)*d))
            for v in range(max(0,-dy),min(h,h-dy)):
                for u in range(max(0,-dx),min(w,w-dx)):
                    if z[v,u]<-1.e4: continue
                    diff=z[v+dy,u+dx]-z[v,u]
                    if diff<.38*d or diff>220*r/480:continue
                    shade[v,u]-=.023*min(1.,(diff/d-.38)*.49)
    return shade


def vertex_normals(p,f):
    q=p[f]
    x=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    y=np.zeros_like(p)
    for i in range(3):
        for j in range(3):
            y[:,j]+=np.bincount(f[:,i],x[:,j],minlength=len(y))
    return norm(y)

def render(v,n,f,c,mid,axis,up,width,px=424,aa=1):
    h=w=px*aa
    axis=norm(axis)
    right=norm(np.cross(up,axis))
    top=norm(np.cross(axis,right))
    basis=np.array([right,top,axis]).T
    p=(v-mid)@basis*w/width
    p[:,0]+=w/2;p[:,1]=h/2-p[:,1]
    z,g=raster(p.astype('f'),f.astype('i'),(n@basis).astype('f'),c.astype('f'),h,w)
    occupied=z>-1.e4
    normals=norm(g[:,:,:3])
    nlight=np.clip(normals@norm(np.array([-.44,.82,.55])),0,1)
    rim=np.clip(normals@norm(np.array([.93,.32,-.32])),0,1)
    bounce=np.clip(normals@norm(np.array([-.3,-.8,.1])),0,1)
    hi=np.clip(normals@norm(np.array([-.24,.42,.9])),0,1)**27
    value=(.32+.52*nlight+.41*rim+.17*bounce+.19*hi)*ao(z,w)
    skin=np.array([.82,.90,1.]).reshape(1,1,3)
    color=value[:,:,None]*skin
    error=g[:,:,3,None]
    if np.any(error):
        c1=np.array([.21,.49,1.]);c2=np.array([1.,.56,.18])
        mix=np.clip(abs(error)*.94,0,.94)
        color=color*(1-mix)+np.where(error>0,c1,c2)*mix*(.80+.34*value[:,:,None])
    color[~occupied]=[.14,.12,.10]
    img=np.clip(color*255,0,255).astype('B')
    if aa>1:img=cv2.resize(img,(px,px),interpolation=cv2.INTER_AREA)
    return img


def diagnostic(a,i,region,v,n,force=None,angles=3,px=406):
    # Localize the joint under the highest strain, independently of camera heading.
    edges=a.edges
    reg,names=classify(a,a.p[edges].mean(1))
    keep=(reg==names.index(region)+1)&(a.length>.0015)
    l,r=edges[keep].T
    ratio=np.linalg.norm(v[l]-v[r],axis=1)/a.length[keep]
    strain=np.maximum(ratio-1.3,0)**2+np.maximum(.67-ratio,0)**2
    left=a.p[l,0]>0
    sign=1 if strain[left].sum()>strain[~left].sum() else -1
    sign=force or sign
    s='Left' if sign==1 else 'Right'
    regiondef={
      'shoulder':('Spine2','Arm','ForeArm',.431,(.102,.332)),
      'elbow':('Arm','ForeArm','Hand',.354,(.301,a.elbow+.192)),
      'wrist':('ForeArm','Hand','HandMiddle1',.22,(a.hand-.161,a.hand+.13)),
      'fingers':('ForeArm','Hand','HandMiddle1',.26,(a.hand-.10,1.3)),
      'hip':('Spine1','UpLeg','Leg',.60,(a.hy-.35,a.hy+.235)),
      'knee':('UpLeg','Leg','Foot',.453,(a.knee-.263,a.knee+.265)),
      'ankle':('Leg','Foot','ToeBase',.336,(0,.308)),
      'waist':('Neck','Spine1','Hips',.53,(a.hy-.156,a.hy+.48))
    }
    first,second,third,width,rng=regiondef[region]
    m=a.m[i]
    heads=position(m,a.jp)
    def head(b):return heads[a.idx[s+b if s+b in a.idx else b]]
    before,joint,after=head(first),head(second),head(third)
    ray1,ray2=norm(before-joint),norm(after-joint)
    bisect=norm(ray1+ray2)
    axis=norm(np.cross(ray1,ray2))
    orient=norm(ray1-ray2)
    ref=m[a.idx['Spine2' if region=='shoulder' else 'Hips'],:3,:3]
    outside=ref[:,0]*sign
    if outside@axis<0:axis=-axis
    mid=joint
    rest=a.p[a.f].mean(1)
    if region in ('shoulder','elbow','wrist','fingers'):
        use=(rest[:,0]*sign>(-.10 if region=='shoulder' else rng[0]))&(rest[:,0]*sign<rng[1]+.061)&(rest[:,1]>a.hh-.337)
    else:
        use=(rest[:,1]>rng[0])&(rest[:,1]<rng[1])
        if region not in ('hip','waist'):use&=rest[:,0]*sign>0
    f=a.f[use]
    if region=='shoulder':
        up=ref[:,1];forward=ref[:,2]
        mid=joint-.05*up
        views=[(forward+.27*outside,up), (outside-.53*up+.67*forward,up),(-forward+.48*outside,up)]
    elif region in ('hip','waist'):
        mid=joint-.05*ref[:,1]-.042*outside
        up=ref[:,1];forward=ref[:,2]
        views=[(forward+.18*outside-.26*up,up),(outside+.5*forward,up),(-forward+.34*outside-.23*up,up)]
    else:
        if region in ('fingers','wrist'):
            mid+=ray2*(.086 if region=='fingers' else .013)
        if region=='ankle':mid+=ray2*.055
        if region=='knee':mid+=bisect*.038
        if region=='elbow':mid+=bisect*.028
        views=[(axis+.225*bisect,orient),(bisect+.40*axis,orient),(-bisect+.65*axis,orient)]
    error=np.zeros(len(f),'f')
    surf=vertex_normals(v,a.f)
    tiles=[]
    for ax,up in views[:angles]:
        tiles.append(render(v,surf,f,error,mid,ax,up,width,px))
    # Add the actual stretched surface, with stress overlaid. Red is stretched, blue pinched.
    tri=v[f]
    e1=np.linalg.norm(tri-np.roll(tri,1,1),axis=2)
    bind=a.p[f]
    e0=np.linalg.norm(bind-np.roll(bind,1,1),axis=2)
    lens=e1/np.maximum(e0,.0006)
    positive=np.maximum(0,lens.max(1)-1.46)
    negative=np.maximum(0,.59-lens.min(1))*1.7
    error=positive-negative
    ax,up=views[0]
    tiles.append(render(v,n,f,error,mid,ax,up,width,px))
    strip=np.hstack(tiles)
    cv2.putText(strip,f'{i} {region} {s}',(10,25),cv2.FONT_HERSHEY_DUPLEX,.56,(50,206,255),1,cv2.LINE_AA)
    return strip,sign


def review(who,tag='baseline'):
    a=Model(who,tag).load().set_weights()
    mesh=Skin(a)
    data=np.load(W/'metrics'/f'{who}-baseline.npz')
    sel=[]
    for k,name in enumerate(data['groups']):
        h=data['hits'][:,k]
        particular={'elbow':'hammer-curl','knee':'front-squat','hip':'front-squat','shoulder':'standing-overhead','ankle':'lunge','wrist':'standing-arnold'}
        indices=[int(h[:,2].argmax()),int(h[:,5].argmax()),int(h[:,3].argmax())]
        if name in particular:
            shot=next(j for j,v in enumerate(a.labels) if particular[name] in v)
            indices.insert(0,shot+5)
        sel+=[(j,name) for j in dict.fromkeys(indices)][:3]
    rows={}
    for first in range(0,len(sel),5):
        todo=sel[first:first+5]; indices=[x[0] for x in todo]
        V,N=mesh.evaluate(a.m[indices],a.coefs[indices])
        for (i,region),v,n in zip(todo,to_np(V),to_np(N)):
            strip,sign=diagnostic(a,i,region,v,n)
            rows.setdefault(region,[]).append(strip)
            print(who,i,region,a.labels[i],sign,flush=True)
    for k,strips in rows.items():
        cv2.imwrite(str(W/'review'/f'{who}-{tag}-{k}.jpg'),np.vstack(strips),[cv2.IMWRITE_JPEG_QUALITY,94])


if __name__=='__main__':
    for tag in sys.argv[1:] or ['baseline']:
        for who in PAIR: review(who,tag)
