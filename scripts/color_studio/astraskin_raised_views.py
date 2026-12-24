"""Diagnostic base-color and diffuse-light views. Both variants use the same UVs,
pose, light, crop and shadows. These intentionally omit normal and specular maps.
"""
from astraskin_raised_audit import *
from atlas_inventory import load
from clay import raster,ao
from numba import njit

def maps(who):
    a=Model(who,'raised148',weld=False)
    out={}
    for k in (1,2):
        mat=a.g.gltf['materials'][k]
        texture=mat['pbrMetallicRoughness']['baseColorTexture']['index']
        data=load(a.g,texture)
        if data.shape[2]==4:data=data[:,:,:3].copy()
        if max(data.shape)>4096:data=cv2.resize(data,(4096,4096),interpolation=cv2.INTER_AREA)
        out[k]=data
    return out

@njit(cache=True)
def coordinates(pos,tri,uv,buf):
    h,w=buf.shape
    out=np.zeros((h,w,2),np.float32)
    for j in range(h):
        for i in range(w):
            k=int(buf[j,i])
            if k<0:continue
            a,b,c=tri[k]
            x=pos[a,0];y=pos[a,1]
            dx=pos[b,0]-x;dy=pos[b,1]-y;ex=pos[c,0]-x;ey=pos[c,1]-y
            det=dx*ey-dy*ex
            if abs(det)<1e-7:continue
            t=((i-x)*ey-(j-y)*ex)/det;u=((j-y)*dx-(i-x)*dy)/det
            for l in range(2):out[j,i,l]=uv[k,0,l]*(1-t-u)+uv[k,1,l]*t+uv[k,2,l]*u
    return out

def render_crop(p,tex,q,n,mid,yaw,width,px=366,aa=1,over=None,plain=False,up=.05):
    h=w=px*aa
    a=np.deg2rad(yaw)
    view=norm(np.array([np.sin(a),up,np.cos(a)]))
    right=norm(np.cross([0.,1.,0.],view))
    top=norm(np.cross(view,right))
    basis=np.stack([right,top,view],1).astype('f')
    pos=((q-mid)@basis*(w/width)).astype('f')
    pos[:,0]+=w/2;pos[:,1]=h/2-pos[:,1]
    z,buf=raster(pos,p.f,(n@basis).astype('f'),np.arange(len(p.f),dtype='f'),h,w)
    seen=z>-1.e4
    face=np.where(seen,buf[:,:,3],-1).astype(np.int32)
    use=np.where(seen,p.slot[face],0)
    uv=coordinates(pos,p.f,p.uv,face)
    rgb=np.zeros((h,w,3),'f')
    for k in (1,2):
        if not (use==k).any():continue
        atlas=tex[k]
        scale=np.array([atlas.shape[1],atlas.shape[0]],'f')
        sample=cv2.remap(atlas,uv*scale-.5,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        rgb[use==k]=sample[use==k]
    normals=norm(buf[:,:,:3])
    light=np.maximum(0.,normals@norm(np.array([-.62,.6,.503])))
    bounce=np.maximum(0.,normals@norm(np.array([.72,-.21,.47])))
    L=.345+.63*light+.315*bounce
    if over is not None:
        # Major stretch overlay between 1.25x and 2x, for analysis only.
        m=np.clip((over[face]-1.25)/.75,0.,1.)
        T=np.stack([201.-145.*m,183.-95.*m,80.+174.*m],2)
        rgb=.26*rgb+.74*T
    if not plain:
        rgb=rgb*(np.sqrt(L)*ao(z,w))[:,:,None]
    rgb[~seen]=[40.,34.,30.]
    img=np.clip(rgb,0,255).astype('B')
    if aa>1:img=cv2.resize(img,(px,px),interpolation=cv2.INTER_AREA)
    return img
def panel(view,caption):
    title=np.full((29,view.shape[1],3),[38,32,29],np.uint8)
    cv2.putText(title,caption,(8,20),cv2.FONT_HERSHEY_DUPLEX,.45,(194,219,231),1,cv2.LINE_AA)
    return np.vstack([title,view])
def emit(name,rows):
    path=OUT/(name+'.jpg')
    assert cv2.imwrite(str(path),np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,97])
    print(path,flush=True)
def paired(p,tex,move,aa):
    who=p.who
    fem=who==PAIR[1]
    scale=.867 if fem else 1.
    width=440.*scale
    for angle in (54.,143.):
        rows=[]
        for tag in ('curl0',move+'34',move+'45',move+'59'):
            j=int(np.flatnonzero(p.names==tag)[0])
            q,n=p.q[j],p.n[j];before,nb=p.q0[j],p.nb[j]
            mid=np.array([213.*scale,p.hh-51.*scale,19. if fem else -7.])
            angle_geo=vertex_normals(q,p.f)
            hi=metric(p.b[p.f],q[p.f])[0]
            versions=[(before,nb,'Prior',None),(q,n,'Raised',None),
                      (q,angle_geo,'Raised geometry normals',None),(q,n,'Major stretch 1.25x to 2x',hi)]
            views=[panel(render_crop(p,tex,Q,N,mid,angle,width,328,aa,over=m),tag+'   '+title)
                   for Q,N,title,m in versions]
            rows.append(np.hstack(views))
        emit(who+'-'+move+'-'+str(int(angle)),rows)

def around(p,tex,move,aa):
    fem=p.who==PAIR[1]
    scale=.867 if fem else 1.
    mid=np.array([227.*scale,p.hh-65.*scale,17. if fem else -11.])
    widths=366.*scale
    angles=(34.,66.,89.,118.,164.)
    rows=[]
    for label in (move+'34',move+'59'):
        i=int(np.flatnonzero(p.names==label)[0])
        for tag,q,n in [('Prior',p.q0[i],p.nb[i]),('Raised',p.q[i],p.n[i])]:
            views=[panel(render_crop(p,tex,q,n,mid,yaw,widths,305,aa),f'{label}  {tag}    {yaw:.0f} deg')for yaw in angles]
            rows.append(np.hstack(views))
    emit(p.who+'-'+move+'-arc',rows)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--who',nargs='+',choices=PAIR,default=PAIR)
    parser.add_argument('--aa',type=int,default=1)
    parser.add_argument('--all',action='store_true')
    opt=parser.parse_args()
    for who in opt.who:
        p=read(who)
        tex=maps(who)
        main='press' if who==PAIR[0]else 'arnold'
        for move in (['press','arnold']if opt.all else[main]):
            paired(p,tex,move,opt.aa)
            around(p,tex,move,opt.aa)
        del p,tex
        gc.collect()
if __name__=='__main__':main()
