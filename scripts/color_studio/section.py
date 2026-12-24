"""True sections through the bent limb, in the joint's angle bisector frame, millimetres."""
from studio import *
from figure_study import bank
from bend_view import ready
from domain import Patch
from mold import pose
from motion import helper_rotations,hinges
import torch,cv2,argparse

def project(a,p,m):
    ids=[a.idx[k] for k in p.bones[1:]]
    knee=p.group=='Knee'
    x,b,z=position(m,a.jp)[:,ids].transpose(1,0,2)
    u,t=norm(x-b),norm(z-b)
    up=norm(u-t)
    angle=np.rad2deg(np.arccos(np.clip(np.sum(-u*t,1),-1,1)))
    front=m[:,ids[0],:3,:3]@np.array([0.,0.,1. if knee else -1.])
    front=norm(front-up*np.sum(front*up,1,keepdims=True))
    alpha=step((np.linalg.norm(u+t,axis=1,keepdims=True)-.09)/.58)
    ext=norm(front+(-norm(u+t)-front)*alpha)
    # Positive transverse axis faces the lateral femoral condyle or the lower edge of the T-pose arm.
    tx=norm(np.cross(up,ext))*(-1 if knee and p.side=='Right' else -1 if not knee and p.side=='Right' else 1)
    return b*1e3,np.stack([tx,up,ext],axis=2),angle

def section(v,f,xyz,k,location):
    sel=v[:,k]-location
    mask=sel[f]>=0
    faces=f[mask.any(1)&~mask.all(1)]
    a=faces.ravel();b=np.roll(faces,-1,axis=1).ravel()
    ix=(sel[a]>=0)!=(sel[b]>=0)
    a,b=a[ix],b[ix]
    data=np.c_[v,xyz]
    cross=data[a]+(sel[a]/(sel[a]-sel[b]))[:,None]*(data[b]-data[a])
    return cross.reshape(-1,2,data.shape[1])

def geometry(a,p,style='actual',use=None):
    a.m,labels=bank(a,p.group,p.side,style)
    if use:a.m=a.m[use];labels=[labels[i]for i in use]
    a.set_weights()
    _,q=pose(a,p.vertices)
    b,frame,deg=project(a,p,a.m)
    v=(q.numpy()*1000-b[:,None])@frame
    return v,labels

def draw(v,f,xyz,k,where,n):
    i,j=[(2,1),(2,0),(0,1)][k]
    extent=145
    xy=lambda a:np.rint(n*.5-a*((n-1)*.5/extent)).astype(np.int32)
    image=np.full((n,n,3),18,np.uint8)
    for w in np.arange(-140,141,20):
        value=(63,63,62) if not w else (35,35,35)
        cv2.line(image,(xy(w),0),(xy(w),n),value,1)
        cv2.line(image,(0,xy(w)),(n,xy(w)),value,1)
    for a,b in section(v,f,xyz,k,where):
        index=np.clip(int((a[4]+100)//20),0,9)
        col=[(255,108,60),(255,156,70),(255,200,65),(255,239,116),(131,255,99),(15,252,254),(49,187,255),(58,134,249),(81,95,236),(133,71,217)][index]
        cv2.line(image,xy(a[[i,j]]),xy(b[[i,j]]),col,2,cv2.LINE_AA)
    cv2.putText(image,str(where),(10,n-10),cv2.FONT_HERSHEY_DUPLEX,.5,(213,213,218),1,cv2.LINE_AA)
    return image

def run(opt):
    for who in ([opt.who]if opt.who else PAIR):
        a=ready(who,opt.tag)
        for part in opt.parts:
            p=Patch(a,part,opt.side)
            v,labels=geometry(a,p,opt.style,opt.columns)
            b,r,d=project(a,p,a.bind())
            xyz=(p.p-b[0])@r[0]
            result=[]
            for k in opt.directions:
                where=opt.locs if opt.locs else ([-30,-5,20]if k!=1 else [0,24])
                for loc in where:
                    row=[]
                    for q,label in zip(v,labels):
                        out=draw(q,p.faces,xyz,k,loc,opt.size)
                        cv2.putText(out,label+'  '+str(k),(10,20),cv2.FONT_HERSHEY_DUPLEX,.49,(219,219,219),1,cv2.LINE_AA)
                        row.append(out)
                    result.append(np.hstack(row))
            dst=W/'review'/f'{who}-section-{opt.suffix or opt.tag}-{part}.jpg'
            assert cv2.imwrite(str(dst),np.vstack(result),[cv2.IMWRITE_JPEG_QUALITY,97])
            print(dst.name,flush=True)
        del a
if __name__=='__main__':
    torch.set_num_threads(5)
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--suffix')
    p.add_argument('--style',default='actual')
    p.add_argument('--directions',type=int,nargs='+',default=[0,1])
    p.add_argument('--columns',type=int,nargs='+',default=[0,2,3,4])
    p.add_argument('--locs',type=int,nargs='+')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--parts',nargs='+',default=['Knee','Elbow'])
    p.add_argument('--side',default='Left')
    p.add_argument('--size',type=int,default=290)
    run(p.parse_args())
