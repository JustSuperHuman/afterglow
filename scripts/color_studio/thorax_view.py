"""Matched views of the pectoral shelf, latissimus and axillary folds in thorax space."""
from studio import *
from bend_view import ready
from clay import render,vertex_normals
from batched_response import coefficients
from pose_bank import bank
import argparse,torch,cv2
from collision import set_num_threads

def inputs(a,keys,source='palm2',clips='stage120'):
    result=[]
    lib=None
    for key in keys:
        if key=='T':result.append(a.bind(1)[0])
        elif key.isnumeric():
            if lib is None:lib=bank(a,source)[0]
            result.append(lib[int(key)])
        else:
            move,frame=key.split('/')
            clip=np.load(W/'perform'/clips/a.who/(move+'.npz'))
            result.append(clip['mat'][int(frame)])
    return np.array(result).astype(float)

def collect(a,keys,source,strip=False,subset=False,full=False,clips='stage120'):
    poses=inputs(a,keys,source,clips)
    M=a.canonical(poses,'Spine2')
    w=coefficients(a,M) if a.profile else np.stack([a.weights(v)for v in M])
    if strip:w[:,[j for j,n in enumerate(a.names)if n.startswith(('ArmPose','ResponseLeftShoulder','ResponseRightShoulder'))]]=0.
    x,y,z=a.p.T
    use=(a.first>=a.offsets[0 if full else 1])&(a.first<a.offsets[4])&(np.abs(x)<(.27 if subset else .427))&(y>a.hh-.565)
    ids=np.where(use)[0]
    lut=np.full(len(x),-1);lut[ids]=np.arange(len(ids))
    f=lut[a.f[use[a.f].all(1)]]
    s=Skin(a,ids)
    q,n=s.evaluate(M,w)
    return to_np(q),to_np(n),f,ids

def show(o):
    set_num_threads(5);torch.set_num_threads(3);cv2.setNumThreads(2)
    panels=[]
    for version in o.versions:
        tag=version.split('+')[0]
        a=ready(o.who,tag)
        q,n,f,ids=collect(a,o.keys,o.source,'raw'in version,o.subset,o.head,o.clips)
        if 'geo'in version or o.geo:
            n=np.stack([vertex_normals(v,f) for v in q])
        mid=np.array([o.center[0],a.hh+o.center[1],o.center[2]])
        zero=np.zeros(len(f),'f')
        up=np.array([0.,1.,0.])
        rows=[]
        for i,key in enumerate(o.keys):
            line=[]
            for angle in o.views:
                az=np.deg2rad(angle)
                eye=np.array([np.sin(az),o.rise,np.cos(az)])
                img=render(q[i],n[i],f,zero,mid,eye,up,o.width,o.px,aa=o.aa)
                if o.crop:
                    start=int(o.px*o.crop*.5)
                    img=img[start:-start].copy()
                line.append(img)
            frame=np.hstack(line)
            cv2.putText(frame,key+' '+version,(6,18),cv2.FONT_HERSHEY_DUPLEX,.44,(26,222,255),1,cv2.LINE_AA)
            rows.append(frame)
        panels.append(np.vstack(rows))
        print(a.who,version,len(o.keys),'rows',flush=True)
        del a
    assert cv2.imwrite(str(W/'review'/(o.output+'.png')),np.hstack(panels))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output');p.add_argument('versions',nargs='+')
    p.add_argument('--who',default='mr-color');p.add_argument('--keys',nargs='+',default=['T','curl/0','squat/60','lunge/60','row/60','press/0','press/60'])
    p.add_argument('--clips',default='stage120')
    p.add_argument('--source',default='palm2')
    p.add_argument('--views',nargs='+',type=float,default=[0,55,119,180])
    p.add_argument('--width',type=float,default=.806)
    p.add_argument('--px',type=int,default=306)
    p.add_argument('--aa',type=int,default=2)
    p.add_argument('--crop',type=float,default=.33)
    p.add_argument('--rise',type=float,default=.035)
    p.add_argument('--center',type=float,nargs=3,default=[0.,-.134,0.])
    p.add_argument('--geo',action='store_true')
    p.add_argument('--subset',action='store_true')
    p.add_argument('--head',action='store_true')
    show(p.parse_args())
