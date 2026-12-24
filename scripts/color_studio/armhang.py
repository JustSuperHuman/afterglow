"""Check the shoulder, upper arm and lateral ribs in a common torso frame."""
from studio import *
from bend_view import ready
from sleeve import frames
from clay import render,vertex_normals
from film_check import motions
from batched_response import coefficients
from pose_bank import bank
from pressure import identify
from motion import synthetic,helper_rotations,original
from closest import evaluate
from collision import Surface,set_num_threads
import argparse,cv2,torch

def lowered(a,rows):
    local={}
    for s,k in zip(SIDES,[1.,-1.]):
        z=np.array([0.,0.,1.])
        x=np.array([1.,0.,0.])
        y=np.array([0.,-k,0.])
        spread,plane,twist,flex,hike,protract,roll=np.radians(np.array(rows,float)).T
        local[s+'Shoulder']=C=orient(y,protract)@orient(z,k*hike)
        # Aim in the torso frame, independent of the clavicle's orientation.
        R=orient(x,-plane)@orient(z,k*(spread-np.pi/2))
        local[s+'Arm']=C.swapaxes(-1,-2)@R@orient(a.axis(s+'Arm',s+'ForeArm'),k*twist)
        local[s+'ForeArm']=orient(y,flex)@orient(a.axis(s+'ForeArm',s+'Hand'),k*roll)
    return synthetic(a,local)

def select(a,keys,bankname='pathTrialJ',motion='stage120'):
    samples=[];lib=None
    for key in keys:
        if key=='T':samples.append(a.bind(1)[0])
        elif key.startswith('@'):
            values=list(map(float,key[1:].split(',')))
            values=values+[0.,3.,6.,14.,-3.,3.,-18.][len(values):]
            samples.append(lowered(a,[values])[0])
        elif key.isnumeric():
            if lib is None:lib=bank(a,bankname)[0]
            samples.append(lib[int(key)])
        else:
            name,f=key.split('/')
            src=W/'perform'/motion/a.who/(name+'.npz')
            samples.append(np.load(src)['mat'][int(f)])
    m=a.canonical(np.stack(samples).astype(float),'Spine2')
    m=helper_rotations(a,m,a.profile or original)
    w=coefficients(a,m) if a.profile else np.stack([a.weights(x)for x in m])
    return m,w

def tissue(a,m,w,side):
    s=1 if side=='Left'else -1
    x,y,z=a.p.T
    u=x*s
    mask=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(u>0.)&(u<a.elbow+.061)&(y>a.hh-.461)
    ids=np.where(mask)[0]
    base=u[ids]
    start=a.head(side+'Arm')[0]*s
    stop=a.head(side+'ForeArm')[0]*s
    lut=np.full(len(x),-1);lut[ids]=np.arange(len(ids))
    f=lut[a.f[mask[a.f].all(1)]]
    body=(base<start-.004)
    surf=Surface(a.p[ids],f[body[f].all(1)])
    zones=(base-start)/(stop-start)
    probe=np.where(zones>.136)[0]
    skin=Skin(a,ids,normals=False)
    results=[]
    for n in range(0,len(m),20):
        q=1000.*to_np(skin.evaluate(m[n:n+20],w[n:n+20],False)[0])
        near=evaluate(q,surf.f,surf.nodes,q[:,probe])
        dist=near[:,:,0].copy()
        boundary=dist<-.05
        if boundary.any():
            from scipy.spatial import cKDTree
            for j in np.flatnonzero(boundary.any(1)):
                k=boundary[j]
                p=q[j,probe[k]]-near[j,k,:1]*near[j,k,1:]
                index=np.flatnonzero(body)[cKDTree(q[j,body]).query(p)[1]]
                invalid=(base[index]>start-.017)|(a.p[ids[index],1]<a.hh-.431)
                dist[j,np.flatnonzero(k)[invalid]]=abs(dist[j,np.flatnonzero(k)[invalid]])
        values=[]
        for lo,hi in [(.16,.28),(.28,.42),(.42,.58),(.58,.74),(.74,.89),(.89,.985)]:
            use=(zones[probe]>=lo)&(zones[probe]<hi)
            d=dist[:,use]
            values.extend([d.min(1),np.sum(d<4.1,1)])
        results.append(np.stack(values,1))
    return np.concatenate(results)
def review(o):
    cv2.setNumThreads(2);torch.set_num_threads(4);set_num_threads(5)
    whole=[]
    for tag in o.tags:
        label=tag.split('+')[0]
        a=ready(o.who,label)
        m,w=select(a,o.keys,o.bank,o.motion)
        if '+raw' in tag:
            w[:,[i for i,k in enumerate(a.names)if 'Shoulder' in k or 'ArmPose' in k]]=0.
        if not o.quiet:
            for side in o.side:
                b=frames(a,side,m)
                val=tissue(a,m,w,side)
                print(a.who,tag,side,'axes in mm and min gap at 16 to 98% humerus, #pts within 4',flush=True)
                for j,key in enumerate(o.keys):
                    line=' '.join('/'.join(map(str,np.rint(b[z][j]).astype(int)))for z in ('A','E','H'))
                    print(key,line,val[j,::2].round(1).tolist(),val[j,1::2].astype(int).tolist(),flush=True)
        if o.px==0:continue
        x,y,z=a.p.T
        ids0=0 if o.head else 1
        mask=(a.first>=a.offsets[ids0])&(a.first<a.offsets[4])&(y>a.hh-.98)
        ids=np.where(mask)[0]
        lut=np.full(len(x),-1);lut[ids]=np.arange(len(ids))
        f=lut[a.f[mask[a.f].all(1)]]
        zero=np.zeros(len(f),'f')
        S=Skin(a,ids)
        q,N=map(to_np,S.evaluate(m,w))
        panels=[]
        for j,key in enumerate(o.keys):
            row=[]
            for angle in o.views:
                az=np.deg2rad(angle)
                eye=np.array([np.sin(az),o.rise,np.cos(az)])
                center=np.array(o.center)+np.array([0.,a.hh,0.])
                n=vertex_normals(q[j],f) if '+geo' in tag or o.geo else N[j]
                image=render(q[j],n,f,zero,center,eye,np.array([0.,1.,0.]),o.width,o.px,aa=o.aa)
                if o.crop:
                    k=int(o.px*o.crop*.5);image=image[k:-k].copy()
                row.append(image)
            line=np.hstack(row)
            cv2.putText(line,key+'  '+tag,(5,16),cv2.FONT_HERSHEY_DUPLEX,.39,(26,222,255),1,cv2.LINE_AA)
            panels.append(line)
        whole.append(np.vstack(panels));print(tag,len(panels),flush=True)
        del a,m,S,N,q
    if whole:assert cv2.imwrite(str(W/'review'/(o.out+'.png')),np.hstack(whole))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out');p.add_argument('who');p.add_argument('tags',nargs='+')
    p.add_argument('--keys',nargs='+',default=['@0','@8','@20','curl/0','curl/37','curl/60','lunge/56'])
    p.add_argument('--bank',default='pathTrialJ')
    p.add_argument('--motion',default='stage120')
    p.add_argument('--side',nargs='+',default=['Left','Right'])
    p.add_argument('--views',nargs='+',type=float,default=[0])
    p.add_argument('--center',nargs=3,type=float,default=[0.,-.24,0.])
    p.add_argument('--rise',type=float,default=.004)
    p.add_argument('--width',type=float,default=.98)
    p.add_argument('--crop',type=float,default=.31)
    p.add_argument('--px',type=int,default=405)
    p.add_argument('--aa',type=int,default=1)
    p.add_argument('--head',action='store_true');p.add_argument('--geo',action='store_true')
    p.add_argument('--quiet',action='store_true')
    review(p.parse_args())

