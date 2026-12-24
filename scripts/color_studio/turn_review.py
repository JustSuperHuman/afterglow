"""Filmstrip of real-time collision correction at the exact same source times."""
from posture_check import *
from arm_field import controls,place,read,response
from arm_assess import restore
from attachments import head
from cycle_eval import Reader
from clay import render,vertex_normals
import cv2

def view(a,data,o,ids,skin,hair,f):
    m=data.matrices(ids)
    base=position(m,a.jp)
    c=controls(a,m)
    center=len(m)//2
    hip=a.idx['Hips'];up=np.array([0.,1.,0.])
    axis=m[center,hip,:3,0]
    axis=orient(up,np.deg2rad(o.rotation))@norm(axis-up*(axis@up))
    pos=base[center,hip].copy()
    pos[1]+=.21
    if o.focus=='hand':
        pos=base[center,a.idx['Spine2']].copy()
        pos=.54*pos+.46*base[center,[a.idx[s+'Hand']for s in SIDES]].mean(0)
    if o.focus=='body':
        feet=base[center,[a.idx[s+'Foot']for s in SIDES]]
        pos=(base[center,a.idx['Head']]+np.mean(feet,axis=0)+pos)*.3333333
    out=[]
    for tag in o.fields:
        if tag=='source':y=m;w=data.coefs(ids)
        else:
            u=response(*c[:2],read(a,tag))
            y=restore(a,m,place(a,m,u,c),False);w=coefficients(a,y,8)
        v=to_np(skin.evaluate(y,w,False)[0])
        v=np.concatenate([v,hair.evaluate(y)],axis=1)
        h=position(y,a.jp)[:,[a.idx[s+t]for t in ('ForeArm','Hand')for s in SIDES]]*1000.
        palm=controls(a,y)[5]
        drift=np.diff(np.concatenate([h,palm],axis=1),axis=0)
        print(tag,data.name(ids[center]),'elbow/wrist/palm steps, peak accel',
            np.round(np.linalg.norm(drift,axis=-1).max(axis=0),1),
            np.round(np.linalg.norm(np.diff(drift,axis=0),axis=-1).max(),1),flush=True)
        row=[]
        for j,q in enumerate(v):
            n=vertex_normals(q,f)
            z=render(q,n,f,np.zeros(len(f)),pos,axis,up,o.width,o.px,1)
            cv2.putText(z,f'{tag} {ids[j]}',(5,16),cv2.FONT_HERSHEY_DUPLEX,.39,(87,196,246),1,cv2.LINE_AA)
            row.append(z)
        out.append(np.hstack(row))
    return np.vstack(out)
def run(o):
    a=ready(o.who,o.tag);data=Reader(a,o.source)
    hair=head(a,True)
    f=np.concatenate((a.f,hair.f+len(a.p)))
    skin=Skin(a,np.arange(len(a.p)),normals=False)
    out=[]
    for k in o.centers:
        j=np.searchsorted(data.steps,k,side='right')-1
        t=data.steps[j]
        ids=t+(k-t+np.arange(-o.radius,o.radius+1)*o.stride)%data.frames[j]
        out.append(view(a,data,o,ids,skin,hair,f))
    assert cv2.imwrite(str(W/'review'/(o.dest+'.png')),np.vstack(out))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest');p.add_argument('who',choices=PAIR)
    p.add_argument('--tag',default='trial52');p.add_argument('--source',default='march66')
    p.add_argument('--centers',nargs='+',type=int,required=True)
    p.add_argument('--fields',nargs='+',default=['source','soft95'])
    p.add_argument('--radius',type=int,default=3);p.add_argument('--stride',type=int,default=1)
    p.add_argument('--focus',choices=['body','waist','hand'],default='waist')
    p.add_argument('--rotation',type=float,default=-79.);p.add_argument('--px',type=int,default=193)
    p.add_argument('--width',type=float,default=1.61)
    torch.set_num_threads(3);cv2.setNumThreads(1)
    run(p.parse_args())
