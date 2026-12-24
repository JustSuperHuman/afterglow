"""Inspect matched views of a selected motion before and after balancing."""
from posture_check import *
from posture import balance
from clay import render,vertex_normals
import cv2
def run(o):
    a=ready(o.who,o.tag)
    prefs=json.loads((W/'test'/(o.test+'.json')).read_text())
    m,_,idx=live(o.cap,o.who)
    selected=np.searchsorted(idx,o.rows);assert np.all(idx[selected]==o.rows)
    m=m[selected]
    base=position(m,a.jp)
    from attachments import head
    hair=head(a,True)
    f=np.concatenate((a.f,hair.f+len(a.p)))
    ids=np.arange(len(a.p))
    skin=Skin(a,ids,normals=False)
    values=[]
    cameras=[]
    up=np.array([0.,1.,0.])
    for j,row in enumerate(o.rows):
        hip=a.idx['Hips']
        axis=m[j,hip,:3,0]
        axis=norm(axis-up*(axis@up))
        if o.rotation:
            axis=orient(up,np.deg2rad(o.rotation))@axis
        center=base[j,hip].copy()
        if o.center=='waist':center[1]+=.025
        else:
            foot=base[j,[a.idx[x+'Foot']for x in SIDES]]
            center=(base[j,a.idx['Head']]+np.mean(foot,axis=0)+center)*.3333333
        cameras.append((center,axis))
    for k in o.actions:
        if prefs[k] and 'bank' in prefs[k]:
            T=live(prefs[k]['bank'],o.who)[0][selected]
        else:T=chain(a,m,prefs[k]) if prefs[k] else m
        y=helper_rotations(a,T.copy(),{k:v for k,v in a.profile.items()if k!='Thumb'},copy=False)
        w=coefficients(a,y,10)
        images=[]
        verts=to_np(skin.evaluate(y,w,False)[0])
        verts=np.concatenate([verts,hair.evaluate(y)],1)
        for j,row in enumerate(o.rows):
            center,axis=cameras[j]
            q=verts[j];n=vertex_normals(q,f)
            v=render(q,n,f,np.zeros(len(f)),center,axis,up,o.width,o.px,1)
            cv2.putText(v,f'{row} | {k}',(12,o.px-10),cv2.FONT_HERSHEY_SIMPLEX,.45,(238,228,212),1,cv2.LINE_AA)
            images.append(v)
        values.append(np.concatenate(images,1))
    cv2.imwrite(str(W/'review'/(o.dest+'.png')),np.concatenate(values,0))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('test');p.add_argument('dest')
    p.add_argument('--tag',default='studio47');p.add_argument('--who',default='ms-color')
    p.add_argument('--cap',default='guard52');p.add_argument('--actions',type=int,nargs='+',default=[0,2])
    p.add_argument('--rotation',type=float,default=0.)
    p.add_argument('--px',type=int,default=324);p.add_argument('--width',type=float,default=1.62);p.add_argument('--center',default='whole')
    p.add_argument('--rows',type=int,nargs='+',default=[3180,3662,3313,3412])
    torch.set_num_threads(4);cv2.setNumThreads(1)
    run(p.parse_args())
