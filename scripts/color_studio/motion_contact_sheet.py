"""Inspect whole poses in a common frame for a targeted contact region."""
from pressure import *
from clay import render
import cv2

def inspect(a,sources,rows,output,width,space,focus):
    joints=[a.idx[side+name]for side in SIDES for name in ['UpLeg','Leg','Foot','Arm','ForeArm','Hand']]
    skin=Skin(a)
    gates=np.zeros(len(a.f),'f')
    lines=[]
    for source in sources:
        m,w,l=bank(a,source)
        M=m[rows].astype(float)
        if space!='stage':M=a.canonical(M,space)
        posed,normal=skin.evaluate(M,w[rows])
        images=[]
        for i,row in enumerate(rows):
            v,n=to_np(posed[i]),to_np(normal[i])
            if focus=='full':
                p=.5*(v.max(0)+v.min(0))
                scale=max(1.65,np.ptp(v,axis=0).max()*1.07)
            else:
                p=position(M[i,a.idx[focus]],a.head(focus))
                scale=1.33
            dirs=[np.array([.36,.15,1.]),np.array([1.,.17,-.18])]
            strip=np.hstack([render(v,n,a.f,gates,p,x,np.array([0.,1.,0.]),scale,width,aa=2)for x in dirs])
            cv2.putText(strip,str(row),(7,21),cv2.FONT_HERSHEY_DUPLEX,.47,(45,236,255),1,cv2.LINE_AA)
            images.append(strip)
        lines.append(np.vstack(images))
    file=W/'review'/(output+'.png')
    cv2.imwrite(str(file),np.hstack(lines));print(file,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('who');p.add_argument('output')
    p.add_argument('rows',nargs='+',type=int)
    p.add_argument('--sources',nargs='+',default=['palm2'])
    p.add_argument('--space',default='Hips')
    p.add_argument('--focus',default='full')
    p.add_argument('--width',type=int,default=242)
    args=p.parse_args()
    torch.set_num_threads(3);set_num_threads(6)
    inspect(ready(args.who,args.tag),args.sources,args.rows,args.output,args.width,args.space,args.focus)
