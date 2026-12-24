"""Matched views along the knee and elbow hinge. Each row is a different version."""
import sys
import cv2
import numpy as np
from studio import W,Model,Skin,PAIR,to_np,position,norm
from motion import hinges,helper_rotations
from rig import rig
from fit import apply_patch, pathof
from clay import vertex_normals,render

def ready(who,tag):
    path=W/tag/(who+'.glb')
    if tag=='baseline':return Model(who)
    if path.is_file():return Model(who,tag)
    base=W/"work"/tag/who/"base.txt"
    a=Model(who,base.read_text().strip()) if base.exists() else rig(Model(who))
    for file in sorted(pathof(tag,a).glob("*.npz")):
        if file.stem!="grips":apply_patch(a,file)
    return a

def plates(who,tags,side='Left',part='both',suffix='flex',angles=(50,90,115,136,150),px=288):
    import torch
    rows={'Knee':[],'Elbow':[]}
    for tag in tags:
        a=ready(who,tag)
        m=hinges(a,angles)
        if a.profile:m=helper_rotations(a,m,a.profile)
        coefs=np.stack([a.weights(t) for t in m])
        sign=1 if side=='Left' else -1
        for group in rows:
            if part!='both' and part!=group:continue
            knee=group=='Knee'
            if knee:
                joints=('UpLeg','Leg','Foot')
                width=.440
                use=(a.p[:,1]<a.knee+.333)&(a.p[:,1]>a.knee-.324)&(a.p[:,0]*sign>.003)
            else:
                joints=('Arm','ForeArm','Hand')
                width=.333
                use=(a.p[:,0]*sign>a.elbow-.227)&(a.p[:,0]*sign<a.elbow+.212)
            ids=np.flatnonzero(use)
            lut=np.empty(len(a.p),int);lut[ids]=np.arange(len(ids))
            f=lut[a.f[use[a.f].all(1)]]
            v,n=Skin(a,ids,normals=False).evaluate(m,coefs,False)
            views=[]
            for j,q in enumerate(to_np(v)):
                h=position(m[j],a.jp)
                A,B,C=[h[a.idx[side+b]] for b in joints]
                p,s=norm(A-B),norm(C-B)
                toward=norm(p+s)
                up=norm(p-s)
                across=norm(np.cross(up,toward))
                axis=across*sign
                frame=render(q,vertex_normals(q,f),f,np.zeros(len(f)),B+toward*width*.148,
                    axis-.04*toward,up,width,px)
                cv2.putText(frame,f'{angles[j]}',(10,25),cv2.FONT_HERSHEY_DUPLEX,.56,(50,206,255),1,cv2.LINE_AA)
                views.append(frame)
            line=np.hstack(views)
            cv2.putText(line,tag,(8,px-10),cv2.FONT_HERSHEY_DUPLEX,.59,(255,236,213),1,cv2.LINE_AA)
            rows[group].append(line)
        del a
        torch.cuda.empty_cache()
    for k,views in rows.items():
        if views:cv2.imwrite(str(W/'review'/f'{who}-{suffix}-{k}.jpg'),np.vstack(views),[cv2.IMWRITE_JPEG_QUALITY,95])

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('suffix')
    p.add_argument('tags',nargs='+')
    p.add_argument('--side',default='Left')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--part',default='both')
    args=p.parse_args()
    for who in ([args.who] if args.who else PAIR):
        plates(who,args.tags,side=args.side,part=args.part,suffix=args.suffix)
