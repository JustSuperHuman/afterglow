"""Before and after contour strips at the same perspective as arm_camera."""
import argparse
import gc

import cv2
import numpy as np
import torch
from astrawaist_sides import project
from bend_view import ready
from clay import render
from fit import apply_patch
from studio import PAIR,W,Skin,to_np


def profile(a,labels,windows,px):
    x,y,z=a.p.T
    use=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(abs(x)<.28)
    use&=(y>a.hy-.32)&(y<a.hy+.30)
    ids=np.flatnonzero(use)
    idx=np.full(len(a.p),-1);idx[ids]=np.arange(len(ids))
    faces=idx[a.f[use[a.f].all(1)]]
    with np.load(W/'perform'/'staged19'/a.who/'release.npz')as d:
        m=d['mat'][labels];w=d['w'][labels]
    Q,N=Skin(a,ids,device='cpu').evaluate(m,w)
    results=[]
    for q,n,frame,M,(shot,mid,span)in zip(to_np(Q),to_np(N),labels,m,windows):
        xy,c,basis,scale=project(a,q,M,shot,frame)
        points=np.c_[xy[:,0]-mid[0],mid[1]-xy[:,1],(q-c)@basis[:,2]*scale]
        view=render(points,n@basis,faces,np.zeros(len(faces)),np.zeros(3),
                    np.array([0.,0.,1.]),np.array([0.,1.,0.]),float(span),px,2)
        results.append(view)
    return results


def sheet(who,opt):
    mr=who==PAIR[0]
    if mr:
        labels=[0,0,90]
        shots=[(6,[397,490],158),(6,[678,491],158),(6,[389,478],218)]
        names=['Front right','Front left','Other angle']
    else:
        labels=[90,60,90]
        shots=[(7,[371,559],164),(7,[371,555],201),(6,[725,535],202)]
        names=['Back at frame 90','Back at frame 60','Front at frame 90']
    a=ready(who,opt.base)
    before=profile(a,labels,shots,opt.px)
    apply_patch(a,W/'work'/opt.tag/who/(opt.tag+'-Side.npz'))
    after=profile(a,labels,shots,opt.px)
    canvas=np.full((2*opt.px+117,3*opt.px+36,3),(19,18,16),np.uint8)
    def text(x,y,t,tone=(208,217,224),scale=.48):
        cv2.putText(canvas,t,(x,y),cv2.FONT_HERSHEY_DUPLEX,scale,tone,1,cv2.LINE_AA)
    text(9,22,'Mr Color'if mr else 'Ms Color',scale=.59)
    for i,name in enumerate(names):
        text(i*(opt.px+9)+9,48,name)
    for i,imgs in enumerate([before,after]):
        y=77+i*(opt.px+30)
        text(9,y-6,'After' if i else 'Before',(100,209,241) if i else (165,165,165))
        for j,frame in enumerate(imgs):
            x=9+j*(opt.px+9)
            canvas[y:y+opt.px,x:x+opt.px]=frame
    path=W/'review'/f'{opt.tag}-{who}-profile.jpg'
    cv2.imwrite(str(path),canvas,[cv2.IMWRITE_JPEG_QUALITY,97])
    print(path,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base');p.add_argument('tag')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--px',type=int,default=302)
    opt=p.parse_args()
    assert opt.tag.startswith('waistAstra')
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    for who in ([opt.who]if opt.who else PAIR):
        sheet(who,opt)
        gc.collect()
