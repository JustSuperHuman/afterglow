"""Place matched inspection renders on a comparison sheet with unclipped arms."""
import argparse
import gc
import json

import cv2
import numpy as np
import torch

from astrawaist_plate import BASE,PAIR,W,ready,sources
from clay import render
from studio import Skin,norm,to_np


def views(a,labels,spec,opt):
    m,w=sources(a,labels)
    M=a.canonical(m,'Hips')
    # Keep all body and nail geometry. The camera crop determines visibility.
    use=(a.first>=a.offsets[1])
    ids=np.flatnonzero(use)
    lut=np.full(len(a.p),-1)
    lut[ids]=np.arange(len(ids))
    f=lut[a.f[use[a.f].all(1)]]
    body=Skin(a,ids)
    Q,N=body.evaluate(M,w)
    origin=np.array([0.,a.hy,a.head('LeftUpLeg')[2]])
    shots=[]
    for v,n,shot in zip(to_np(Q),to_np(N),spec):
        _,_,angle,off,width,pitch=shot
        r=np.deg2rad(angle)
        axis=np.array([np.sin(r),pitch,np.cos(r)])
        shots.append(render(v,n,f,np.zeros(len(f)),origin+off,axis,np.array([0.,1.,0.]),width,opt.px,opt.aa))
    return shots


def sheet(who,opt):
    mr=who==PAIR[0]
    film='formMr7' if mr else 'stage120'
    back=[('LUMBAR CURVE','lunge/60',180,[0.,.239,-.08],.497,.0),
          ('REAR SEAM','squat/60',180,[0.,-.020,-.08],.291,.03),
          ('ABDOMEN','lunge/60',21,[0.,.135,.100],.294,.01)]
    front=[('SHORTS AT REST','bind',20,[0.,-.031,.081],.36,.03),
           ('DEEP SQUAT','squat/60',0,[0.,-.019,.078],.262,.02),
           ('SPLIT SQUAT','lunge/60',23,[0.,-.015,.082],.295,.01)]
    if not mr:
        back[1]=('HIP FLEXION','lunge/60',-19,[0.,-.011,.062],.309,.03)
        back[2]=('ABDOMEN','squat/60',18,[0.,.144,.106],.311,.01)
    spec=back if opt.page=='back'else front
    labels=['bind'if k[1]=='bind' else film+'/'+k[1] for k in spec]
    rows=[]
    base=BASE[who]
    if opt.merged:
        base=json.loads((W/'metrics'/f'{opt.tag}-{who}-merged.json').read_text())['parent']
    for tag in (base,opt.tag):
        a=ready(who,tag)
        rows.append(views(a,labels,spec,opt))
        del a
        gc.collect()
        torch.cuda.empty_cache()
    p=opt.px
    spacing=11
    h,w=2*p+126,3*p+4*spacing
    canvas=np.full((h,w,3),(21,19,18),np.uint8)
    font=cv2.FONT_HERSHEY_DUPLEX
    def text(x,y,msg,color=(213,220,220),scale=.51):
        cv2.putText(canvas,msg,(x,y),font,scale,color,1,cv2.LINE_AA)
    dim=(152,154,154)
    brighter=(120,219,240)
    text(spacing,26,'Mr Color'if mr else 'Ms Color',scale=.67)
    text(w-266,25,'Matched lighting and camera',dim)
    for j,k in enumerate(spec):
        x=spacing+j*(p+spacing)
        text(x,54,k[0],dim,.47)
    for i,row in enumerate(rows):
        y=79+i*(p+35)
        text(spacing,y-6,('Before'if not i else 'After'),brighter if i else (190,190,190),.49)
        for j,shot in enumerate(row):
            x=spacing+j*(p+spacing)
            canvas[y:y+p,x:x+p]=shot
    out=W/'review'/f'{opt.tag}-{opt.page}-{who}.jpg'
    assert cv2.imwrite(str(out),canvas,[cv2.IMWRITE_JPEG_QUALITY,97])
    print(out,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--page',choices=['front','back'],default='back')
    ap.add_argument('--who',choices=PAIR)
    ap.add_argument('--px',type=int,default=410)
    ap.add_argument('--aa',type=int,default=2)
    ap.add_argument('--threads',type=int,default=2)
    ap.add_argument('--merged',action='store_true')
    opt=ap.parse_args()
    assert opt.tag.startswith('waistAstra')
    torch.set_num_threads(opt.threads)
    cv2.setNumThreads(opt.threads)
    for who in ([opt.who] if opt.who else PAIR):
        sheet(who,opt)
