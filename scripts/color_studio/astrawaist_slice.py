"""Measure cloth curvature using sagittal sections in the hip frame."""
import argparse
import gc
import cv2
import numpy as np

from astrawaist_plate import BASE,sources
from bend_view import ready
from section import section
from studio import PAIR,Skin,W,to_np


def sections(a,labels,cut):
    x,y,z=a.p.T
    keep=(abs(x)<.30)&(y>a.hy-.33)&(y<a.hy+.29)
    ix=np.flatnonzero(keep)
    lut=np.full(len(x),-1)
    lut[ix]=np.arange(len(ix))
    f=lut[a.f[keep[a.f].all(1)]]
    m,w=sources(a,labels)
    M=a.canonical(m,'Hips')
    v=to_np(Skin(a,ix,normals=False).evaluate(M,w,False)[0])
    origin=np.array([0.,a.hy,a.head('LeftUpLeg')[2]])
    Q=(v-origin)*1000.
    rest=(a.p[ix]-origin)*1000.
    return [[section(q,f,rest,0,plane)for plane in cut] for q in Q]


def tile(data,label,config):
    px=config.px
    image=np.full((px,px,3),23,np.uint8)
    y,z=config.center
    def to2(p):
        return np.rint((np.asarray(p)-[z,y])*np.array([1.,-1.])*px/config.width+px*.5).astype(int)
    for h in np.arange(-300.,301.,10.):
        col=(69,69,69) if h%50==0 else (37,37,37)
        cv2.line(image,to2([-300,h]),to2([300,h]),col,1)
        cv2.line(image,to2([h,-300]),to2([h,300]),col,1)
    for line in data:
        tone=tuple(np.asarray(cv2.applyColorMap(np.array([[np.uint8(np.clip(line[:,4].mean()+161.,0.,255.))]]),cv2.COLORMAP_TURBO)[0,0],int).tolist())
        u,v=to2(line[:,[2,1]])
        cv2.line(image,u,v,tone,2,cv2.LINE_AA)
    cv2.putText(image,label,(7,22),cv2.FONT_HERSHEY_DUPLEX,.47,(70,194,244),1,cv2.LINE_AA)
    return image


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stamp')
    parser.add_argument('--tags',nargs='+',default=['base'])
    parser.add_argument('--labels',nargs='+',default=['bind','stage120/squat/31','stage120/squat/60','stage120/lunge/60'])
    parser.add_argument('--cut',type=float,nargs='+',default=[0,16,-28,65])
    parser.add_argument('--center',type=float,nargs=2,default=[-31,79])
    parser.add_argument('--who',choices=PAIR)
    parser.add_argument('--width',type=float,default=196)
    parser.add_argument('--px',type=int,default=380)
    opt=parser.parse_args()
    assert opt.stamp.startswith('waistAstra')
    for who in ([opt.who] if opt.who else PAIR):
        groups=[]
        for tag in opt.tags:
            a=ready(who,BASE[who] if tag=='base' else tag)
            lines=sections(a,opt.labels,opt.cut)
            groups.append([np.hstack([tile(data,f'{tag}  {name}  x={cut:g}',opt)
                for data,cut in zip(row,opt.cut)]) for row,name in zip(lines,opt.labels)])
            del a
            gc.collect()
        path=W/'review'/f'{opt.stamp}-{who}.png'
        assert cv2.imwrite(str(path),np.vstack([b for group in zip(*groups)for b in group]))
        print(path,flush=True)
