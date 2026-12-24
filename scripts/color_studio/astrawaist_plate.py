"""Pose-matched contour study of the moving waistband, hip and lumbar region."""
import argparse
import gc

import cv2
import numpy as np
import torch

from bend_view import ready
from clay import render, vertex_normals
from film_check import motions
from pose_bank import bank
from studio import W, PAIR, Skin, norm, position, to_np

BASE = {who: 'inseam' + who[:2].title() + '4' for who in PAIR}


def sources(a, labels):
    movies = sorted({name.split('/')[0] for name in labels if '/' in name})
    m, w = a.bind(), np.zeros((1,len(a.names)), 'f')
    l = ['bind']
    if movies:
        names, mats, weights = motions(a, movies)
        l.extend(names)
        m = np.concatenate((m,mats))
        w = np.concatenate((w,weights))
    if any(name.isdigit() for name in labels):
        mats, weights, names = bank(a, 'pathTrialJ')
        l.extend(str(i) for i in range(len(names)))
        m = np.concatenate((m,mats))
        w = np.concatenate((w,weights))
    i = [l.index(name) for name in labels]
    return m[i], w[i]


def frames(a, labels, opt):
    m, w = sources(a,labels)
    if opt.canonical:
        m = a.canonical(m,'Hips')
    x,y,z = a.p.T
    keep = ((a.first >= a.offsets[1]) & (a.first < a.offsets[4]) &
            (y>a.knee-.11) & (y<a.hh+.138) & (abs(x)<.49))
    if opt.hands:
        keep |= (abs(x)>a.hand-.07)&(y>a.hh-.25)
    if opt.cut:
        keep &= x * np.sign(opt.cut)<.041
    ids = np.flatnonzero(keep)
    lut = np.full(len(x),-1)
    lut[ids] = np.arange(len(ids))
    f = lut[a.f[keep[a.f].all(1)]]
    body = Skin(a,ids)
    Q, N = body.evaluate(m,w)
    rr = m[:,a.idx['Hips'],:3,:3]
    if opt.level:
        yhat = np.array([0.,1.,0.])
        side = norm(np.cross(yhat,rr[:,:,2]))
        rr = np.stack([side,np.broadcast_to(yhat,side.shape),norm(np.cross(side,yhat))],axis=2)
    c = position(m[:,a.idx['Hips']],np.array([0.,a.hy,a.head('LeftUpLeg')[2]]))
    c += (rr @ np.array(opt.center))
    shots = []
    for v,n,center,axes in zip(to_np(Q),to_np(N),c,rr):
        tiles = []
        if opt.geo:
            n = vertex_normals(v,f)
        for yaw in opt.angles:
            t = np.deg2rad(yaw)
            axis = axes @ np.array([np.sin(t),opt.pitch,np.cos(t)])
            up = axes[:,1]
            view = render(v,n,f,np.zeros(len(f)),center,axis,up,opt.width,opt.px,opt.aa)
            tiles.append(view)
        shots.append(np.hstack(tiles))
    return shots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('save')
    parser.add_argument('--who',choices=PAIR)
    parser.add_argument('--tags',nargs='+',default=['base'])
    parser.add_argument('--labels',nargs='+')
    parser.add_argument('--angles',type=float,nargs='+',default=[0,54,110,180])
    parser.add_argument('--pitch',type=float,default=.02)
    parser.add_argument('--center',nargs=3,type=float,default=[0.,.015,0.])
    parser.add_argument('--width',type=float,default=.65)
    parser.add_argument('--px',type=int,default=360)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--aa',type=int,default=1)
    parser.add_argument('--cut',type=float,default=0.)
    for k in ['level','canonical','geo','hands']:
        parser.add_argument('--'+k,action='store_true')
    opt=parser.parse_args()
    assert opt.save.startswith('waistAstra')
    cv2.setNumThreads(2)
    torch.set_num_threads(opt.threads)
    for who in ([opt.who] if opt.who else PAIR):
        mr = who == PAIR[0]
        film = 'formMr7/' if mr else 'stage120/'
        labels = [s.replace('film/',film) for s in (opt.labels or [
            'bind','film/squat/31','film/squat/60','film/lunge/60',
            'film/switch/60','film/row/60' if mr else 'film/deadlift/0'
        ])]
        allshots=[]
        for tag in opt.tags:
            tag = BASE[who] if tag=='base' else tag
            a = ready(who,tag)
            rows=frames(a,labels,opt)
            for k,(name,row) in enumerate(zip(labels,rows)):
                text=tag+'    '+name
                cv2.putText(row,text,(7,20),cv2.FONT_HERSHEY_DUPLEX,.52,(73,210,247),1,cv2.LINE_AA)
            allshots.append(rows)
            del a
            gc.collect()
            torch.cuda.empty_cache()
        stamp=np.vstack([b for group in zip(*allshots) for b in group])
        path=W/'review'/f'{opt.save}-{who}.jpg'
        cv2.imwrite(str(path),stamp,[cv2.IMWRITE_JPEG_QUALITY,97])
        print(path,flush=True)


if __name__=='__main__':
    main()
