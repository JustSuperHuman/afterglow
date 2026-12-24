"""Locate the outer profile on the two assigned matched release cameras."""
import argparse
import gc
import json

import numpy as np
import torch

from bend_view import ready
from studio import PAIR,SIDES,W,Skin,position,to_np,norm


def project(a,Q,m,shot,frame):
    t=frame/119.
    travel=.75*(.5-.5*np.cos(np.pi*t))+.25*t
    push=.5-.5*np.cos(2.*np.pi*t)
    arms=[position(m[a.idx[k+'Arm']],a.head(k+'Arm'))for k in SIDES]
    center=np.mean(arms,0)+[.0,-.301,.015]
    yaw=10.-23.*travel if shot==6 else 134.+39.*travel
    span=1.179-.026*push
    dist=107./36.*span
    h,b=np.radians([yaw,5.])
    axis=np.array([np.sin(h)*np.cos(b),np.sin(b),np.cos(h)*np.cos(b)])
    up=np.array([.0,1.,.0])
    right=norm(np.cross(up,axis))
    top=np.cross(axis,right)
    basis=np.array([right,top,axis]).T
    q=(Q-center)@basis
    scale=(1080./span*dist/(dist-q[:,2]))
    screen=q[:,:2]*scale[:,None]*[1.,-1.]+[540.,420.]
    return screen,center,basis,scale


def contour(a,tag,shot,frame):
    x,y,z=a.p.T
    ids=np.where((a.first>=a.offsets[1])&(a.first<a.offsets[4])&(abs(x)<.27)&
                 (y>a.hy-.31)&(y<a.hy+.34))[0]
    back=np.full(len(x),-1);back[ids]=np.arange(len(ids))
    edges=back[a.edges];edges=edges[(edges>=0).all(1)]
    with np.load(W/'perform'/'staged19'/a.who/'release.npz')as d:
        m=d['mat'][frame:frame+1];w=d['w'][frame:frame+1]
    Q,N=Skin(a,ids,device='cpu').evaluate(m,w)
    screen,c,b,scale=project(a,to_np(Q[0]),m[0],shot,frame)
    out=[]
    low,high=edges.T
    px,py=screen.T
    raw=a.p[ids]*1000.
    rows=np.arange(331.,670.1,1.)
    dv=py[high]-py[low]
    for y0 in rows:
        good=np.where((py[low]-y0)*(py[high]-y0)<=0.)[0]
        z=(y0-py[low[good]])/dv[good]
        x0=px[low[good]]*(1.-z)+px[high[good]]*z
        row=[y0]
        for k in [int(x0.argmin()),int(x0.argmax())]:
            l,r=edges[good[k]]
            origin=raw[l]*(1.-z[k])+raw[r]*z[k]
            row.extend([x0[k],*origin])
        out.append(row)
    return np.asarray(out)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag');ap.add_argument('stamp');ap.add_argument('--who',choices=PAIR)
    opt=ap.parse_args()
    assert opt.stamp.startswith('waistAstra')
    torch.set_num_threads(1)
    for who in ([opt.who]if opt.who else PAIR):
        a=ready(who,opt.tag)
        shot,frame=(6,0)if who==PAIR[0]else (7,90)
        profile=contour(a,opt.tag,shot,frame)
        path=W/'metrics'/f'{opt.stamp}-{who}-profile.csv'
        np.savetxt(path,profile,delimiter=',',fmt='%.5f')
        print(who,'hy',a.hy,'hh',a.hh,flush=True)
        del a
        gc.collect()
