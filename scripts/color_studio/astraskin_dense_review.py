"""Registered face, collar and accessory crops from finished strength frames."""
import argparse
import gc
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from studio import Model,W,PAIR
from setlist import programs,slug_for,track

CAST = {'mr-color':'shoot101','ms-color':'studio47'}
CHECK = W/'skinAstraDenseQA'


def project(settings,points):
    target,az,elevation,span,lens = settings
    a,b = np.radians((az,elevation))
    view = np.array([np.sin(a)*np.cos(b),-np.cos(a)*np.cos(b),np.sin(b)])
    right = np.array([np.cos(a),np.sin(a),0])
    up = np.cross(view,right)
    q = points[..., [0,2,1]]*[1.,-1.,1.] - target
    distance = lens/36.*span
    scale = 1920./span/(1.-(q@view)/distance)
    uv = (q@np.stack([right,-up]).T)*scale[...,None]
    return uv + [540.,960.]


def source(who,number,move,j,ix):
    tail = Path(who)/f'{number+1}-{move.slug}'/str(j+1)/f'{ix:04d}.png'
    newer = W/'studio/strength101'/tail
    if newer.exists() and newer.stat().st_size>64000:
        return newer
    return W/'studio/strength35'/tail


def build(a,frames):
    who = a.who
    CHECK.mkdir(exist_ok=True)
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',15)
    cw,ch = 338,392
    for number,move in enumerate(programs[who]):
        out = Image.new('RGB',((cw+3)*4-3,(ch+30)*len(frames)-3),'#1D232A')
        ink = ImageDraw.Draw(out)
        for j in range(4):
            slug = slug_for(move,j)
            file = W/'perform/staged34'/who/(slug+'.npz')
            with np.load(file) as clip:
                m = clip['mat']
                idx = clip['names'].tolist().index('Head')
                v = m[:,idx]
                pt = v[:,:3,:3]@(a.head('Head')+[0.,.013,.03])+v[:,:3,3]
            for k,i in enumerate(frames):
                f = source(who,number,move,j,i)
                u = track(who,move,j,i/(len(m)-1))
                x,y = np.rint(project(u,pt[i])).astype(int)
                x = max(0,min(1080-cw,x-cw//2))
                y = max(0,min(1920-ch,y-181))
                with Image.open(f) as image:
                    crop = image.crop((x,y,x+cw,y+ch))
                    loc = j*(cw+3),k*(ch+30)
                    out.paste(crop,(loc[0],loc[1]+27))
                    ink.text((loc[0]+6,loc[1]+1),f'{move.title}   /   {j+1}    ·    {i:03d}    ·    {f.parents[3].name}',
                             fill='#E0E4E8',font=font)
        out.save(CHECK/f'{who}-{move.slug}.png')
        print(who,move.slug,'done',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--who',choices=PAIR)
    parser.add_argument('--frames',nargs='+',type=int,default=[0,59,103])
    opt = parser.parse_args()
    for who in ([opt.who] if opt.who else PAIR):
        build(Model(who,CAST[who],weld=False),opt.frames)
        gc.collect()
