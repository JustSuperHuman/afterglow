"""Matched elbow study. Native crops from the workout cameras."""
from rushes import *
import argparse

def sheet(before,after,title):
    shots=[('4-lunge','2',50,497,581,'Split squat', 'Front three-quarter'),
           ('4-lunge','4',50,435,630,'Split squat','Side'),
           ('3-row','1',50,490,396,'Bent-over row','Side'),
           ('1-curl','2',50,342,468,'Hammer curl','Raised position')]
    xsize=536;ysize=435;pad=22;g=10;pitch=ysize+55
    bg='#10161F'
    w=xsize*2+g+2*pad
    pic=Image.new('RGB',(w,155+len(shots)*pitch+pad),bg)
    dr=ImageDraw.Draw(pic)
    brand(pic,pad,24,66,GOLD)
    words(dr,pad+96,39,'MR COLOR    /    RIG STUDY',20,GOLD,'SemiBold')
    words(dr,pad+94,84,'Elbow contour in motion',43,PAPER,'SemiBold')
    for k,(folder,label) in enumerate([(before,'Previous preview'),(after,'Revised contour')]):
        x=pad+(xsize+g)*k
        words(dr,x+3,135,label,25,GOLD if k else '#D8DFE7','SemiBold')
        for j,(slug,take,i,u,v,name,view) in enumerate(shots):
            y=155+pitch*j
            p=W/'studio'/folder/'mr-color'/slug/take/f'{i:04d}.png'
            with Image.open(p) as image:
                assert image.size==(1080,1920)
                pic.paste(image.crop((u,v,u+xsize,v+ysize)).convert('RGB'),(x,y))
            if not k:
                words(dr,pad+3,y+ysize+25,f'{j+1:02d}',19,GOLD,'SemiBold')
                words(dr,pad+51,y+ysize+25,name,21,PAPER,'Medium')
                words(dr,w-pad-2,y+ysize+25,view,19,'#BBC7D5','Regular',anchor='rm')
    path=DEST/(title+'.png')
    assert not path.exists()
    pic.save(path)
    print(path)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('before');p.add_argument('after');p.add_argument('title')
    sheet(**vars(p.parse_args()))

