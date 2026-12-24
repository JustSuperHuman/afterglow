"""Matched studio views of the shoulder, elbow, upper body and hand line."""
import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from shoot import *

def framing(stage,spec,t):
    A=(stage.point('LeftArm')+stage.point('RightArm'))*.5
    C=A.copy()
    C[2]-=.198
    C[1]-=.031
    center=stage.point('LeftArm')
    elbow=stage.point('LeftForeArm')
    hand=stage.point('LeftHand')
    s=math.sin(t*math.pi)
    f=stage.f
    if spec==0:return (tuple(C),1.-5*s,3,.896,111.)
    if spec==1:return (tuple(C),39.+22.*t,4,.89,111.)
    if spec==2:return (tuple(C),154.+28.*t,6,.91,102.)
    if spec==3:return (tuple(C),-83.-30*t,4,.844,114.)
    if spec==4:return (tuple(.46*center+.54*elbow),62.+20*t,3,.578,111.)
    if spec==5:return (tuple(.45*center+.55*elbow),124.+13*t,3,.581,113.)
    if spec==6:return (tuple(.84*elbow+.16*hand),106.+t*36,4,.457,114.)
    if spec==7:return (tuple(C+[0.,0.,-.152]),-5.+13*t,3,1.29,102.)
    if spec==8:return (tuple(C+[0.,0.,-.135]),-41.-22*t,5,1.23,102.)
    if spec==9:return (tuple(C),-26.-16.*t,3,.876,111.)
    if spec==10:
        H=(hand+stage.point('RightHand'))*.5
        return (tuple(H+[0.,-.038,.015]),2.,15.,.606,108.)
    if spec==11:return (tuple(.25*hand+.75*stage.point('LeftHandMiddle1')),56.,12.,.388,114.)
    if spec==12:return (tuple(.25*stage.point('RightHand')+.75*stage.point('RightHandMiddle1')),-56.,14.,.388,114.)
    if spec==13:return (tuple(C+[0.,0.,-.14]),-2.,6.,1.165,110.)
    if spec==14:return (tuple(C+[0.,0.,-.115]),142.,6.,1.134,108.)
    if spec==15:return (tuple(C+[0.,0.,-.146]),58.,4.,1.180,105.)
    raise KeyError(spec)

def run(tag,who,cap,out,slug,size,quality,frames,angles):
    stage=Stage(who,tag,cap,int(size),int(quality),1.,True,join_seams=True)
    arena(stage,'slate' if stage.f else 'amber');skin_tissue(stage)
    move=next((v for v in programs[who] if v.slug==slug),programs[who][0])
    clip=stage.load(slug);n=len(clip['mat'])
    for i in (range(n) if frames=='full' else [int(f)for f in frames.split(',')]):
        stage.pose(slug,i)
        express(stage,move,0,i,n)
        for cut in [int(k,16)for k in angles]:
            path=W/'studio'/out/str(cut)/f'{i:04d}.png'
            if path.is_file() and path.stat().st_size>10000:continue
            stage.take(path,framing(stage,cut,i/(n-1)))
if __name__=='__main__':
    run(*sys.argv[sys.argv.index('--')+1:])
