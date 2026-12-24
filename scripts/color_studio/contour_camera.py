"""Matched studio cameras on the original and release rigs.

The exercise cameras follow only shared control joints. Camera motion in
the two retargeting challenges is independent of either character's bones.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from shoot import *

MOVES=('release','release','curl','wide','squat','lunge','row','arnold','cross','cross','press','step')
def camera(s,j,i):
    t=i/119.
    travel=.76*(.5-.5*cos(t*pi))+.24*t
    push=.5-.5*cos(2.*pi*t)
    pair=(s.point('LeftArm')+s.point('RightArm'))*.5
    if j<2:
        c=pair.copy()
        c[2]-=.215 if j==0 else .177
        c[1]-=.045
        return (tuple(c),14.-28.*travel if j==0 else 159.+23.*travel,4.,1.784-.034*push,109.)
    if j in (2,3):
        side='Left' if j==2 else 'Right'
        shoulder=s.point(side+'Arm')
        elbow=s.point(side+'ForeArm')
        hand=s.point(side+'Hand')
        c=.265*shoulder+.437*elbow+.298*hand
        c[2]+=.017-.058*(1.-push)
        return (tuple(c),53.+48.*travel if j==2 else -106.+52.*travel,5.,1.103-.296*push,112.)
    if j==4:
        c=.50*s.point('LeftUpLeg')+.34*s.point('LeftLeg')+.16*s.point('LeftFoot')
        c[2]-=.181-.067*push
        return (tuple(c),78.+42.*travel,8.5,1.504-.405*push,112.)
    if j==5:
        c=.46*s.point('RightUpLeg')+.31*s.point('RightLeg')+.23*s.point('RightFoot')
        c[2]-=.054+.047*push
        c[1]+=.142-.032*push
        return (tuple(c),-110.+52.*travel,7.,1.571-.135*push,108.)
    if j==6:
        c=pair.copy();c[2]-=.046;c[1]+=.107
        return (tuple(c),121.+49.*travel,23.+9.*travel,1.222-.039*push,104.)
    if j==7:
        c=pair.copy();c[2]+=.084+.161*push
        return (tuple(c),-35.+48.*travel,5.,1.398+.078*push,103.)
    if j==10:
        c=pair.copy();c[2]+=.052*push;c[1]+=.021
        return (tuple(c),37.+94.*travel,4.+6.*travel,1.284-.187*push,105.)
    if j==11:return ((-.007,-.081,.463),-41.+68.*travel,6.,1.546-.108*push,109.)
    if j==8:return ((-.009,-.151,1.20),2.-32.*travel,5.6,1.77-.207*push,103.)
    return ((.02,-.198,1.302+.145*travel+.084*push),-49.+32.*travel,6.,1.967-.078*push,104.)

def run(tag,who,capture,out,device,size,samples,frames,shots):
    s=Stage(who,tag,capture,int(size),int(samples),1080/840,device=='gpu',join_seams=True)
    arena(s,'slate' if s.f else 'amber')
    skin_tissue(s)
    # Existing single-digit shot lists stay valid. Commas address 10+.
    for j in map(int,shots.split(',') if ',' in shots else shots):
        if j%2!=int(s.f):continue
        slug=MOVES[j]
        motion=next((q for q in programs[who] if q.slug==slug),programs[who][1 if j<2 else 3])
        clip=s.load(slug)
        assert len(clip['mat'])==120
        path=W/'studio'/out/who/str(j)
        path.mkdir(parents=True,exist_ok=True)
        for i in (range(120) if frames=='full' else [int(k) for k in frames.split(',')]):
            f=path/f'{i:04d}.png'
            if f.is_file() and f.stat().st_size>12288:continue
            s.pose(slug,i)
            express(s,motion,j//2,i,120)
            lens=camera(s,j,i)
            print('lens',j,i,*[round(float(x),6)for x in (*lens[0],*lens[1:])],flush=True)
            s.take(f,lens)
if __name__=='__main__':run(*sys.argv[sys.argv.index('--')+1:])
