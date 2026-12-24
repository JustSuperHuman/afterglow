"""Matched cameras for loaded curls, palm contact and unloaded arm movement."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from shoot import *

def lens(stage,shot,t):
    travel=.75*(.5-.5*math.cos(t*pi))+.25*t
    push=.5-.5*math.cos(2.*pi*t)
    pair=(stage.point('LeftArm')+stage.point('RightArm'))*.5
    f=stage.f
    if shot in (0,1):
        C=pair.copy();C[2]-=.212;C[1]-=.039
        yaw=-4.-17.*travel if not f else -19.+25.*travel
        return (tuple(C),yaw,3.8,(.842 if not f else .884)-.047*push,102.)
    if shot in (2,3):
        shoulder=stage.point('LeftArm');elbow=stage.point('LeftForeArm')
        hand=stage.point('LeftHand')
        # Track the elbow from the same side of the joint in both takes.
        C=.62*elbow+.245*shoulder+.135*hand
        if not f:
            return (tuple(C),60.+48.*travel,3,.531-.027*push,111.)
        return (tuple(C),112.-53.*travel,5,.483-.022*push,109.)
    if shot in (4,5):
        # The camera is tied to the pelvis. A change in hand position is
        # therefore visible and not followed by the lens.
        C=stage.point('Hips').copy()
        C[0]-=.045
        C[1]-=.079
        C[2]+=.117
        return (tuple(C),(-6.-39.*travel) if not f else -52.+45.*travel,14.,.571-.024*push,107.)
    # The front view includes the complete reach and neutral fingers.
    # Favor the scapular glide in the closer posterior angle.
    C=pair.copy();C[1]-=.025
    if shot==6:
        C[2]-=.160 if f else .227
        return (tuple(C),10.-23.*travel,4.2,1.765+.048*push,107.)
    C[2]-=.319
    return (tuple(C),134.+39.*travel,4.7,1.246+.072*push,107.)
def run(who,tag,cap,output,size,samples,frames,shots):
    stage=Stage(who,tag,cap,int(size),int(samples),1080/840,True,join_seams=True)
    arena(stage,'slate' if stage.f else 'amber');skin_tissue(stage)
    for j in map(int,shots):
        if j<6 and j%2!=int(stage.f):continue
        slug=('release' if j>=6 else 'lunge' if j>=4 else 'wide' if stage.f else 'curl')
        move=next((x for x in programs[who] if x.slug==slug),programs[who][0])
        clip=stage.load(slug)
        n=len(clip['mat'])
        path=W/'studio'/output/who/str(j)
        for i in (range(n) if frames=='full' else [int(x)for x in frames.split(',')]):
            file=path/f'{i:04d}.png'
            if file.is_file() and file.stat().st_size>12288:continue
            stage.pose(slug,i)
            express(stage,move,0,i,n)
            stage.take(file,lens(stage,j,i/(n-1)))
if __name__=='__main__':run(*sys.argv[sys.argv.index('--')+1:])
