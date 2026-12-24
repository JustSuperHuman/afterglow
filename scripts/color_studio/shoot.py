"""Studio photography for the two guided workouts. Each exercise is two complete reps."""
import sys,math,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from stage import *
from setlist import *
from sweep import arena,skin_tissue

def express(stage,move,rep,i,n):
    # A soft expression at rest and short asynchronous-looking blinks on a
    # changing cadence. Cubic envelopes prevent eyelids from stopping halfway.
    t=i/30.
    variant=rep//2
    rep%=2
    program=programs[stage.who]
    index=program.index(move)
    offsets=[(.66,4.18,7.44),(1.77,6.58),(.37,4.9),(1.61,5.86),(2.53,5.67)][index]
    if variant:offsets=[(.85,5.77),(2.38,4.54,7.35),(1.08,5.64),(2.81,6.77),(1.33,5.84)][index]
    def smooth(x):
        x=max(0,min(1,x))
        return x*x*(3-2*x)
    blink=max(smooth((t-p+.079)/.078)*smooth((p+.154-t)/.13) for p in [v-4.*rep for v in offsets])
    work=.5-.5*cos(2*pi*(i/(n-1)-.079))
    breath=.5-.5*cos(2*pi*(i/(n-1)-.11))
    base=.083 if stage.f else .042
    joy=.081 if stage.f else .052
    relief=0.0
    if rep==1:relief=.08*smooth((t-2.75)/1.1)
    stage.expression(max(blink,base+work*.025),joy+.032*work+relief,.111+work*.099,.091+.077*breath+relief*.23)

def run(tag,who,label,style,out,device,size,samples,frames,reps,slugs):
    stage=Stage(who,tag,label,int(size),int(samples),9/16,device=='gpu',join_seams=True)
    arena(stage,style)
    skin_tissue(stage)
    for number,move in enumerate(programs[who]):
        if slugs and move.slug not in slugs:continue
        for j in [int(i) for i in reps]:
            slug=slug_for(move,j)
            clip=stage.load(slug)
            n=len(clip['mat'])
            path=W/'studio'/out/who/(str(number+1)+'-'+move.slug)/str(j+1)
            path.mkdir(exist_ok=True,parents=True)
            for i in (range(n) if frames=='full' else [int(f) for f in frames.split(',')]):
                file=path/f'{i:04d}.png'
                if file.is_file() and file.stat().st_size>8192:continue
                stage.pose(slug,i)
                express(stage,move,j,i,n)
                stage.take(file,track(who,move,j,i/(n-1)))
if __name__=='__main__':
    tag,who,label,style,out,dev,px,samples,frames,reps,*slugs=sys.argv[sys.argv.index('--')+1:]
    run(tag,who,label,style,out,dev,px,samples,frames,reps,slugs)
