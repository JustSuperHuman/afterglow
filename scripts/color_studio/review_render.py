"""Render matched detail plates or complete motion at identical camera coordinates."""
import sys,os,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from stage import *
from review_plan import shots

if __name__=='__main__':
    tag,who,capture,label,device,px,samples,mode,*slugs=sys.argv[sys.argv.index('--')+1:]
    s=Stage(who,tag,capture,int(px),int(samples),1080/562,device=='gpu')
    out=W/'proof'/label/tag/who
    s.s.cycles.denoising_use_gpu=device=='gpu'
    s.s.cycles.max_bounces=5
    s.s.cycles.adaptive_threshold=.026
    s.s.cycles.diffuse_bounces=2
    s.s.render.use_persistent_data=True
    for shot in shots[who]:
        name=shot.slug
        if slugs and name not in slugs:continue
        clip=s.load(name)
        n=len(clip['mat'])
        frames=list(range(n)) if mode=='full' else [int(i) for i in mode.split(',')]
        for i in frames:
            file=out/name/f'{i:04d}.png'
            if file.is_file() and file.stat().st_size>8192:continue
            s.pose(name,i)
            s.expression(.073,.059,.114,.098)
            s.take(file,(clip['camera'][i],shot.az,shot.elev,shot.span,117))
