"""Camera-ready character portraits for the two app pickers."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent))
from stage import *
from sweep import arena,skin_tissue

def cover(tag,who,dev,samples,px,variant='near'):
    take='staged34'
    stage=Stage(who,tag,take,int(px),int(samples),1.,dev=='gpu',join_seams=True)
    arena(stage,'slate' if stage.f else 'amber')
    skin_tissue(stage)
    s=stage.s
    for name in ['Studio · graphite','Rubber inlay','Perimeter','Bead']:
        ob=bpy.data.objects.get(name)
        if ob:ob.visible_camera=False
    s.render.film_transparent=True
    s.render.image_settings.color_mode='RGBA'
    # A slightly open, relaxed expression and a neutral grip below the crop.
    slug='wide' if stage.f else 'curl'
    stage.pose(slug,0)
    stage.expression(.104 if stage.f else .065,.195 if stage.f else .141,.20,.157)
    head=stage.point('Head')
    focus=head+np.array([.004 if stage.f else .005,-.039,.034 if stage.f else .011])
    s.view_settings.exposure+=.13
    if variant=='near':
        for i,az in enumerate(((-18,13) if stage.f else (19,-13))):
            setting=(focus,az,2.7 if stage.f else 4.8,.601 if stage.f else .55,102.)
            stage.take(W/'look'/'covers'/f'{who}-{i}.png',setting)
    else:
        s.view_settings.exposure-=.064
        focus[2]-=.044 if stage.f else .065
        for i,az in enumerate(((-11,7) if stage.f else (12,-18))):
            setting=(focus,az,-1.9 if stage.f else 2.6,.69 if stage.f else .676,111.)
            stage.take(W/'look'/'covers'/f'{who}-{i+2}.png',setting)

if __name__=='__main__':cover(*sys.argv[sys.argv.index('--')+1:])
