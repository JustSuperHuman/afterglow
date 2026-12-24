import sys,time,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from stage import *
from review_plan import shots
tag,who,cap=sys.argv[sys.argv.index('--')+1:][:3]
stage=Stage(who,tag,cap,1080,21,1080/562,True)
s=stage.s
s.cycles.adaptive_threshold=.026
s.cycles.max_bounces=5
s.cycles.diffuse_bounces=2
shot=shots[who][0]
clip=stage.load(shot.slug)
t0=time.monotonic()
def elapsed():return round(time.monotonic()-t0,3)
def stat(scene,msg):
    print('sample time',elapsed(),msg,flush=True)
def strlog(scene,*args):
    print('time',elapsed(),str(args)[:65],flush=True)
s.render.image_settings.compression=5
print('device',s.cycles.device,'denoiser',s.cycles.denoiser,'persistent',s.render.use_persistent_data)
s.cycles.denoising_use_gpu=True
for i,(samples,dn) in enumerate([(21,'OPENIMAGEDENOISE'),(21,'OPENIMAGEDENOISE'),(21,'OPENIMAGEDENOISE'),(21,'OPTIX'),(21,'OPTIX'),(11,'OPTIX'),(11,'OPTIX'),(11,''),(11,'')]):
    s.cycles.samples=samples
    s.cycles.use_denoising=bool(dn)
    if dn:s.cycles.denoiser=dn
    t0=time.monotonic()
    stage.pose(shot.slug,45+i%2)
    stage.expression()
    print('POSE',i,samples,dn,elapsed(),flush=True)
    stage.take(W/'test'/'timing'/f'{who}-{i}.png',(clip['camera'][45+i%2],shot.az,shot.elev,shot.span,117))
    print('TOTAL',elapsed(),flush=True)

