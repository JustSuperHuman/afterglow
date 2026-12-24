"""Batch optic and material proofs, each set with a fixed camera and light transform."""
from pathlib import Path
import sys,math,bpy
sys.path.insert(0,str(Path(__file__).parent))
from lighting import studio,angle
from mathutils import Vector
args=sys.argv[sys.argv.index('--')+1:]
tag,who,device,px,samples=args[:5]
root=Path(__file__).resolve().parents[2]/'artifacts/color-refine'
folder=root/tag.split('@')[0]
prefix=root/'look'/tag
prefix.mkdir(exist_ok=True,parents=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(folder/(who+'.glb')),merge_vertices=True)
s,cam=studio(int(px),int(samples),device=='gpu')
f=who=='ms-color'
views={
    'portrait':((0,-.068,1.670 if f else 1.669),21,3,.486 if f else .466,96),
    'eyes':((.002,-.103,1.669 if f else 1.677),-7,5,.216,132),
    'profile':((0,-.02,1.648 if f else 1.675),85,6,.416,112),
    'reverse':((0,.007,1.646 if f else 1.676),152,10,.40,112),
    'chest':((0,-.061,1.324 if f else 1.35),15,2,.57,100),
    'back':((0,-.028,1.284 if f else 1.36),199,2,.588,98),
    'waist':((0,-.035,.917 if f else .969),21,2,.567,120),
    'side':((.024,0,.946 if f else .972),73,4,.52,104),
    'thigh':((.064,-.042,.63),38,4,.614,110),
    'arm':((.403,0,1.438 if f else 1.46),5,19,.45,109),
    'hand':((.81 if f else .87,0,1.446 if f else 1.46),15,54,.28,112),
    'foot':((.075,-.102,.055),30,32,.34,100),
}
for label in (args[5:] or views):
    angle(cam,*views[label])
    s.render.filepath=str(prefix/(who+'-'+label+'.png'))
    bpy.ops.render.render(write_still=True)
    print('rendered',who,label,flush=True)
