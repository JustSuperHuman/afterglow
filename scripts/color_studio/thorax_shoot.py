"""Matched, registered studio crops for the torso comparison."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from shoot import *

# Each clip tracks the same skeletal landmarks in both sculpts.
cuts=[
  ('press',-21,18,3,.804,-.131,.023),
  ('lunge',55,77,3,.796,-.122,.044),
  ('row',157,131,42,.785,-.083,-.045),
  ('press',-156,-183,7,.826,-.137,-.029),
  ('curl',-1,-39,4,.824,-.119,.037),
  ('press',66,41,-4,.747,-.139,.048),
  ('lunge',-145,-174,9,.797,-.107,-.022),
  ('row',-43,-62,-12,.854,-.068,.083),
]
def compose(stage,c,i,n):
    slug,a,b,rise,span,h,aim=cuts[c]
    t=i/(n-1)
    u=.5-.5*math.cos(t*pi)
    az=a+(b-a)*(.24*t+.76*u)
    g=(stage.point('LeftArm')+stage.point('RightArm'))*.5
    center=g.copy()
    center[2]+=h
    center[1]-=aim
    if slug=='row':
        center[1]+=.078
        center[2]-=.013
    return (tuple(center),az,rise,span-.015*(1.-math.cos(2*pi*t)),98.)
def diagnostic(mode):
    for m in bpy.data.materials:
        if not m.use_nodes or not any(x in m.name for x in ('MrColor Head','MrColor Body','MrColor Arm','MrColor Leg')):continue
        t=m.node_tree
        b=next((n for n in t.nodes if n.type=='BSDF_PRINCIPLED'),None)
        if not b:continue
        if mode=='unlit':
            em=t.nodes.new('ShaderNodeEmission')
            t.links.new(b.inputs['Base Color'].links[0].from_socket,em.inputs['Color'])
            em.inputs['Strength'].default_value=3.45
            t.links.new(em.outputs[0],next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL').inputs[0])
        else:
            if mode in ('plain','noNormal'):
                for l in list(b.inputs['Normal'].links):t.links.remove(l)
            if mode in ('plain','colorless'):
                for l in list(b.inputs['Base Color'].links):t.links.remove(l)
                b.inputs['Base Color'].default_value=(.614,.318,.197,1.)
                for l in list(b.inputs['Roughness'].links):t.links.remove(l)
                b.inputs['Roughness'].default_value=.54

def run(tag,cap,out,size,samples,frames,angles,mode=None):
    who='mr-color'
    stage=Stage(who,tag,cap,int(size),int(samples),1080/840,True)
    arena(stage,'amber');skin_tissue(stage)
    if mode:diagnostic(mode)
    for c in map(int,angles):
        slug=cuts[c][0]
        move=next(v for v in programs[who] if v.slug==slug)
        clip=stage.load(slug);n=len(clip['mat'])
        path=W/'studio'/out/str(c)
        for i in (range(n) if frames=='full' else [int(f) for f in frames.split(',')]):
            dest=path/f'{i:04d}.png'
            if dest.is_file() and dest.stat().st_size>8192:continue
            stage.pose(slug,i)
            express(stage,move,0,i,n)
            stage.take(dest,compose(stage,c,i,n))
if __name__=='__main__':
    run(*sys.argv[sys.argv.index('--')+1:])
