"""Production sets and material response used in the workout edits.

The amber and slate sets are independent Blender libraries. Each contains
the sculpted platform, cyclorama and seven matched luminaires.
"""
from pathlib import Path
import bpy

def arena(stage,style):
    scene=stage.s
    kind={'amber':'Mr','slate':'Ms'}[style]
    path=Path(__file__).with_name('sets')/(kind+'-stage.blend')
    for ob in list(scene.objects):
        if ob.type=='LIGHT' or ob.get('cyclorama'):
            bpy.data.objects.remove(ob,do_unlink=True)
    with bpy.data.libraries.load(str(path),link=False) as (src,dst):
        dst.objects=src.objects[:]
    order=['Octa · warm key','Book · fill','Strip · silver','Strip · gold','Grid · crown','Eye light','Studio · graphite','Backdrop pool','Rubber inlay','Perimeter','Bead']
    objects={o.name:o for o in dst.objects}
    assert set(objects)==set(order),list(objects)
    for name in order:
        ob=objects[name]
        scene.collection.objects.link(ob)
        ob.hide_set(False)
    scene.view_settings.exposure=-1.597 if kind=='Ms' else -1.797
    scene.cycles.adaptive_threshold=.023
    scene.cycles.adaptive_min_samples=min(scene.cycles.samples,6)
    scene.cycles.max_bounces=5
    scene.cycles.transparent_max_bounces=18
    scene.cycles.sample_clamp_indirect=5.6
    scene.cycles.denoising_use_gpu=scene.cycles.device=='GPU'

def skin_tissue(stage):
    parts=('MrColor Arm','MrColor Body','MrColor Head','MrColor Leg','MsColor eyelid skin','MsColor head','MsColor neck skin')
    for mat in bpy.data.materials:
        if not mat.use_nodes or not any(mat.name.endswith(n) for n in parts):continue
        tree=mat.node_tree
        b=next((n for n in tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
        if not b or not b.inputs['Base Color'].is_linked:continue
        tone=b.inputs['Base Color'].links[0].from_socket
        luma=tree.nodes.new('ShaderNodeRGBToBW')
        luma.location=(b.location.x-540,b.location.y-570)
        ramp=tree.nodes.new('ShaderNodeMapRange')
        ramp.location=(b.location.x-310,b.location.y-570)
        ramp.clamp=True
        for i,value in enumerate((.015,.094 if stage.f else .210,0.,.126 if stage.f else .201)):
            ramp.inputs[1+i].default_value=value
        tree.links.new(tone,luma.inputs[0])
        tree.links.new(luma.outputs[0],ramp.inputs[0])
        tree.links.new(ramp.outputs[0],b.inputs['Subsurface Weight'])
        b.inputs['Subsurface Radius'].default_value=(1.,.454,.25)
        b.inputs['Subsurface Scale'].default_value=.00175
