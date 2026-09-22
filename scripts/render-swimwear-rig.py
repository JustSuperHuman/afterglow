import bpy, sys, math
from pathlib import Path
from mathutils import Vector
ROOT=Path(__file__).resolve().parent.parent
mode=sys.argv[sys.argv.index('--')+1] if '--' in sys.argv else 'rigged'
bpy.ops.wm.open_mainfile(filepath=str(ROOT/f'assets/reference/white-swimwear/{mode}.blend'))
mesh=next(o for o in bpy.data.objects if o.type=='MESH');rig=next(o for o in bpy.data.objects if o.type=='ARMATURE')
for o in list(bpy.data.objects):
 if o.type not in ['MESH','ARMATURE']: bpy.data.objects.remove(o,do_unlink=True)
scene=bpy.context.scene; scene.frame_set(1)
if mode=='painted':
 colors=mesh.data.color_attributes.new(name='Weights',type='FLOAT_COLOR',domain='CORNER')
 groups={g.index:g.name for g in mesh.vertex_groups}
 for loop in mesh.data.loops:
  arm=sum(g.weight for g in mesh.data.vertices[loop.vertex_index].groups if 'Arm' in groups[g.group] or 'Hand' in groups[g.group] or 'Shoulder' in groups[g.group])
  colors.data[loop.index].color=(.8*arm+.05,.4*(1-arm)+.05,.5*(1-arm)+.05,1)
 material=bpy.data.materials.new('Weight inspection');material.use_nodes=True
 shader=material.node_tree.nodes.get('Principled BSDF'); node=material.node_tree.nodes.new('ShaderNodeVertexColor');node.layer_name='Weights'
 material.node_tree.links.new(node.outputs['Color'],shader.inputs['Base Color']); mesh.data.materials.clear(); mesh.data.materials.append(material)
scene.render.engine='CYCLES';scene.cycles.samples=16
scene.render.resolution_x=1000;scene.render.resolution_y=1200;scene.render.resolution_percentage=100
scene.world=bpy.data.worlds.new('Studio');scene.world.color=(.3,.3,.3)
center=Vector((0,0,1.05))
for pos,power in [((2,-4,4),600),((-3,-1,2),400),((1,3,3),500)]:
 bpy.ops.object.light_add(type='AREA',location=pos);bpy.context.object.data.energy=power;bpy.context.object.data.size=4
 bpy.context.object.rotation_euler=(center-bpy.context.object.location).to_track_quat('-Z','Y').to_euler()
bpy.ops.object.camera_add();scene.camera=bpy.context.object;scene.camera.data.type='ORTHO';scene.camera.data.ortho_scale=2.25
for name,axis in [('front',(0,-4,0)),('side',(4,0,0))]:
 scene.camera.location=center+Vector(axis);scene.camera.rotation_euler=(center-scene.camera.location).to_track_quat('-Z','Y').to_euler()
 scene.render.filepath=str(ROOT/f'artifacts/swimwear-{mode}-{name}.png');bpy.ops.render.render(write_still=True)
