"""Convert Debbie's authored Auto-Rig Pro deformation skeleton for Afterglow.
The user's original Blender scene is never modified.
"""
import bpy,json,math
from pathlib import Path
from mathutils import Vector,Quaternion
ROOT=Path(__file__).resolve().parent.parent
SOURCE=Path(r'C:\Users\james\Downloads\V3_blender4.4Scene\V3_blender4.4Scene\Debbie_Packed_44.blend')
bpy.ops.wm.open_mainfile(filepath=str(SOURCE),load_ui=False)
if bpy.context.object and bpy.context.object.mode!='OBJECT':bpy.ops.object.mode_set(mode='OBJECT')
source=bpy.data.objects['Debbie_rig'];source.data.pose_position='REST';source.animation_data_clear()
meshes=[o for o in bpy.data.objects if o.type=='MESH' and not o.hide_render and any(m.type=='ARMATURE' and m.object==source for m in o.modifiers)]
mapping={'root.x':'Hips','spine_01.x':'Spine','spine_02.x':'Spine1','spine_03.x':'Spine2','neck.x':'Neck','head.x':'Head'}
parents={'Spine':'Hips','Spine1':'Spine','Spine2':'Spine1','Neck':'Spine2','Head':'Neck'}
for suffix,side in [('l','Left'),('r','Right')]:
 for old,new,parent in [('shoulder','Shoulder','Spine2'),('c_arm_twist_offset','Arm',side+'Shoulder'),('forearm_stretch','ForeArm',side+'Arm'),('hand','Hand',side+'ForeArm'),('thigh_twist','UpLeg','Hips'),('leg_stretch','Leg',side+'UpLeg'),('foot','Foot',side+'Leg'),('toes_01','ToeBase',side+'Foot')]:
  mapping[f'{old}.{suffix}']=side+new;parents[side+new]=parent
 for finger in ['Thumb','Index','Middle','Ring','Pinky']:
  for segment in [1,2,3]:
   old=f'{"c_" if segment>1 else ""}{finger.lower()}{segment}.{suffix}'
   new=f'{side}Hand{finger}{segment}';mapping[old]=new
   parents[new]=side+'Hand' if segment==1 else f'{side}Hand{finger}{segment-1}'
deform=[b for b in source.data.bones if b.use_deform]
data=bpy.data.armatures.new('Debbie dance skeleton');rig=bpy.data.objects.new('Debbie',data);bpy.context.scene.collection.objects.link(rig)
rig.matrix_world=source.matrix_world.copy()
bpy.ops.object.select_all(action='DESELECT');rig.select_set(True);bpy.context.view_layer.objects.active=rig
bpy.ops.object.mode_set(mode='EDIT')
for old in deform:
 b=data.edit_bones.new(mapping.get(old.name,old.name));b.head=old.head_local;b.tail=old.tail_local;b.matrix=old.matrix_local.copy();b.length=old.length
for old in deform:
 name=mapping.get(old.name,old.name);b=data.edit_bones[name]
 parent=parents.get(name)
 if not parent:
  if old.name.startswith('arm_stretch.'): parent=('Left' if old.name.endswith('.l') else 'Right')+'Arm'
  elif old.name.startswith('thigh_stretch.'): parent=('Left' if old.name.endswith('.l') else 'Right')+'UpLeg'
  else:
   ancestor=old.parent
   while ancestor and not ancestor.use_deform: ancestor=ancestor.parent
   parent=mapping.get(ancestor.name,ancestor.name) if ancestor else 'Hips'
 if parent and parent!=name: b.parent=data.edit_bones[parent]
# The source arm twist bones cover half a limb; their child stretch bones keep
# the original weights, while canonical joints span shoulder/elbow/wrist.
for side in ['Left','Right']:
 for name,end in [('Arm','ForeArm'),('ForeArm','Hand'),('UpLeg','Leg'),('Leg','Foot')]:
  data.edit_bones[side+name].tail=data.edit_bones[side+end].head
# Ten three-segment hair chains follow the bob's circumference. The crown
# remains attached to Head; each strip keeps one angular sector to avoid tears.
hair_chains=10
for sector in range(hair_chains):
 angle=(sector+.5)*math.tau/hair_chains
 for segment in range(3):
  name=f'Hair_{sector:02d}_{segment}'
  z=1.575-segment*.085;radius=.085+segment*.009
  b=data.edit_bones.new(name);b.head=(math.cos(angle)*radius,.025+math.sin(angle)*radius,z)
  b.tail=(math.cos(angle)*(radius+.009),.025+math.sin(angle)*(radius+.009),z-.085)
  b.parent=data.edit_bones['Head' if segment==0 else f'Hair_{sector:02d}_{segment-1}']
bpy.ops.object.mode_set(mode='OBJECT')
for o in meshes:
 o.hide_set(False);o.hide_viewport=False;o.animation_data_clear()
 world=o.matrix_world.copy();o.parent=rig;o.matrix_world=world
 for m in list(o.modifiers):
  if m.type=='ARMATURE':m.object=rig;m.use_deform_preserve_volume=False
  else:o.modifiers.remove(m)
 for group in o.vertex_groups:
  if group.name in mapping:group.name=mapping[group.name]
 if o.data.shape_keys:
  o.shape_key_clear()
 if o.name=='Hair_B':
  for sector in range(hair_chains):
   for segment in range(3):o.vertex_groups.new(name=f'Hair_{sector:02d}_{segment}')
  # Connected card islands are assigned together; adjacent strips can sway.
  neighbors=[[] for _ in o.data.vertices]
  for e in o.data.edges:a,b=e.vertices;neighbors[a].append(b);neighbors[b].append(a)
  sectors={};visited=set()
  for vertex in o.data.vertices:
   if vertex.index in visited:continue
   stack=[vertex.index];visited.add(vertex.index);component=[]
   while stack:
    index=stack.pop();component.append(index)
    for n in neighbors[index]:
     if n not in visited:visited.add(n);stack.append(n)
   center=sum((o.data.vertices[i].co for i in component),Vector())/len(component)
   sector=int((math.atan2(center.y-.025,center.x)%math.tau)/math.tau*hair_chains)%hair_chains
   for index in component:sectors[index]=sector
  for v in o.data.vertices:
   for g in list(v.groups):o.vertex_groups[g.group].remove([v.index])
   level=max(0,min(3,(1.60-v.co.z)/.085));lower=int(level);blend=level-lower;blend=blend*blend*(3-2*blend)
   names=['Head']+[f'Hair_{sectors[v.index]:02d}_{s}' for s in range(3)]
   o.vertex_groups[names[lower]].add([v.index],1-blend,'REPLACE')
   if lower<3:o.vertex_groups[names[lower+1]].add([v.index],blend,'REPLACE')
for o in list(bpy.data.objects):
 if o!=rig and o not in meshes:bpy.data.objects.remove(o,do_unlink=True)
for c in bpy.data.collections:c.hide_viewport=False;c.hide_render=False
bpy.context.view_layer.update()

def aim(name,direction):
 b=rig.pose.bones[name];delta=(b.tail-b.head).normalized().rotation_difference(Vector(direction).normalized())
 matrix=delta.to_matrix().to_4x4()@b.matrix;matrix.translation=b.matrix.translation;b.matrix=matrix;bpy.context.view_layer.update()
# Original body is in an A bind. Rebind the authored weights to T so the
# existing Mixamo library can retarget without doubled shoulder offsets.
for side,sign in [('Left',1),('Right',-1)]:
 for part in ['Arm','ForeArm','Hand']:aim(side+part,(sign,0,0))
depsgraph=bpy.context.evaluated_depsgraph_get()
for o in meshes:o.data=bpy.data.meshes.new_from_object(o.evaluated_get(depsgraph),preserve_all_data_layers=True,depsgraph=depsgraph)
bpy.context.view_layer.objects.active=rig;rig.select_set(True)
bpy.ops.object.mode_set(mode='POSE');bpy.ops.pose.armature_apply(selected=False);bpy.ops.object.mode_set(mode='OBJECT')
bpy.context.view_layer.update()

# Preserve packed PBR images; report material nodes to catch unsupported groups.
for material in {m for o in meshes for m in o.data.materials if m}:
 material['afterglow_pbr']=True
 # Convert Blender's Transparent/Mix Shader setup into portable glTF alpha.
 if material.name in ['V3_Hair','Eyebrow','Eyelash']:
  nodes=material.node_tree.nodes;links=material.node_tree.links
  principled=next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
  output=next(n for n in nodes if n.type=='OUTPUT_MATERIAL')
  alpha=next((n for n in nodes if n.type=='TEX_IMAGE' and n.image and 'alpha' in n.image.name.lower()),None)
  if alpha:
   cutoff=nodes.new('ShaderNodeMath');cutoff.operation='GREATER_THAN';cutoff.inputs[1].default_value=.4
   links.new(alpha.outputs['Alpha'],cutoff.inputs[0]);links.new(cutoff.outputs[0],principled.inputs['Alpha'])
  links.new(principled.outputs['BSDF'],output.inputs['Surface'])
  material.use_backface_culling=False
 print('MATERIAL',material.name,[(n.name,n.type) for n in material.node_tree.nodes],flush=True)

for side,sign in [('Left',1),('Right',-1)]:
 aim(side+'Arm',(sign*.25,0,-1));aim(side+'ForeArm',(sign*.15,-.08,-1))
for b in rig.pose.bones:
 b.rotation_mode='QUATERNION'
 for frame in [1,31,61]:b.keyframe_insert('rotation_quaternion',frame=frame)
chest=rig.pose.bones['Spine2'];chest.rotation_quaternion @= Quaternion((1,0,0),.012);chest.keyframe_insert('rotation_quaternion',frame=31)
rig.animation_data.action.name='Debbie breathing'
scene=bpy.context.scene;scene.render.fps=30;scene.frame_start=1;scene.frame_end=61;scene.frame_set(1)
bpy.ops.object.select_all(action='DESELECT');rig.select_set(True)
for o in meshes:o.select_set(True)
report={'source':str(SOURCE),'sourceBones':len(deform),'exportBones':len(data.bones),'mappedBones':len(mapping),'meshes':[{'name':o.name,'vertices':len(o.data.vertices),'unweighted':sum(not any(g.weight>1e-5 and o.vertex_groups[g.group].name in data.bones for g in v.groups) for v in o.data.vertices)} for o in meshes]}
(ROOT/'artifacts/debbie-rig.json').write_text(json.dumps(report,indent=2))
(ROOT/'assets/reference/debbie').mkdir(exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'assets/reference/debbie/debbie-dance.blend'))
bpy.ops.export_scene.gltf(filepath=str(ROOT/'assets/public/models/debbie.glb'),export_format='GLB',use_selection=True,export_animations=True,export_animation_mode='ACTIVE_ACTIONS',export_yup=True,export_skins=True,export_extras=True)
print('DEBBIE READY',json.dumps(report),flush=True)
