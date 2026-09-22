"""Offline derivatives of the user's Grace/Leon files; originals stay untouched.
Run Blender --background --disable-autoexec --python this-file -- grace|leon.
"""
import bpy, sys, json, re
import numpy as np
from pathlib import Path
from mathutils import Vector, Matrix
ROOT=Path(__file__).resolve().parent.parent
kind=sys.argv[sys.argv.index('--')+1]
mapping={'Hip':'Hips','Spine_0':'Spine','Spine_1':'Spine1','Spine_2':'Spine2','Neck_0':'Neck','Head_0':'Head'} if kind=='leon' else {'hip':'Hips','DEF-spine':'Spine','DEF-spine-1':'Spine1','DEF-chest':'Spine2','neck':'Neck','head':'Head'}
for side,suffix in [('Left','L'),('Right','R')]:
 pairs=[('Arm_Clavicle','Shoulder'),('Arm_Upper','Arm'),('Arm_Lower','ForeArm'),('Arm_Hand','Hand'),('Leg_Upper','UpLeg'),('Leg_Lower','Leg'),('Leg_Foot','Foot'),('Leg_Toes','ToeBase')]
 if kind=='leon':
  for old,new in pairs:mapping[f'{suffix}_{old}']=side+new
  for finger in ['Thumb','Index','Middle','Ring','Pinky']:
   for n in [1,2,3]:mapping[f'{suffix}_Hand_{finger}F_{n}']=f'{side}Hand{finger}{n}'
 else:
  for old,new in [('clavicle','Shoulder'),('upper_arm.bend','Arm'),('forearm.bend','ForeArm'),('hand0','Hand'),('thigh.bend','UpLeg'),('shin.bend','Leg'),('foot','Foot'),('toe','ToeBase')]:mapping[f'{old}.{suffix}']=side+new
  for finger in ['Thumb','Index','Middle','Ring','Pinky']:
   for n in [1,2,3]:mapping[f'{"thumb" if finger=="Thumb" else "f_"+finger.lower()}.0{n}.{suffix}']=f'{side}Hand{finger}{n}'

if kind=='leon':
 bpy.ops.wm.read_factory_settings(use_empty=True)
 bpy.ops.import_scene.gltf(filepath=str(ROOT/'assets/reference/leon-source.glb'))
 chosen=['ch0100_10_00','ch0100_20_00','ch0150_40_00','ch0150_45_00','ch0150_50_00','ch0150_02_00','ch0150_01_00']
 sources=[o for o in bpy.data.objects if o.type=='ARMATURE' and any(o.name.startswith(n+' ') for n in chosen)]
 meshes=[o for o in bpy.data.objects if o.type=='MESH' and o.parent in sources]
else:
 bpy.ops.wm.open_mainfile(filepath=r'C:\Users\james\Downloads\Grace+Ashcroft+UnPacked.blend',load_ui=False)
 sources=[bpy.data.objects['Grace_RIG'],bpy.data.objects['Grace_Hair_NEW']]
 names=['Grace_Mesh','Grace_Top Mesh','Grace_Top Metal Mesh','Grace_Pants Mesh','Grace_Boots Mesh','Grace_HairMESH_NEW','Grace_Eyebrows Mesh','Grace_Eyelashes Mesh','Grace_Eyes Mesh_Left','Grace_Eyes Mesh_Right','Grace_Earrings Mesh','Grace Watch Mesh','Grace_Tearline Mesh']
 meshes=[bpy.data.objects[n] for n in names]
if bpy.context.object and bpy.context.object.mode!='OBJECT':bpy.ops.object.mode_set(mode='OBJECT')
for o in sources+meshes:
 if o.name not in bpy.context.scene.collection.objects:bpy.context.scene.collection.objects.link(o)
 o.hide_select=False;o.hide_set(False)
for source in sources:source.data.pose_position='REST';source.animation_data_clear()
for collection in bpy.data.collections:collection.hide_viewport=False;collection.hide_render=False

# Merge the authored deformation skeletons, including facial and cloth helpers.
# Independent source rigs otherwise duplicate the canonical joint names.
data=bpy.data.armatures.new(kind+' dance skeleton');rig=bpy.data.objects.new(kind.title(),data);bpy.context.scene.collection.objects.link(rig)
rig.matrix_world=sources[0].matrix_world.copy()
bpy.ops.object.select_all(action='DESELECT');rig.select_set(True);bpy.context.view_layer.objects.active=rig
bpy.ops.object.mode_set(mode='EDIT'); bones={}; parent_names={}
for source in sources:
 transform=rig.matrix_world.inverted()@source.matrix_world
 selected={b.name for b in source.data.bones if kind=='leon' or b.use_deform or b.name in mapping}
 for b in source.data.bones:
  if b.name not in selected:continue
  name=mapping.get(b.name,b.name)
  if name in bones:continue
  new=data.edit_bones.new(name);new.matrix=transform@b.matrix_local;new.length=max(.005,b.length)
  bones[name]=new
  parent=b.parent
  while parent and parent.name not in selected:parent=parent.parent
  parent_names[name]=mapping.get(parent.name,parent.name) if parent else None
parents={'Spine':'Hips','Spine1':'Spine','Spine2':'Spine1','Neck':'Spine2','Head':'Neck'}
for side in ['Left','Right']:
 for name,parent in [('Shoulder','Spine2'),('Arm',side+'Shoulder'),('ForeArm',side+'Arm'),('Hand',side+'ForeArm'),('UpLeg','Hips'),('Leg',side+'UpLeg'),('Foot',side+'Leg'),('ToeBase',side+'Foot')]:parents[side+name]=parent
 for finger in ['Thumb','Index','Middle','Ring','Pinky']:
  for n in [1,2,3]:parents[f'{side}Hand{finger}{n}']=side+'Hand' if n==1 else f'{side}Hand{finger}{n-1}'
for name,bone in bones.items():
 parent=parents.get(name,parent_names.get(name))
 if parent and parent!=name and parent in bones:bone.parent=bones[parent]
for side in ['Left','Right']:
 for name,end in [('Arm','ForeArm'),('ForeArm','Hand'),('UpLeg','Leg'),('Leg','Foot')]:bones[side+name].tail=bones[side+end].head
bpy.ops.object.mode_set(mode='OBJECT')
for o in meshes:
 o.hide_set(False);o.hide_viewport=False;o.hide_render=False;o.animation_data_clear()
 world=o.matrix_world.copy();o.parent=rig;o.parent_type='OBJECT';o.parent_bone='';o.matrix_world=world
 for modifier in list(o.modifiers):
  if modifier.type=='ARMATURE':modifier.object=rig;modifier.use_deform_preserve_volume=False
  elif modifier.type!='MASK':o.modifiers.remove(modifier)
 for group in o.vertex_groups:
  if group.name in mapping:group.name=mapping[group.name]
 if o.data.shape_keys:o.shape_key_clear()
for o in list(bpy.data.objects):
 if o!=rig and o not in meshes:bpy.data.objects.remove(o,do_unlink=True)
bpy.context.view_layer.update()

def aim(name,direction):
 bone=rig.pose.bones[name];delta=(bone.tail-bone.head).normalized().rotation_difference(Vector(direction).normalized())
 matrix=delta.to_matrix().to_4x4()@bone.matrix;matrix.translation=bone.matrix.translation;bone.matrix=matrix;bpy.context.view_layer.update()
for side,sign in [('Left',1),('Right',-1)]:
 for part in ['Arm','ForeArm']:aim(side+part,(sign,0,0))
 # Imported hand bone tails are not reliable palm directions (Leon/Grace
 # pointed backwards). Use anatomical landmarks for both bend and palm roll.
 hand=rig.pose.bones[side+'Hand']
 palm=rig.pose.bones[side+'HandMiddle1'].head-hand.head
 across=rig.pose.bones[side+'HandIndex1'].head-rig.pose.bones[side+'HandPinky1'].head
 arm=hand.head-rig.pose.bones[side+'ForeArm'].head
 up=rig.pose.bones['Head'].head-rig.pose.bones['Hips'].head
 forward=arm.cross(up)*sign
 def basis(long,wide):
  x=long.normalized();y=(wide-x*wide.dot(x)).normalized();return Matrix((x,y,x.cross(y))).transposed()
 delta=basis(arm,forward)@basis(palm,across).transposed()
 matrix=delta.to_4x4()@hand.matrix;matrix.translation=hand.matrix.translation;hand.matrix=matrix;bpy.context.view_layer.update()
depsgraph=bpy.context.evaluated_depsgraph_get()
for o in meshes:
 o.data=bpy.data.meshes.new_from_object(o.evaluated_get(depsgraph),preserve_all_data_layers=True,depsgraph=depsgraph)
 for modifier in list(o.modifiers):
  if modifier.type!='ARMATURE':o.modifiers.remove(modifier)
bpy.context.view_layer.objects.active=rig
bpy.ops.object.mode_set(mode='POSE');bpy.ops.pose.armature_apply(selected=False);bpy.ops.object.mode_set(mode='OBJECT')

materials={m for o in meshes for m in o.data.materials if m}
loaded={}
source_images={i['name']:i['path'] for i in json.loads((ROOT/'artifacts/grace-inspection.json').read_text())['images']} if kind=='grace' else {}
def image(name):
 if name in loaded:return loaded[name]
 old=bpy.data.images.get(name)
 if old and not old.filepath and old.has_data:loaded[name]=old;return old
 source_path=source_images.get(name, old.filepath if old else name)
 # Blender's // means blend-relative, not a Windows UNC share.
 filename=source_path.replace('\\','/').rsplit('/',1)[-1] or name
 path=ROOT/'assets/reference/grace-textures/textures'/filename
 if not path.is_file():
  candidates=[p for p in path.parent.iterdir() if p.is_file() and p.stem.lower()==re.sub(r'\.\d{3}$','',name).lower()]
  if candidates:path=candidates[0]
  else:raise FileNotFoundError(f'{name}: {path}')
 value=bpy.data.images.load(str(path),check_existing=True);loaded[name]=value;return value
def texture(nodes,links,shader,slot,name,normal=False):
 node=nodes.new('ShaderNodeTexImage');node.image=image(name)
 if normal:
  node.image.colorspace_settings.name='Non-Color'; converter=nodes.new('ShaderNodeNormalMap');links.new(node.outputs['Color'],converter.inputs['Color']);links.new(converter.outputs['Normal'],shader.inputs[slot])
 else:links.new(node.outputs['Color'],shader.inputs[slot])
 return node
def hair_color_in_opacity_uv():
 # The original hair's diffuse group scales U by 5/3, while opacity uses
 # unscaled UVs. glTF packs color and alpha into one image, so bake that
 # mapping into the color pixels before the exporter combines the channels.
 src=image('GraceHair_D');w,h=src.size
 pixels=np.empty(w*h*4,dtype=np.float32);src.pixels.foreach_get(pixels);pixels=pixels.reshape(h,w,4)
 x=((np.arange(w)+.5)*5/3-.5)%w;lo=np.floor(x).astype(int);t=(x-lo)[None,:,None]
 mapped=(pixels[:,lo,:]*(1-t)+pixels[:,(lo+1)%w,:]*t).astype(np.float32)
 result=bpy.data.images.new('GraceHair_D_Mapped',width=w,height=h,alpha=True);result.colorspace_settings.name='sRGB';result.pixels.foreach_set(mapped.ravel());result.pack()
 return result
if kind=='grace':
 overrides={'FACE':'Grace_Face.jpg','EyeSocket-2':'Grace_Face.jpg','BODY---arms':'Grace Arms D.jpg','BODY---legs':'Grace Legs D.jpg','BODY---torso':'Grace Torso D.png','GENS---torso':'Grace Torso D.png','GENS---torso.Anus':'Grace Torso D.png','GraceHair-2':'GraceHair_D'}
 for material in materials:
  originals=[n.image.name for n in material.node_tree.nodes if n.type=='TEX_IMAGE' and n.image]
  base=overrides.get(material.name)
  if not base:base=next((n for n in originals if any(tag in n.lower() for tag in ['diffuse','_albs','_eyes_d','grace arms','grace legs','grace_face','mouthd']) or re.search(r'(_D|_D1|_DN_1001)$',n)),None)
  nodes=material.node_tree.nodes;nodes.clear();links=material.node_tree.links
  shader=nodes.new('ShaderNodeBsdfPrincipled');output=nodes.new('ShaderNodeOutputMaterial');links.new(shader.outputs['BSDF'],output.inputs['Surface'])
  shader.inputs['Roughness'].default_value=.52
  if base:
   color_node=texture(nodes,links,shader,'Base Color',base)
   if material.name=='GraceHair-2':color_node.image=hair_color_in_opacity_uv()
  elif 'Moisture' in material.name or 'Tear' in material.name:shader.inputs['Alpha'].default_value=.03
  else:shader.inputs['Base Color'].default_value=(.12,.10,.08,1)
  normal=next((n for n in originals if re.search(r'(_N|_nm|_Normal)$',n)),None)
  if normal and 'Moisture' not in material.name:texture(nodes,links,shader,'Normal',normal,True)
  alpha='GraceHair_O' if material.name=='GraceHair-2' else next((n for n in originals if 'acot-alpha' in n.lower()),None)
  if not alpha and ('Eyebrow' in material.name or 'Eyelash' in material.name):alpha=base
  if alpha:
   node=nodes.new('ShaderNodeTexImage');node.image=image(alpha)
   grayscale=alpha=='GraceHair_O' or 'acot-alpha' in alpha.lower()
   if grayscale:node.image.colorspace_settings.name='Non-Color'
   cutoff=nodes.new('ShaderNodeMath');cutoff.operation='GREATER_THAN';cutoff.inputs[1].default_value=.3
   links.new(node.outputs['Color'] if grayscale else node.outputs['Alpha'],cutoff.inputs[0]);links.new(cutoff.outputs[0],shader.inputs['Alpha'])
  if material.name=='GraceHair-2':
   material['afterglow_surface']='hair';shader.inputs['Roughness'].default_value=.85;shader.inputs['Specular IOR Level'].default_value=.1
   material['afterglow_tint']=[.45,.37,.27]
   for node in nodes:
    if node.type=='NORMAL_MAP':node.inputs['Strength'].default_value=.15
  if material.name in ['Eyebrows-1','Eyelash-1']:
   # The authored shader multiplies the pale strand texture by a brown tint.
   tint=nodes.new('ShaderNodeMixRGB');tint.blend_type='MULTIPLY';tint.inputs[0].default_value=1;tint.inputs[2].default_value=(.10,.075,.05,1)
   color=shader.inputs['Base Color'].links[0].from_socket;links.new(color,tint.inputs[1]);links.new(tint.outputs[0],shader.inputs['Base Color'])
   shader.inputs['Roughness'].default_value=.8;shader.inputs['Specular IOR Level'].default_value=.2
   material['afterglow_tint']=[.10,.075,.05] if material.name=='Eyebrows-1' else [.04,.03,.02]
  if material.name=='Eye Right':
   material['afterglow_surface']='eye';shader.inputs['Roughness'].default_value=.28
   shader.inputs['Coat Weight'].default_value=.25;shader.inputs['Coat Roughness'].default_value=.12
   for node in nodes:
    if node.type=='NORMAL_MAP':node.inputs['Strength'].default_value=.25
  if 'Moisture' in material.name or 'Tear' in material.name:
   material['afterglow_surface']='eye-shell';shader.inputs['Base Color'].default_value=(1,1,1,1)
   shader.inputs['Alpha'].default_value=.06;shader.inputs['Roughness'].default_value=.12
   shader.inputs['IOR'].default_value=1.376
  material.use_backface_culling=False
if kind=='leon':
 for material in materials:
  name=material.name.lower(); stem=None
  if 'face' in name:stem='ch0100_10_00_00_Face_Virus01_ALBD'
  elif 'teeth' in name:stem='Parts_Human_Mouth01_ALBD'
  elif 'eyebrow' in name or 'eyelash' in name:stem='Parts_Human_Eyebrow00_ALBS'
  elif 'beard' in name:stem='ch0100_10_00_00_Beard_ALBS'
  elif 'hair' in name:stem='ch0100_20_00_00_Hair_ALBS'
  elif 'shirt' in name or 'tie' in name:stem='ch0150_40_Shirts_ALBD'
  elif 'jacket' in name:stem='ch0150_45_Jacket_ALBD'
  elif 'shoes' in name or 'socks' in name:stem='ch0150_50_Shoes_ALBD'
  elif 'pants' in name or 'belt' in name:stem='ch0150_50_LowerBody_ALBD'
  elif 'handl' in name:stem='ch0150_02_HandL_ALBD'
  elif 'handr' in name or 'arm_l' in name:stem='ch0150_01_00_03_Arm_Virus03_ALBD'
  shader=next((n for n in material.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
  if not shader:continue
  links=material.node_tree.links
  for slot in ['Metallic','Roughness','Normal']:
   for link in list(shader.inputs[slot].links):links.remove(link)
  shader.inputs['Metallic'].default_value=.55 if 'metal' in name else 0
  shader.inputs['Roughness'].default_value=.5
  if stem:
   node=material.node_tree.nodes.new('ShaderNodeTexImage');node.image=bpy.data.images.load(str(ROOT/'assets/reference/leon-blender/portable-textures'/(stem+'.png')),check_existing=True)
   links.new(node.outputs['Color'],shader.inputs['Base Color'])
for material in materials:material['afterglow_pbr']=True
used={n.image for material in materials for n in material.node_tree.nodes if n.type=='TEX_IMAGE' and n.image}
for img in used:
 width,height=img.size
 if max(width,height)>4096:factor=4096/max(width,height);img.scale(max(1,round(width*factor)),max(1,round(height*factor)))
 img.pack()
# A portable neutral rig needs no baked dance: Afterglow retargets its library.
bpy.ops.object.select_all(action='DESELECT');rig.select_set(True)
for o in meshes:o.select_set(True)
if kind=='grace':
 for name in ['Grace_Eyes Mesh_Left','Grace_Eyes Mesh_Right']:
  eye=bpy.data.objects[name]
  assert eye.parent_type=='OBJECT' and len(eye.data.polygons)>0 and eye.select_get(),f'Missing eye: {name}'
out=ROOT/f'assets/public/models/{kind}.glb'
bpy.ops.export_scene.gltf(filepath=str(out),export_format='GLB',use_selection=True,export_animations=False,export_extras=True,export_apply=False,export_image_format='AUTO',export_def_bones=False)
report={'character':kind,'meshes':len(meshes),'bones':len(rig.data.bones),'mapped':list(mapping.values()),'images':len(used),'bytes':out.stat().st_size}
(ROOT/f'artifacts/{kind}-preparation.json').write_text(json.dumps(report,indent=2))
print('PREPARED',json.dumps(report),flush=True)
