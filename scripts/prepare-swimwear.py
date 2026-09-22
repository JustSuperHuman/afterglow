"""Rig the user-supplied static scan and export a dance-ready neutral bind.
Blender --background --python scripts/prepare-swimwear.py
Original geometry/materials are retained in assets/reference/white-swimwear/original.glb.
"""
import bpy, math, json
from pathlib import Path
from mathutils import Vector, Quaternion

ROOT=Path(__file__).resolve().parent.parent
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(ROOT/'assets/reference/white-swimwear/original.glb'))
mesh=next(o for o in bpy.data.objects if o.type=='MESH')
bpy.ops.object.select_all(action='DESELECT'); mesh.select_set(True)
bpy.context.view_layer.objects.active=mesh
bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
mesh.parent=None
# Weld UV seams for the heat solver; UV coordinates remain per-face corners.
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.mesh.remove_doubles(threshold=.000015)
bpy.ops.mesh.normals_make_consistent(inside=False)
bpy.ops.object.mode_set(mode='OBJECT')
floor=min(v.co.z for v in mesh.data.vertices)
for v in mesh.data.vertices: v.co.z-=floor
mesh.name='White swimwear'; mesh.data.name='White swimwear weighted surface'

armature=bpy.data.armatures.new('White swimwear humanoid')
rig=bpy.data.objects.new('White swimwear rig',armature); bpy.context.collection.objects.link(rig)
bpy.context.view_layer.objects.active=rig; mesh.select_set(False); rig.select_set(True)
bpy.ops.object.mode_set(mode='EDIT')
# Coordinates fitted to the scan's asymmetric standing pose, in Blender Z-up.
def P(x,y,z): return (x,y,z-floor)
def bone(name,head,tail,parent=None):
 b=armature.edit_bones.new(name); b.head=head; b.tail=tail
 if parent: b.parent=armature.edit_bones[parent]
 return b
bone('Hips',P(0,.04,-.025),P(0,.025,.13))
bone('Spine',P(0,.025,.13),P(0,.015,.30),'Hips')
bone('Spine1',P(0,.015,.30),P(0,.015,.46),'Spine')
bone('Spine2',P(0,.015,.46),P(0,.025,.60),'Spine1')
bone('Neck',P(0,.025,.60),P(-.015,.012,.71),'Spine2')
bone('Head',P(-.015,.012,.71),P(-.022,.02,.91),'Neck')
points={
 'Left': {'shoulder':(.173,.042,.565),'elbow':(.244,.130,.275),'wrist':(.199,-.023,-.017),'hand':(.168,-.083,-.145),'hip':(.073,.042,-.054),'knee':(.066,.057,-.442),'ankle':(.053,.091,-.858),'toe':(.051,-.085,-.922)},
 'Right': {'shoulder':(-.174,.032,.559),'elbow':(-.214,.012,.284),'wrist':(-.246,-.090,-.028),'hand':(-.248,-.110,-.150),'hip':(-.070,.020,-.054),'knee':(-.039,-.048,-.430),'ankle':(-.033,.010,-.864),'toe':(-.050,-.154,-.921)},
}
for side,p in points.items():
 s=1 if side=='Left' else -1
 bone(side+'Shoulder',P(s*.034,.025,.58),P(*p['shoulder']),'Spine2')
 bone(side+'Arm',P(*p['shoulder']),P(*p['elbow']),side+'Shoulder')
 bone(side+'ForeArm',P(*p['elbow']),P(*p['wrist']),side+'Arm')
 bone(side+'Hand',P(*p['wrist']),P(*p['hand']),side+'ForeArm')
 bone(side+'UpLeg',P(*p['hip']),P(*p['knee']),'Hips')
 bone(side+'Leg',P(*p['knee']),P(*p['ankle']),side+'UpLeg')
 bone(side+'Foot',P(*p['ankle']),P(*p['toe']),side+'Leg')
 toe=Vector(P(*p['toe'])); bone(side+'ToeBase',toe,toe+Vector((0,-.035,0)),side+'Foot')
bpy.ops.object.mode_set(mode='OBJECT')
mesh.select_set(True)
bpy.ops.object.parent_set(type='ARMATURE_AUTO')
bpy.context.view_layer.update()
missing=[v.index for v in mesh.data.vertices if not any(g.weight>1e-6 for g in v.groups)]
print('SKIN',len(mesh.data.vertices),'vertices;',len(missing),'unweighted',flush=True)
if len(missing)>len(mesh.data.vertices)*.01: raise RuntimeError('Automatic skinning failed; inspect the scan topology')
# Any tiny isolated scan islands inherit the closest already weighted vertex.
if missing:
 from mathutils.kdtree import KDTree
 unweighted=set(missing); tree=KDTree(len(mesh.data.vertices)-len(missing))
 for v in mesh.data.vertices:
  if v.index not in unweighted: tree.insert(v.co,v.index)
 tree.balance()
 for index in missing:
  _,nearest,_=tree.find(mesh.data.vertices[index].co)
  for g in mesh.data.vertices[nearest].groups: mesh.vertex_groups[g.group].add([index],g.weight,'REPLACE')

# A posed scan has hand/hip and thigh/thigh contacts. Heat alone leaks across
# those surfaces. Repaint anatomical regions before changing the bind pose.
def smooth(a,b,x):
 t=max(0,min(1,(x-a)/(b-a))); return t*t*(3-2*t)
def interpolate(knots,x):
 for (a,u),(b,v) in zip(knots,knots[1:]):
  if x<=b: return u+(v-u)*max(0,min(1,(x-a)/(b-a)))
 return knots[-1][1]
def mix_weights(a,b,t):
 return {k:a.get(k,0)*(1-t)+b.get(k,0)*t for k in set(a)|set(b)}
def chain_weights(knots,z):
 if z<=knots[0][0]: return {knots[0][1]:1}
 for (a,na),(b,nb) in zip(knots,knots[1:]):
  if z<=b: return {na:1} if na==nb else {na:1-smooth(a,b,z),nb:smooth(a,b,z)}
 return {knots[-1][1]:1}
import numpy as np
base_image=next(n.image for n in mesh.data.materials[0].node_tree.nodes if n.type=='TEX_IMAGE' and any(l.to_socket.name=='Base Color' for l in n.outputs['Color'].links))
pixels=np.array(base_image.pixels[:]).reshape(base_image.size[1],base_image.size[0],4)
vertex_colors={}
for loop in mesh.data.loops:
 u,v=mesh.data.uv_layers.active.data[loop.index].uv
 vertex_colors[loop.vertex_index]=pixels[int(v*(base_image.size[1]-1))%base_image.size[1],int(u*(base_image.size[0]-1))%base_image.size[0],:3]
regions={}
for v in mesh.data.vertices:
 x,y,height=v.co; z=height+floor; side='Left' if x>0 else 'Right'; s=1 if x>0 else -1
 # Most torso vertices cannot receive any arm or hand weight, even where the
 # source scan's fingers touch the wrap. The shoulder transition stays soft.
 cut=interpolate([(-.22,.29),(-.16,.194),(-.08,.180),(.02,.174),(.18,.164),(.30,.164),(.43,.153),(.56,.138),(.65,.14)],z)
 arm=smooth(cut-.008,cut+.014,abs(x))*(1-smooth(.59,.69,z))*smooth(-.215,-.155,z)
 if side=='Right': arm=smooth(cut-.014,cut+.008,abs(x))*(1-smooth(.59,.69,z))*smooth(-.23,-.17,z)
 p=points[side]; elbow=p['elbow'][2]; wrist=p['wrist'][2]
 if z<.45:
  a=Vector(p['shoulder'] if z>elbow else p['elbow'] if z>wrist else p['wrist']); b=Vector(p['elbow'] if z>elbow else p['wrist'] if z>wrist else p['hand'])
  delta=b-a; closest=a+delta*max(0,min(1,(Vector((x,y,z))-a).dot(delta)/delta.length_squared))
  distance=(Vector((x,y,z))-closest).length
  radius=interpolate([(-.22,.025),(-.1,.037),(.02,.033),(.2,.040),(.45,.05)],z)
  rx=interpolate([(-.22,.15),(-.08,.178),(.03,.17),(.17,.135),(.3,.13),(.45,.15)],z)
  body_distance=math.sqrt((x/rx)**2+((y-.032)/.104)**2)
  difference=body_distance-distance/radius
  arm=smooth(-.2,.2,difference)*smooth(-.23,-.18,z)
  color=vertex_colors[v.index]
  cloth=(float(color[0])-float(color[2])<.10 and float(color[1])>.22)
  if z<.06 and cloth: arm=0
  if z<.36: arm=1 if arm>.5 else 0
 regions[v.index]=1 if arm>.5 else 0
 arms=chain_weights([(wrist-.025,side+'Hand'),(wrist+.035,side+'ForeArm'),(elbow-.05,side+'ForeArm'),(elbow+.065,side+'Arm'),(.555,side+'Arm'),(.635,side+'Shoulder')],z)
 torso=chain_weights([(.02,'Hips'),(.205,'Spine'),(.365,'Spine1'),(.52,'Spine2'),(.642,'Neck'),(.715,'Head')],z)
 # Long hair follows the head, with a softened root around the neck.
 if z>.48 and y>.065 and abs(x)<.145: torso=mix_weights(torso,{'Head':1},smooth(.48,.63,z))
 leftKnee=Vector(points['Left']['knee']); rightKnee=Vector(points['Right']['knee'])
 # At close legs, the sagittal distance helps preserve the bent right knee.
 centers={}
 for leg in ['Left','Right']:
  pp=points[leg]; lo=Vector(pp['ankle'] if z<pp['knee'][2] else pp['knee']); hi=Vector(pp['knee'] if z<pp['knee'][2] else pp['hip'])
  t=max(0,min(1,(z-lo.z)/(hi.z-lo.z))); c=lo.lerp(hi,t); centers[leg]=(x-c.x)**2+(y-c.y)**2*.4
 left=smooth(-.003,.003,centers['Right']-centers['Left'])
 legs={}
 for leg,portion in [('Left',left),('Right',1-left)]:
  pp=points[leg]; knee=pp['knee'][2]; ankle=pp['ankle'][2]
  w=chain_weights([(ankle-.027,leg+'Foot'),(ankle+.035,leg+'Leg'),(knee-.055,leg+'Leg'),(knee+.065,leg+'UpLeg'),(-.13,leg+'UpLeg'),(.045,'Hips')],z)
  toe=smooth(.0,.05,pp['toe'][1]-y)* (1-smooth(ankle-.02,ankle+.025,z))
  w=mix_weights(w,{leg+'ToeBase':1},toe)
  for key,value in w.items(): legs[key]=legs.get(key,0)+value*portion
 body=mix_weights(legs,torso,smooth(-.09,.055,z))
 weights=mix_weights(body,arms,arm)
 # Remove all heat-solver influences and install the anatomically constrained
 # weights. The scan, UVs, original outfit and texture maps stay unchanged.
 for g in list(v.groups): mesh.vertex_groups[g.group].remove([v.index])
 for name,weight in weights.items():
  if weight>.00001: mesh.vertex_groups[name].add([v.index],weight,'REPLACE')

# Remove the scan bridges at hand/hip contact. A stretched triangle is not a
# hand separation. Keep the natural shoulder connection above the armpit.
import bmesh
bm=bmesh.new(); bm.from_mesh(mesh.data); bm.verts.ensure_lookup_table()
bridges=[f for f in bm.faces if max(v.co.z+floor for v in f.verts)<.35 and len({regions[v.index] for v in f.verts})>1]
print('Separating hand/body scan bridges:',len(bridges),flush=True)
bmesh.ops.delete(bm,geom=bridges,context='FACES')
edges=[e for e in bm.edges if e.is_boundary and max(v.co.z+floor for v in e.verts)<.36]
filled=bmesh.ops.holes_fill(bm,edges=edges,sides=0)
for f in filled.get('faces',[]):
 f.smooth=True
bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
bm.to_mesh(mesh.data); bm.free(); mesh.data.update()
bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'assets/reference/white-swimwear/painted.blend'))

def aim(name,direction):
 bpy.context.view_layer.update(); b=rig.pose.bones[name]
 current=(b.tail-b.head).normalized(); delta=current.rotation_difference(Vector(direction).normalized())
 matrix=delta.to_matrix().to_4x4()@b.matrix; matrix.translation=b.matrix.translation; b.matrix=matrix
 bpy.context.view_layer.update()

# Lift arms into a neutral dance bind and straighten the weight-bearing legs.
# This avoids adding mocap T-pose offsets to the scan's lowered arms.
for name in ['Hips','Spine','Spine1','Spine2','Neck','Head']: aim(name,(0,0,1))
for side,s in [('Left',1),('Right',-1)]:
 for part in ['Shoulder','Arm','ForeArm','Hand']: aim(side+part,(s,0,0))
 for part in ['UpLeg','Leg']: aim(side+part,(0,0,-1))
 for part in ['Foot','ToeBase']: aim(side+part,(0,-1,0))

depsgraph=bpy.context.evaluated_depsgraph_get()
mesh.data=bpy.data.meshes.new_from_object(mesh.evaluated_get(depsgraph),preserve_all_data_layers=True,depsgraph=depsgraph)
bpy.context.view_layer.objects.active=rig; mesh.select_set(False)
bpy.ops.object.mode_set(mode='POSE'); bpy.ops.pose.armature_apply(selected=False); bpy.ops.object.mode_set(mode='OBJECT')
bpy.context.view_layer.update()
# A relaxed breathing action for quiet music and standalone rig preview.
for side,s in [('Left',1),('Right',-1)]:
 aim(side+'Arm',(s*.16,0,-1)); aim(side+'ForeArm',(s*.08,-.06,-1))
for b in rig.pose.bones:
 b.rotation_mode='QUATERNION'
 for frame in [1,31,61]: b.keyframe_insert('rotation_quaternion',frame=frame)
chest=rig.pose.bones['Spine2']; chest.rotation_quaternion @= Quaternion((1,0,0),.012); chest.keyframe_insert('rotation_quaternion',frame=31)
rig.animation_data.action.name='Swimwear breathing'
bpy.context.scene.render.fps=30; bpy.context.scene.frame_start=1; bpy.context.scene.frame_end=61; bpy.context.scene.frame_set(1)
bpy.ops.object.select_all(action='DESELECT'); rig.select_set(True); mesh.select_set(True)
bpy.context.view_layer.objects.active=mesh
bpy.ops.object.vertex_group_limit_total(limit=4)
bpy.ops.object.vertex_group_normalize_all(lock_active=False)
report={'vertices':len(mesh.data.vertices),'bones':len(rig.data.bones),'unweighted':sum(not any(g.weight>1e-6 for g in v.groups) for v in mesh.data.vertices),'boneNames':[b.name for b in rig.data.bones]}
(ROOT/'artifacts/swimwear-rig.json').write_text(json.dumps(report,indent=2))
bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'assets/reference/white-swimwear/rigged.blend'))
bpy.ops.export_scene.gltf(filepath=str(ROOT/'assets/public/models/white-swimwear.glb'),export_format='GLB',use_selection=True,export_animations=True,export_animation_mode='ACTIONS',export_yup=True,export_skins=True,export_extras=True)
print('RIG READY',json.dumps(report),flush=True)
