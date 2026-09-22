"""Make local, skinned GLB derivatives; keep downloaded Blender files untouched.

Run with installed Blender, --background --disable-autoexec --python this-file -- samus|mario|hornet
Embedded source scripts are never executed. Materials/procedural geometry are
converted for the runtime; original animation controls remain in source files.
"""
import bpy
import sys
import json
import math
from collections import defaultdict
from pathlib import Path
from mathutils import Vector, Matrix

ROOT = Path(__file__).resolve().parent.parent
kind = sys.argv[sys.argv.index('--') + 1]
files = {'samus': 'samus/V1.1/DreadSamus_Public_v1.1.blend', 'mario': 'mario/Mario_RIG.blend', 'hornet': 'hornet/Dynamic Hornet v1.0.0.blend', 'spider-man-bnd':'spider-man-bnd/Spider-Man+Brand+New+Day.blend'}
source_path = ROOT / 'assets/reference/franchise-rigs' / files[kind]
bpy.ops.wm.open_mainfile(filepath=str(source_path), load_ui=False, use_scripts=False)
source = bpy.data.objects[{'samus': 'Samus_rig', 'mario': 'Mario_RIG', 'hornet': 'RIG-Hornet', 'spider-man-bnd':'Rig'}[kind]]
if bpy.context.object and bpy.context.object.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')
source.data.pose_position = 'REST'
source.animation_data_clear()
meshes = [o for o in bpy.data.objects if o.type == 'MESH' and o.visible_get() and not o.hide_render and any(m.type == 'ARMATURE' and m.object == source for m in o.modifiers)]
if kind == 'mario':
    # Lattice-controlled blink shells intersect the neutral eyes without the
    # Blender controller rig. Use the authored open eyes for dance playback.
    meshes = [o for o in meshes if 'eyelids' not in o.name and 'cormea' not in o.name]
if kind == 'hornet':
    # The authored eye silhouette is generated separately from the head shader.
    # Resolve it to a head-bound surface so the portable face retains its eyes.
    meshes.append(bpy.data.objects['Eyes_Overlay'])
assert meshes, 'No visible skinned meshes'

# Map the first joint of each authored limb segment; combine split/twist weights
# onto the same rigid segment. Keep facial and accessory deformation joints.
mapping = {}
def map_bone(old, new):
    if old in source.data.bones: mapping[old] = new

if kind == 'spider-man-bnd':
    for old,new in [('DEF-spine','Hips'),('DEF-spine.001','Spine'),('DEF-spine.002','Spine1'),('DEF-spine.003','Spine2'),('DEF-spine.004','Spine2'),('DEF-spine.005','Neck'),('DEF-spine.006','Head'),('DEF-spine.007','Head')]:map_bone(old,new)
elif kind == 'samus':
    for old, new in [('DEF-spine','Hips'), ('DEF-spine.001','Spine'), ('DEF-spine.002','Spine1'), ('DEF-spine.003','Spine2'), ('DEF-spine.004','Neck'), ('DEF-spine.005','Neck'), ('DEF-spine.006','Head')]: map_bone(old,new)
elif kind == 'mario':
    for old, new in [('DEF.pelvis','Hips'), ('DEF.spine.01','Spine'), ('DEF.spine.02','Spine1'), ('DEF.spine.03','Spine2'), ('DEF.chest','Spine2'), ('DEF.neck','Neck'), ('DEF.head.01','Head'), ('DEF.head.02','Head')]: map_bone(old,new)
else:
    for old, new in [('DEF-Spine1','Spine'), ('DEF-Spine2','Spine1'), ('DEF-Spine3','Spine2'), ('DEF-Neck','Neck'), ('DEF-Head','Head')]: map_bone(old,new)

for suffix, side in [('L','Left'), ('R','Right')]:
    if kind in {'samus','spider-man-bnd'}:
        pairs = [('shoulder','Shoulder'),('upper_arm','Arm'),('upper_arm.' + suffix + '.001', 'Arm'),('forearm','ForeArm'),('forearm.' + suffix + '.001','ForeArm'),('hand','Hand'),('thigh','UpLeg'),('thigh.'+suffix+'.001','UpLeg'),('shin','Leg'),('shin.'+suffix+'.001','Leg'),('foot','Foot'),('toe','ToeBase')]
        for old,new in pairs: map_bone('DEF-'+(old if '.001' in old else old+'.'+suffix),side+new)
        for finger in ['Thumb','Index','Middle','Ring','Pinky']:
            for n in range(1,4): map_bone(f'DEF-{"thumb" if finger=="Thumb" else "f_"+finger.lower()}.0{n}.{suffix}',f'{side}Hand{finger}{n}')
    elif kind == 'mario':
        for old,new in [('clavicle','Shoulder'),('upper_arm.01','Arm'),('upper_arm.02','Arm'),('lower_arm.01','ForeArm'),('lower_arm.02','ForeArm'),('hand','Hand'),('thigh.01','UpLeg'),('thigh.02','UpLeg'),('shin.01','Leg'),('shin.02','Leg'),('foot','Foot'),('toes','ToeBase')]: map_bone(f'DEF.{old}.{suffix}',side+new)
        for finger in ['Thumb','Index','Middle','Ring','Pinky']:
            for n in range(1,4): map_bone(f'DEF.finger_{finger.lower()}.0{n if finger=="Thumb" else n-1}.{suffix}',f'{side}Hand{finger}{n}')
    else:
        for old,new in [('Shoulder','Shoulder'),('UpperArm_1','Arm'),('UpperArm_2','Arm'),('Forearm_1','ForeArm'),('Forearm_2','ForeArm'),('Wrist','Hand'),('Hand','Hand'),('Thigh_1','UpLeg'),('Thigh_2','UpLeg'),('Knee_1','Leg'),('Knee_2','Leg'),('Foot','Foot'),('Toes','ToeBase')]: map_bone(f'DEF-{old}.{suffix}',side+new)
        for finger in ['Thumb','Index','Middle','Ring','Pinky']:
            for n in range(1,4): map_bone(f'DEF-Finger_{finger}{n}.{suffix}',f'{side}Hand{finger}{n}')
if kind == 'samus':
    map_bone('DEF-Gun','RightForeArm'); map_bone('DEF-Gun.001','RightForeArm')

parents = {'Spine':'Hips','Spine1':'Spine','Spine2':'Spine1','Neck':'Spine2','Head':'Neck'}
for side in ['Left','Right']:
    for name,parent in [('Shoulder','Spine2'),('Arm',side+'Shoulder'),('ForeArm',side+'Arm'),('Hand',side+'ForeArm'),('UpLeg','Hips'),('Leg',side+'UpLeg'),('Foot',side+'Leg'),('ToeBase',side+'Foot')]: parents[side+name]=parent
    for finger in ['Thumb','Index','Middle','Ring','Pinky']:
        for n in range(1,4): parents[f'{side}Hand{finger}{n}']=side+'Hand' if n==1 else f'{side}Hand{finger}{n-1}'

# Bake the authored neutral shape including subdivision, lattices and geometry
# nodes while its source rig is still available. Baked meshes keep skin groups.
for obj in meshes:
    for mod in obj.modifiers:
        if mod.type == 'SUBSURF': mod.levels = min(2, mod.render_levels); mod.show_viewport = True
        if kind == 'hornet' and mod.type == 'NODES':
            mod.show_viewport = mod.show_render and 'Outline' not in mod.name
bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()
baked = {}
for obj in meshes:
    baked[obj.name] = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph), preserve_all_data_layers=True, depsgraph=depsgraph)
    print('BAKED',obj.name,len(baked[obj.name].vertices),flush=True)
for obj in meshes:
    obj.data = baked[obj.name]
    for mod in list(obj.modifiers): obj.modifiers.remove(mod)
    if kind == 'hornet' and obj.name == 'Eyes_Overlay':
        obj.vertex_groups.clear()
        group = obj.vertex_groups.new(name='DEF-Head')
        group.add(list(range(len(obj.data.vertices))), 1, 'REPLACE')
        obj.data.materials.clear()
        obj.data.materials.append(bpy.data.materials['black'])

# Surface-deformed accessories have no authored skin weights. Sample the dense
# neutral suit's weight field in world space and retain normalized influences.
transfer_report=[]
if kind=='spider-man-bnd':
    from mathutils.kdtree import KDTree
    suit=next(o for o in meshes if o.name=='Suit')
    tree=KDTree(len(suit.data.vertices))
    for v in suit.data.vertices:tree.insert(suit.matrix_world@v.co,v.index)
    tree.balance()
    for obj in meshes:
        if obj.name not in {'Web','Shoe'}:continue
        groups={g.name:obj.vertex_groups.get(g.name) or obj.vertex_groups.new(name=g.name) for g in suit.vertex_groups if g.name in source.data.bones}
        largest=0
        for v in obj.data.vertices:
            row=defaultdict(float);nearest=tree.find_n(obj.matrix_world@v.co,4);largest=max(largest,nearest[0][2])
            for co,index,distance in nearest:
                for g in suit.data.vertices[index].groups:
                    name=suit.vertex_groups[g.group].name
                    if name in groups:row[name]+=g.weight/max(distance,1e-5)**2
            total=sum(row.values());assert total>0
            for name,weight in row.items():groups[name].add([v.index],weight/total,'REPLACE')
        transfer_report.append({'mesh':obj.name,'vertices':len(obj.data.vertices),'maxNearestDistance':largest})

weighted = {obj.vertex_groups[group.group].name for obj in meshes for vertex in obj.data.vertices for group in vertex.groups if group.weight > 1e-7}
selected = {name for name in weighted if name in source.data.bones} | set(mapping)
data = bpy.data.armatures.new(kind+' portable skeleton')
rig = bpy.data.objects.new(kind.title(), data)
bpy.context.scene.collection.objects.link(rig)
rig.matrix_world = source.matrix_world.copy()
bpy.ops.object.select_all(action='DESELECT'); rig.select_set(True); bpy.context.view_layer.objects.active=rig
bpy.ops.object.mode_set(mode='EDIT')
created={}
for old in source.data.bones:
    if old.name not in selected: continue
    name=mapping.get(old.name,old.name)
    if name in created: continue
    bone=data.edit_bones.new(name); bone.matrix=old.matrix_local; bone.length=max(.005,old.length); created[name]=old.name
if kind == 'hornet':
    bone=data.edit_bones.new('Hips'); bone.head=source.data.bones['DEF-Spine1'].head_local; bone.tail=bone.head+Vector((0,0,.06));created['Hips']='DEF-Spine1'
if kind == 'samus':
    bone=data.edit_bones.new('RightHand'); bone.head=source.data.bones['DEF-GunTip'].head_local; bone.tail=bone.head+Vector((-.08,0,0));created['RightHand']='DEF-GunTip'

def accessory_parent(old):
    name=old.name.lower(); side='Left' if old.name.endswith('.L') else 'Right'
    if kind == 'samus':
        if 'shoulderpad' in name:return side+'Arm'
        if 'footarmor' in name:return side+'Foot'
        if 'gun' in name:return 'RightForeArm'
        if 'palm' in name:return side+'Hand'
        if 'pelvis' in name:return 'Hips'
    if kind == 'hornet':
        if 'cloak' in name:
            return old.parent.name if old.parent and old.parent.name.startswith('DEF-Cloak') else 'Spine2'
        if 'collar' in name:return 'Spine2'
        if 'shoulder_adjust' in name:return side+'Arm'
        if 'elbow' in name:return side+'ForeArm'
        if 'knee' in name:return side+'Leg'
        if name.startswith('def-thigh.'):return side+'UpLeg'
        if any(term in name for term in ['head','horn','cheek','forehead']):return 'Head'
    # Preserve the closest deformation ancestor through controller-only chains.
    ancestor=old.parent
    while ancestor:
        candidate=mapping.get(ancestor.name,ancestor.name)
        if candidate in created and candidate != mapping.get(old.name,old.name):return candidate
        if ancestor.name.startswith(('ORG-','STR-')):
            candidate=mapping.get('DEF-'+ancestor.name[4:],'DEF-'+ancestor.name[4:])
            if candidate in created and candidate != mapping.get(old.name,old.name):return candidate
        ancestor=ancestor.parent
    if kind == 'spider-man-bnd':
        if 'palm' in name:return side+'Hand'
        if 'pectoral' in name:return 'Spine2'
        if 'pelvis' in name:return 'Hips'
        if any(t in name for t in ['toe','metatarsal']):return side+'ToeBase'
        return 'Head'
    if kind == 'mario':
        if any(term in name for term in ['finger','hand']):return side+'Hand'
        if any(term in name for term in ['upper_arm','clavicle']):return side+'Arm'
        if 'lower_arm' in name:return side+'ForeArm'
        if 'thigh' in name:return side+'UpLeg'
        if 'shin' in name:return side+'Leg'
        if any(term in name for term in ['foot','toes']):return side+'Foot'
        if any(term in name for term in ['spine','chest']):return 'Spine2'
        if 'pelvis' in name:return 'Hips'
        return 'Head'
    return 'Spine2'
for name,old_name in created.items():
    if name=='Hips':continue
    parent=parents.get(name) or accessory_parent(source.data.bones[old_name])
    if parent in created and parent != name:data.edit_bones[name].parent=data.edit_bones[parent]
for side in ['Left','Right']:
    for name,end in [('Arm','ForeArm'),('ForeArm','Hand'),('UpLeg','Leg'),('Leg','Foot')]:data.edit_bones[side+name].tail=data.edit_bones[side+end].head
bpy.ops.object.mode_set(mode='OBJECT')

for obj in meshes:
    rows=[]
    for vertex in obj.data.vertices:
        row=defaultdict(float)
        for group in vertex.groups:
            old=obj.vertex_groups[group.group].name; name=mapping.get(old,old)
            if name in data.bones:row[name]+=group.weight
        rows.append(row)
    obj.vertex_groups.clear()
    groups={name:obj.vertex_groups.new(name=name) for name in {key for row in rows for key in row}}
    for index,row in enumerate(rows):
        total=sum(row.values())
        if total>1e-8:
            for name,weight in row.items():
                if weight>1e-8:groups[name].add([index],weight/total,'REPLACE')
    unweighted=sum(not row or sum(row.values())<=1e-8 for row in rows)
    assert not unweighted,f'{obj.name}: {unweighted} unweighted evaluated vertices'
    world=obj.matrix_world.copy()
    local=rig.matrix_world.inverted()@world
    obj.data.transform(local)
    if local.determinant()<0:obj.data.flip_normals()
    obj.parent=rig;obj.parent_type='OBJECT';obj.parent_bone='';obj.matrix_world=rig.matrix_world.copy()
    obj.animation_data_clear();obj.hide_set(False);obj.hide_viewport=False;obj.hide_render=False;obj.hide_select=False
    if obj.name not in bpy.context.scene.collection.objects:bpy.context.scene.collection.objects.link(obj)
    mod=obj.modifiers.new('Portable skin','ARMATURE');mod.object=rig;mod.use_deform_preserve_volume=False

for obj in list(bpy.data.objects):
    if obj!=rig and obj not in meshes:bpy.data.objects.remove(obj,do_unlink=True)
for collection in bpy.data.collections:collection.hide_viewport=False;collection.hide_render=False
bpy.context.view_layer.update()
def aim(name,direction):
    bone=rig.pose.bones[name];delta=(bone.tail-bone.head).normalized().rotation_difference(Vector(direction).normalized())
    matrix=delta.to_matrix().to_4x4()@bone.matrix;matrix.translation=bone.matrix.translation;bone.matrix=matrix;bpy.context.view_layer.update()
for side,sign in [('Left',1),('Right',-1)]:
    for part in ['Arm','ForeArm']:aim(side+part,(sign,0,0))
    if side+'HandMiddle1' in rig.pose.bones:
        hand=rig.pose.bones[side+'Hand'];palm=rig.pose.bones[side+'HandMiddle1'].head-hand.head
        across=rig.pose.bones[side+'HandIndex1'].head-rig.pose.bones[side+'HandPinky1'].head
        arm=hand.head-rig.pose.bones[side+'ForeArm'].head;up=rig.pose.bones['Head'].head-rig.pose.bones['Hips'].head;forward=arm.cross(up)*sign
        def basis(long,wide):
            x=long.normalized();y=(wide-x*wide.dot(x)).normalized();return Matrix((x,y,x.cross(y))).transposed()
        delta=basis(arm,forward)@basis(palm,across).transposed();matrix=delta.to_4x4()@hand.matrix;matrix.translation=hand.matrix.translation;hand.matrix=matrix;bpy.context.view_layer.update()
depsgraph=bpy.context.evaluated_depsgraph_get()
for obj in meshes:obj.data=bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph),preserve_all_data_layers=True,depsgraph=depsgraph)
bpy.context.view_layer.objects.active=rig
bpy.ops.object.mode_set(mode='POSE');bpy.ops.pose.armature_apply(selected=False);bpy.ops.object.mode_set(mode='OBJECT')

image_cache={}
def load_image(path,noncolor=False):
    key=(str(path),noncolor)
    if key not in image_cache:
        image=bpy.data.images.load(str(path),check_existing=False)
        image.colorspace_settings.name='Non-Color' if noncolor else 'sRGB'
        if kind in {'mario','spider-man-bnd'} and noncolor:
            size=2048 if 'Normal' in str(path) else 1024
            if max(image.size)>size:image.scale(size,size)
        image.pack();image_cache[key]=image
    return image_cache[key]
def material(name,color=(.5,.5,.5,1),rough=.55,metal=0):
    mat=bpy.data.materials.new(name);mat.use_nodes=True;mat['afterglow_pbr']=True;mat.diffuse_color=color
    shader=mat.node_tree.nodes.get('Principled BSDF');shader.inputs['Base Color'].default_value=color;shader.inputs['Roughness'].default_value=rough;shader.inputs['Metallic'].default_value=metal
    mat.use_backface_culling=False
    return mat,shader
def texture(mat,shader,slot,path,noncolor=False,normal=False):
    node=mat.node_tree.nodes.new('ShaderNodeTexImage');node.image=load_image(path,noncolor)
    if normal:
        convert=mat.node_tree.nodes.new('ShaderNodeNormalMap');mat.node_tree.links.new(node.outputs['Color'],convert.inputs['Color']);mat.node_tree.links.new(convert.outputs['Normal'],shader.inputs[slot])
    else:mat.node_tree.links.new(node.outputs['Color'],shader.inputs[slot])
    return node
if kind=='samus':
    mat,shader=material('Samus · 4K armor',rough=.38,metal=.5);folder=source_path.parent/'Textures'
    texture(mat,shader,'Base Color',folder/'samus_albedo.png')
    texture(mat,shader,'Normal',folder/'samus_nrm.png',True,True)
    texture(mat,shader,'Emission Color',folder/'samus_E.png');shader.inputs['Emission Strength'].default_value=.8
    node=mat.node_tree.nodes.new('ShaderNodeTexImage');node.image=load_image(folder/'samus_PRM.png',True)
    split=mat.node_tree.nodes.new('ShaderNodeSeparateColor');mat.node_tree.links.new(node.outputs['Color'],split.inputs['Color']);mat.node_tree.links.new(split.outputs['Green'],shader.inputs['Roughness']);mat.node_tree.links.new(split.outputs['Blue'],shader.inputs['Metallic'])
    for obj in meshes:obj.data.materials.clear();obj.data.materials.append(mat)
elif kind=='spider-man-bnd':
    folder=source_path.parent/'Textures';cache={}
    for obj in meshes:
        old_materials=list(obj.data.materials);uv=obj.data.uv_layers.active
        assert uv is not None,obj.name
        new_materials=[];indices={};polygon_indices=[]
        for poly in obj.data.polygons:
            old=old_materials[poly.material_index];prefix='Suit' if old.name in {'Red','Blue'} else 'Acc'
            center=sum((uv.data[i].uv for i in poly.loop_indices),Vector((0,0)))/len(poly.loop_indices)
            tx=max(0,min(9,math.floor(center.x)));ty=max(0,math.floor(center.y));tile=1001+tx+10*ty
            for i in poly.loop_indices:uv.data[i].uv-=Vector((tx,ty))
            key=(prefix,tile)
            if key not in cache:
                mat,shader=material(f'Spider-Man · {prefix} · {tile}')
                for slot,channel,noncolor,normal in [('Base Color','BaseColor',False,False),('Normal','Normal',True,True),('Roughness','Roughness',True,False),('Metallic','Metallic',True,False)]:
                    path=folder/f'{prefix}_{channel}.{tile}.png';assert path.exists(),path
                    texture(mat,shader,slot,path,noncolor,normal)
                if prefix=='Acc':
                    texture(mat,shader,'Alpha',folder/f'Acc_Alpha.{tile}.png',True)
                    mat.surface_render_method='DITHERED'
                cache[key]=mat
            if key not in indices:indices[key]=len(new_materials);new_materials.append(cache[key])
            polygon_indices.append(indices[key])
        obj.data.materials.clear()
        for mat in new_materials:obj.data.materials.append(mat)
        for poly,index in zip(obj.data.polygons,polygon_indices):poly.material_index=index
elif kind=='mario':
    folder=source_path.parent/'textures';cache={}
    for obj in meshes:
        old_materials=list(obj.data.materials);uv=obj.data.uv_layers.active;new_materials=[];indices={};polygon_indices=[]
        for poly in obj.data.polygons:
            old=old_materials[poly.material_index];name=old.name if old else ''
            tiled='Suit' in name and 'litera_L' not in name
            tile=1001
            if tiled and uv:
                center=sum((uv.data[i].uv for i in poly.loop_indices),Vector((0,0)))/len(poly.loop_indices)
                tx=max(0,min(9,math.floor(center.x)));ty=max(0,math.floor(center.y));tile=1001+tx+10*ty
                for i in poly.loop_indices:uv.data[i].uv-=Vector((tx,ty))
            key=(name,tile)
            if key not in cache:
                mat,shader=material(f'Mario · {name} · {tile}')
                if 'Cornea' in name:
                    shader.inputs['Base Color'].default_value=(1,1,1,1);shader.inputs['Alpha'].default_value=.035;shader.inputs['Roughness'].default_value=.08;mat['afterglow_surface']='eye-shell';mat.surface_render_method='DITHERED'
                elif 'EyeLeft' in name:
                    texture(mat,shader,'Base Color',folder/'mario_irisDif.tif');shader.inputs['Roughness'].default_value=.25
                elif 'Lashes' in name:shader.inputs['Base Color'].default_value=(.01,.006,.004,1)
                elif 'Skin' in name or tiled:
                    texture(mat,shader,'Base Color',folder/f'Mario_regular_BaseColor.{tile}.tif')
                    texture(mat,shader,'Normal',folder/f'Mario_regular_Normal.{tile}.tif',True,True)
                    texture(mat,shader,'Roughness',folder/f'Mario_regular_Roughness.{tile}.tif',True)
                    if tiled:texture(mat,shader,'Metallic',folder/f'Mario_regular_Metalness.{tile}.tif',True)
                else:
                    oldshader=next((n for n in old.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None) if old and old.use_nodes else None
                    shader.inputs['Base Color'].default_value=oldshader.inputs['Base Color'].default_value if oldshader else (1,1,1,1)
                cache[key]=mat
            if key not in indices:indices[key]=len(new_materials);new_materials.append(cache[key])
            polygon_indices.append(indices[key])
        obj.data.materials.clear()
        for mat in new_materials:obj.data.materials.append(mat)
        for poly,index in zip(obj.data.polygons,polygon_indices):poly.material_index=index
else:
    colors={'Head':(.88,.9,.91,1),'Cloak':(.42,.016,.035,1),'Body':(.009,.011,.018,1),'Segment':(.012,.014,.022,1),'black':(.002,.003,.006,1),'Outline':(.002,.003,.006,1),'Cutter Overlay':(.002,.003,.006,1)}
    cache={}
    for obj in meshes:
        for i,old in enumerate(list(obj.data.materials)):
            name=old.name if old else 'Body'
            if name not in cache:
                mat,shader=material('Hornet · '+name,colors.get(name,(.01,.01,.01,1)),rough=.75 if name=='Cloak' else .42)
                cache[name]=mat
            obj.data.materials[i]=cache[name]

# Export only the resolved deformation rig and its weighted visible meshes.
bpy.ops.object.select_all(action='DESELECT');rig.select_set(True)
for obj in meshes:obj.select_set(True)
bpy.context.view_layer.objects.active=rig
report={'character':kind,'source':source_path.name,'meshes':len(meshes),'bones':len(data.bones),'mappedJoints':sorted(set(mapping.values())),'vertices':sum(len(o.data.vertices) for o in meshes),'images':len(image_cache),'embeddedScriptsExecuted':False,'transferredWeights':transfer_report,'runtimeLimitations':['Source control widgets and Blender-only procedural controls are retained in the original file, not the GLB.']}
blend=ROOT/f'assets/reference/franchise-rigs/{kind}/{kind}-portable.blend'
bpy.ops.wm.save_as_mainfile(filepath=str(blend))
out=ROOT/f'assets/public/models/{kind}.glb'
bpy.ops.export_scene.gltf(filepath=str(out),export_format='GLB',use_selection=True,export_animations=False,export_extras=True,export_apply=False,export_image_format='AUTO',export_def_bones=False)
report['bytes']=out.stat().st_size
(ROOT/f'artifacts/rigs/{kind}-preparation.json').write_text(json.dumps(report,indent=2))
print('PREPARED',json.dumps(report),flush=True)
