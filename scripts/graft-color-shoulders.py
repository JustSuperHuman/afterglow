"""Graft reviewed Tripo anatomy into the original skinned Color characters.

Reads only intermediate/source files. Writes versioned candidates for inspection.
The original face, hands, lower body, accessories, morphs and skeleton survive.
"""
import argparse
import bmesh
import bpy
import json
import math
import numpy as np
import sys
from pathlib import Path
from mathutils import Vector, Matrix, Quaternion
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform
from mathutils.kdtree import KDTree

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/color-reconstruction'
parser=argparse.ArgumentParser();parser.add_argument('character');parser.add_argument('--sculpt',action='store_true');parser.add_argument('--resume',action='store_true');args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
character=args.character
folder=OUT/character
bpy.ops.wm.open_mainfile(filepath=str(folder/('donor-prepared.blend' if args.resume else ('aligned-sculpt.blend' if args.sculpt else 'aligned.blend'))),load_ui=False,use_scripts=False)
scene=bpy.context.scene
rig=next(o for o in scene.objects if o.type=='ARMATURE')
body=bpy.data.objects['Body']
donor=bpy.data.objects['Tripo shoulder donor']
if character=='ms-color' and not args.resume:
    # Her separate head includes the lower neck. Join its unchanged geometry
    # and morphs before cutting, so the seam crosses one neck skin contour.
    bpy.ops.object.select_all(action='DESELECT')
    body.select_set(True);bpy.data.objects['Head'].select_set(True)
    bpy.context.view_layer.objects.active=body;bpy.ops.object.join()
original_objects=[o for o in scene.objects if o.type=='MESH' and o!=donor and o.name!='Icosphere']
for o in original_objects:o.hide_render=False;o.hide_set(False)
for o in scene.objects:
    if o.name=='Icosphere':o.hide_render=True
rig.hide_set(False);rig.hide_render=False;rig.data.pose_position='POSE';rig.animation_data_clear()
heads={b.name:rig.matrix_world@b.head_local for b in rig.data.bones}
report={'character':character,'donor':str(folder/('tripo-sculpt.glb' if args.sculpt else 'tripo-donor.fbx')),'originalFaceHandsFeetRetained':True}

# Align the donor's arm depth with the existing skeleton. Voxel union removes
# internal clothing walls and produces one continuous shoulder/torso surface.
if args.resume:
    report=json.loads((folder/'donor-prepared.json').read_text())
    weight_rig=bpy.data.objects['Donor weight solve']
else:
    p=np.array([v.co[:] for v in donor.data.vertices]);sel=(abs(p[:,0])>.33)&(abs(p[:,0])<.55)
    shift=float(np.mean([heads[s+'Arm'].y for s in ['Left','Right']])-np.median(p[sel,1]))
    p[:,1]+=shift;donor.data.vertices.foreach_set('co',p.ravel());donor.data.update()
    bpy.ops.object.select_all(action='DESELECT');donor.select_set(True);bpy.context.view_layer.objects.active=donor
    donor.data.remesh_voxel_size=.003
    donor.data.use_remesh_preserve_volume=True
    bpy.ops.object.voxel_remesh()
    smooth=donor.modifiers.new('Clean donor surface','SMOOTH');smooth.factor=.5;smooth.iterations=12
    bpy.ops.object.modifier_apply(modifier=smooth.name)
    clean=bmesh.new();clean.from_mesh(donor.data);unseen=set(clean.verts);components=[]
    while unseen:
        todo=[unseen.pop()];component=[]
        while todo:
            vertex=todo.pop();component.append(vertex)
            for edge in vertex.link_edges:
                other=edge.other_vert(vertex)
                if other in unseen:unseen.remove(other);todo.append(other)
        components.append(component)
    components.sort(key=len,reverse=True)
    report['donorComponents']=[len(c) for c in components]
    if len(components)>1:
        bmesh.ops.delete(clean,geom=[v for c in components[1:] for v in c],context='VERTS')
    clean.to_mesh(donor.data);clean.free();donor.data.update()
    if max(v.co.x for v in donor.data.vertices)<.7 or min(v.co.x for v in donor.data.vertices)>-.7:
        raise RuntimeError('Main donor surface does not contain both complete arms')
    report['donorUnionVertices']=len(donor.data.vertices)

    # Temporary correctly sized bones are used ONLY for heat diffusion. glTF bone
    # display tails are not anatomical lengths; the dance rig itself stays intact.
    data=bpy.data.armatures.new('Donor weight solve');weight_rig=bpy.data.objects.new('Donor weight solve',data)
    scene.collection.objects.link(weight_rig);bpy.context.view_layer.objects.active=weight_rig
    bpy.ops.object.mode_set(mode='EDIT')
    links={'Hips':'Spine','Spine':'Spine1','Spine1':'Spine2','Spine2':'Neck','Neck':'Head'}
    parents={'Spine':'Hips','Spine1':'Spine','Spine2':'Spine1','Neck':'Spine2','Head':'Neck'}
    for side in ['Left','Right']:
        for a,b in [('Shoulder','Arm'),('Arm','ForeArm'),('ForeArm','Hand'),('UpLeg','Leg'),('Leg','Foot'),('Foot','ToeBase')]:links[side+a]=side+b
        for name,parent in [('Shoulder','Spine2'),('Arm',side+'Shoulder'),('ForeArm',side+'Arm'),('Hand',side+'ForeArm'),('UpLeg','Hips'),('Leg',side+'UpLeg'),('Foot',side+'Leg'),('ToeBase',side+'Foot')]:parents[side+name]=parent
    for name in set(links)|set(links.values()):
        bone=data.edit_bones.new(name);bone.head=heads[name]
        bone.tail=heads[links[name]] if name in links else heads[name]+Vector((0,0,.12))
        if name.endswith('Hand'):bone.tail=bone.head+Vector((.14 if name.startswith('Left') else -.14,0,0))
        if name.endswith('ToeBase'):bone.tail=bone.head+Vector((0,-.08,0))
    for name,parent in parents.items():data.edit_bones[name].parent=data.edit_bones[parent]
    bpy.ops.object.mode_set(mode='OBJECT');bpy.ops.object.select_all(action='DESELECT')
    donor.select_set(True);weight_rig.select_set(True);bpy.context.view_layer.objects.active=weight_rig
    bpy.ops.object.parent_set(type='ARMATURE_AUTO')
    if not donor.vertex_groups:raise RuntimeError('Heat weight solve failed')
    for modifier in list(donor.modifiers):donor.modifiers.remove(modifier)
    donor.parent=None;donor.matrix_world=Matrix.Identity(4)

    bpy.ops.wm.save_as_mainfile(filepath=str(folder/'donor-prepared.blend'),compress=True)
    (folder/'donor-prepared.json').write_text(json.dumps(report,indent=2))

# Snapshot the original material surface before cutting. Each generated polygon
# gets one source material, and its corner UVs are projected onto that material.
mesh=body.data;mesh.calc_loop_triangles();matrix=body.matrix_world.copy()
points=[matrix@v.co for v in mesh.vertices]
triangles=[tuple(t.vertices) for t in mesh.loop_triangles]
uv=mesh.uv_layers.active.data
tri_uv=[tuple(uv[i].uv.copy() for i in t.loops) for t in mesh.loop_triangles]
tri_mat=[t.material_index for t in mesh.loop_triangles]
tree=BVHTree.FromPolygons(points,triangles,all_triangles=True)
by_material={}
for material in set(tri_mat):
    indices=[i for i,m in enumerate(tri_mat) if m==material]
    by_material[material]=(BVHTree.FromPolygons(points,[triangles[i] for i in indices],all_triangles=True),indices)
def surface(point, material=None):
    search,indices=(tree,None) if material is None else by_material[material]
    loc,normal,index,distance=search.find_nearest(point)
    if index is None:raise RuntimeError('Missing source surface')
    index=index if indices is None else indices[index]
    a,b,c=(points[i] for i in triangles[index]);u,v,w=tri_uv[index]
    value=barycentric_transform(loc,a,b,c,Vector((u.x,u.y,0)),Vector((v.x,v.y,0)),Vector((w.x,w.y,0)))
    return tri_mat[index],Vector((value.x,value.y)),index,loc

# The replacement covers the entire axillary attachment, not a small flap.
low=float(heads['Spine1'].z+.035)
cut=float(abs(heads['LeftForeArm'].x)+.055)
high=1.555
seams={'waist':(2,low,-1),'neck':(2,high,1),'left-arm':(0,cut,1),'right-arm':(0,-cut,-1)}
gap=.006
def clipped(obj,inside):
    bm=bmesh.new();bm.from_mesh(obj.data)
    for v in bm.verts:
        v.co=obj.matrix_world@v.co
        for layer in bm.verts.layers.shape.values():v[layer]=obj.matrix_world@v[layer]
    # glTF duplicates vertices at UV/material seams; retain corner attributes
    # while restoring the actual continuous skin surface before cutting it.
    bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=.000002)
    bounds={}
    for name,(axis,value,sign) in seams.items():
        value=value-sign*gap if inside else value
        bounds[name]=(axis,value,sign)
        co=Vector((0,0,0));co[axis]=value;normal=Vector((0,0,0));normal[axis]=1
        bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),dist=.0000001,plane_co=co,plane_no=normal)
    def in_box(p):
        return all((p[axis]-value)*sign<.0000005 for axis,value,sign in bounds.values())
    delete=[f for f in bm.faces if in_box(f.calc_center_median())!=inside]
    bmesh.ops.delete(bm,geom=delete,context='FACES')
    loose=[v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm,geom=loose,context='VERTS')
    bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=.000001)
    bmesh.ops.dissolve_degenerate(bm,edges=list(bm.edges),dist=.0000001)
    if inside:
        unseen=set(bm.verts);components=[]
        while unseen:
            todo=[unseen.pop()];component=[]
            while todo:
                v=todo.pop();component.append(v)
                for edge in v.link_edges:
                    other=edge.other_vert(v)
                    if other in unseen:unseen.remove(other);todo.append(other)
            components.append(component)
        keep=set(max(components,key=len))
        bmesh.ops.delete(bm,geom=[v for v in bm.verts if v not in keep],context='VERTS')
    return bm,bounds
old,old_bounds=clipped(body,False);new,new_bounds=clipped(donor,True)
deform=old.verts.layers.deform.verify();new_deform=new.verts.layers.deform.verify()
uv_layer=old.loops.layers.uv.active or old.loops.layers.uv.new('UVMap')
shape_layers=list(old.verts.layers.shape.values())
groups={g.index:g.name for g in donor.vertex_groups}
groupmap={g.name:g.index for g in body.vertex_groups}
for name in groups.values():
    if name not in groupmap:groupmap[name]=body.vertex_groups.new(name=name).index

def rings(bm,bounds,cap_secondary=False):
    def on_cut(vertex):return any(abs(vertex.co[axis]-value)<.000002 for axis,value,sign in bounds.values())
    edges={e for e in bm.edges if e.is_boundary and all(on_cut(v) for v in e.verts)}
    unseen={v for e in edges for v in e.verts};result={};contours=[]
    while unseen:
        todo=[unseen.pop()];vertices=[]
        while todo:
            current=todo.pop();vertices.append(current)
            for edge in current.link_edges:
                other=edge.other_vert(current)
                if edge in edges and other in unseen:unseen.remove(other);todo.append(other)
        center=sum((v.co for v in vertices),Vector())/len(vertices)
        matches=[name for name,(axis,value,sign) in bounds.items() if all(abs(v.co[axis]-value)<.000002 for v in vertices)]
        if len(matches)!=1:raise RuntimeError('Ambiguous graft contour')
        name=matches[0]
        print('GRAFT_CONTOUR',name,len(vertices),[round(x,5) for x in center],
              [[round(min(v.co[i] for v in vertices),5),round(max(v.co[i] for v in vertices),5)] for i in range(3)],flush=True)
        contours.append((name,vertices,center))
    for name,vertices,center in sorted(contours,key=lambda c:-len(c[1])):
        if name in result or len(vertices)<12:
            if not cap_secondary:raise RuntimeError(f'{name}: unexpected source boundary')
            # Tripo clothing can leave a closed, thin internal pocket where a
            # cut passes through a strap. Seal that pocket on the cut plane.
            boundary=[e for e in edges if all(v in set(vertices) for v in e.verts)]
            filled=bmesh.ops.holes_fill(bm,edges=boundary,sides=0)['faces']
            if not filled:raise RuntimeError('Unable to close internal donor pocket')
            report.setdefault('sealedDonorPockets',[]).append({'seam':name,'vertices':len(vertices)})
            continue
        # Follow actual mesh edges. Sorting a concave contour by polar angle
        # skips boundary edges and produces open seams and crossing triangles.
        axis=bounds[name][0];axes=[i for i in range(3) if i!=axis]
        for i in axes:center[i]=(min(v.co[i] for v in vertices)+max(v.co[i] for v in vertices))*.5
        adjacent={v:[e.other_vert(v) for e in v.link_edges if e in edges] for v in vertices}
        if any(len(a)!=2 for a in adjacent.values()):raise RuntimeError(f'{name}: branched seam')
        start=vertices[0];ordered=[start];previous=None;current=start
        while True:
            following=next(v for v in adjacent[current] if v!=previous)
            if following==start:break
            ordered.append(following);previous,current=current,following
            if len(ordered)>len(vertices):raise RuntimeError('Unclosed contour')
        area=sum(a.co[axes[0]]*b.co[axes[1]]-b.co[axes[0]]*a.co[axes[1]] for a,b in zip(ordered,ordered[1:]+ordered[:1]))
        if area<0:ordered.reverse()
        start=min(range(len(ordered)),key=lambda i:abs(math.atan2(ordered[i].co[axes[1]]-center[axes[1]],ordered[i].co[axes[0]]-center[axes[0]])))
        ordered=ordered[start:]+ordered[:start]
        lengths=[(b.co-a.co).length for a,b in zip(ordered,ordered[1:]+ordered[:1])]
        parameters=(np.cumsum([0]+lengths[:-1])/sum(lengths)*2*math.pi).tolist()
        result[name]=(ordered,center,axes,parameters)
    if set(result)!=set(seams):raise RuntimeError(f'Missing graft contours: {list(result)}')
    return result

old_rings=rings(old,old_bounds)
new_rings=rings(new,new_bounds,True)
# Project each boundary onto its nearest original contour. Correspondence by
# world position preserves the chest/lat landmarks through different topology.
for name in old_rings:
    original,oc,axes,oa=old_rings[name];generated,nc,_,na=new_rings[name]
    axis,value,sign=new_bounds[name];width=.065
    boundary_points=[v.co.copy() for v in generated]
    nearest_boundary=KDTree(len(boundary_points))
    for i,point in enumerate(boundary_points):nearest_boundary.insert(point,i)
    nearest_boundary.balance()
    source_boundary=KDTree(len(original))
    for i,v in enumerate(original):source_boundary.insert(v.co,i)
    source_boundary.balance();offsets=[]
    for point in boundary_points:
        _,k,_=source_boundary.find(point);candidates=[]
        for a,b in [(original[k-1].co,original[k].co),(original[k].co,original[(k+1)%len(original)].co)]:
            delta=b-a;t=max(0,min(1,(point-a).dot(delta)/max(delta.length_squared,1e-12)))
            candidates.append(a+delta*t)
        target=min(candidates,key=lambda v:(v-point).length_squared);offset=target-point
        active_axis=axis
        offset[active_axis]=0;offsets.append(offset)
    for vertex in new.verts:
        _,k,distance=nearest_boundary.find(vertex.co)
        if distance<width:
            neighbors=nearest_boundary.find_n(vertex.co,6)
            weighted=[(offsets[i],1/max(d,.000001)**2) for _,i,d in neighbors]
            offset=sum((p*w for p,w in weighted),Vector())/sum(w for _,w in weighted)
            factor=(1-distance/width)**2*(1+2*distance/width)
            vertex.co+=offset*factor

mapping={};donor_vertices=[];fallback_weights=0
def anatomical_weights(point):
    def smooth(a,b,x):
        t=max(0,min(1,(x-a)/(b-a)));return t*t*(3-2*t)
    x=abs(point.x);side='Left' if point.x>0 else 'Right';az=heads[side+'Arm'].z
    arm=smooth(.115,.285,x);fore=smooth(abs(heads[side+'ForeArm'].x)-.045,abs(heads[side+'ForeArm'].x)+.055,x)
    neck=smooth(heads['Neck'].z-.03,heads['Neck'].z+.055,point.z)*(1-smooth(.06,.14,x))
    clav=.35*smooth(.06,.18,x)*(1-arm)*smooth(az-.06,az+.025,point.z)
    spine=smooth(heads['Spine1'].z,heads['Spine2'].z,point.z)
    raw={side+'Arm':arm*(1-fore),side+'ForeArm':arm*fore,side+'Shoulder':clav,
         'Neck':neck*(1-arm-clav),'Spine2':(1-arm-clav)*(1-neck)*spine,'Spine1':(1-arm-clav)*(1-neck)*(1-spine)}
    return {groupmap[n]:w for n,w in raw.items() if w>.00001}
for vertex in new.verts:
    v=old.verts.new(vertex.co);mapping[vertex]=v;donor_vertices.append(v)
    for layer in shape_layers:v[layer]=v.co
    weights={groupmap[groups[i]]:w for i,w in vertex[new_deform].items() if w>.00001}
    if sum(weights.values())<.01:
        weights=anatomical_weights(vertex.co);fallback_weights+=1
    # The outer collars inherit the exact existing skinning to keep joins closed
    # through elbow, spine and neck motion, then fade to the heat solution.
    distances=[abs(v.co[axis]-value) for axis,value,sign in new_bounds.values()]
    edge=min(distances);blend=max(0,1-edge/.04)
    if blend:
        _,_,index,point=surface(v.co)
        nearest=min(triangles[index],key=lambda i:(points[i]-point).length_squared)
        source={g.group:g.weight for g in mesh.vertices[nearest].groups}
        weights={i:(1-blend)*weights.get(i,0)+blend*source.get(i,0) for i in set(weights)|set(source)}
    weights=sorted(weights.items(),key=lambda i:-i[1])[:4];total=sum(w for _,w in weights)
    if total<.01:raise RuntimeError('Unweighted donor skin')
    for i,w in weights:v[deform][i]=w/total
for face in new.faces:
    f=old.faces.new([mapping[v] for v in face.verts]);f.smooth=True
    material,_,_,_=surface(f.calc_center_median());f.material_index=material
    for loop in f.loops:loop[uv_layer].uv=surface(loop.vert.co,material)[1]

# Zipper triangulation joins different boundary densities without holes or caps.
bridges=[]
for name in old_rings:
    a,center,axes,aa=old_rings[name];b=[mapping[v] for v in new_rings[name][0]]
    ap=np.array([v.co[:] for v in a]);bp=np.array([v.co[:] for v in b]);distance=((ap[:,None]-bp[None,:])**2).sum(2)
    ai,bi=np.unravel_index(np.argmin(distance),distance.shape)
    a=a[ai:]+a[:ai];b=b[bi:]+b[:bi]
    ap=np.array([v.co[:] for v in a]+[a[0].co[:]]);bp=np.array([v.co[:] for v in b]+[b[0].co[:]])
    distance=((ap[:,None]-bp[None,:])**2).sum(2)
    costs=np.full(distance.shape,np.inf);steps=np.zeros(distance.shape,dtype=np.uint8);costs[0,0]=0
    for i in range(len(a)+1):
        for j in range(len(b)+1):
            if i==0 and j==0:continue
            left=costs[i-1,j] if i else np.inf;down=costs[i,j-1] if j else np.inf
            if left<down:costs[i,j]=left+distance[i,j];steps[i,j]=1
            else:costs[i,j]=down+distance[i,j];steps[i,j]=2
    i,j=len(a),len(b);path=[]
    while i or j:
        if steps[i,j]==1:path.append([a[(i-1)%len(a)],a[i%len(a)],b[j%len(b)]]);i-=1
        else:path.append([a[i%len(a)],b[j%len(b)],b[(j-1)%len(b)]]);j-=1
    created=0
    for verts in reversed(path):
        f=old.faces.new(verts);f.smooth=True;material,_,_,_=surface(f.calc_center_median());f.material_index=material
        for loop in f.loops:loop[uv_layer].uv=surface(loop.vert.co,material)[1]
        created+=1
    bridges.append({'seam':name,'originalVertices':len(a),'donorVertices':len(b),'triangles':created})
for face in old.faces:face.smooth=True
bmesh.ops.recalc_face_normals(old,faces=list(old.faces));old.verts.index_update()
shapes={layer.name:np.array([v[layer][:] for v in old.verts],dtype=np.float32) for layer in shape_layers}
group_names=[g.name for g in body.vertex_groups]
grafted=bpy.data.meshes.new('Tripo grafted shoulder surface');old.to_mesh(grafted)
materials=list(mesh.materials)
for mat in materials:grafted.materials.append(mat)
body.shape_key_clear();body.data=grafted
for name in group_names:body.vertex_groups.new(name=name)
body.parent=rig;body.matrix_parent_inverse=rig.matrix_world.inverted();body.matrix_world=Matrix.Identity(4)
if shapes:
    base=body.shape_key_add(name='Basis',from_mix=False)
    for name,positions in shapes.items():
        if name.lower()=='basis':continue
        key=body.shape_key_add(name=name,from_mix=False);key.data.foreach_set('co',positions.ravel());key.value=0
body['afterglow_shoulder_source']='JustImagine T-pose -> Tripo 3.1 sculpt -> continuous torso graft'
body['afterglow_reconstruction']='color-shoulders-v1'
report.update(replacementVertices=len(donor_vertices),fallbackWeightVertices=fallback_weights,finalBodyVertices=len(grafted.vertices),seams=bridges,morphs=list(shapes),
              openSeamEdges=sum(1 for e in old.edges if e.is_boundary and any(abs(v.co[axis]-value)<.000002 for axis,value,sign in old_bounds.values() for v in e.verts)))
if report['openSeamEdges']:raise RuntimeError(f"Open graft seam: {report['openSeamEdges']}")
old.free();new.free()
bpy.data.objects.remove(weight_rig,do_unlink=True);bpy.data.objects.remove(donor,do_unlink=True)
for o in scene.objects:
    if o.type=='LIGHT':o.hide_render=True

# Geometric pose review uses the actual exported rig matrices, not display tails.
scene.render.engine='BLENDER_WORKBENCH';scene.display.shading.light='STUDIO';scene.display.shading.color_type='SINGLE'
scene.display.shading.single_color=(.58,.61,.66);scene.display.shading.show_cavity=True
scene.render.resolution_x=1300;scene.render.resolution_y=1000;scene.render.resolution_percentage=100
camera=scene.camera;camera.data.ortho_scale=1.48;target=Vector((0,0,1.34 if character=='mr-color' else 1.3))
for label,angle in [('tpose',0),('lowered',-65),('raised',60),('overhead',85)]:
    for b in rig.pose.bones:b.matrix_basis.identity()
    bpy.context.view_layer.update()
    for side,sign in [('Left',1),('Right',-1)]:
        b=rig.pose.bones[side+'Arm'];world=rig.matrix_world@b.matrix
        rotation=Matrix.Rotation(math.radians(angle)*(-sign),4,'Y');offset=world.translation.copy()
        world=rotation@world;world.translation=offset;b.matrix=rig.matrix_world.inverted()@world
        bpy.context.view_layer.update()
    for view,offset in [('front',(0,-5,.04)),('oblique',(3,-5,.15)),('back',(0,5,.04))]:
        camera.location=target+Vector(offset);camera.rotation_euler=(target-camera.location).to_track_quat('-Z','Y').to_euler()
        scene.render.filepath=str(folder/f'graft-{label}-{view}.png');bpy.ops.render.render(write_still=True)
for b in rig.pose.bones:b.matrix_basis.identity()
bpy.context.view_layer.update();bpy.ops.object.select_all(action='DESELECT')
rig.select_set(True)
for obj in original_objects:obj.select_set(True)
bpy.context.view_layer.objects.active=rig
models=OUT/'models';models.mkdir(exist_ok=True)
bpy.ops.export_scene.gltf(filepath=str(models/f'{character}.glb'),export_format='GLB',use_selection=True,
    export_animations=False,export_skins=True,export_extras=True,export_def_bones=False,export_apply=False,
    export_morph=True,export_morph_normal=True,export_morph_tangent=False,export_yup=True,export_image_format='AUTO')
bpy.ops.wm.save_as_mainfile(filepath=str(folder/'grafted.blend'),compress=True)
(folder/'graft-report.json').write_text(json.dumps(report,indent=2))
print('GRAFT_READY',json.dumps(report),flush=True)
