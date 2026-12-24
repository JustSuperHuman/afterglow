"""Merge raised-arm anatomy through continuous surface fitting and pose correctives.

Existing UVs, topology, facial shapes, hands, lower body and accessories survive.
The donor supplies measured arm cross sections and the raised shoulder surface.
No open cuts or nearest-point weight transfer are used for the new arm skinning.
"""
import argparse
import bpy
import hashlib
import json
import math
import numpy as np
import sys
from pathlib import Path
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/color-arms-up-v2"
parser = argparse.ArgumentParser()
parser.add_argument("character")
parser.add_argument("--output-root",type=Path)
parser.add_argument("--preserve-original-surface",action="store_true")
parser.add_argument("--no-render",action="store_true")
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
if args.output_root:
    OUT=args.output_root
folder = OUT / args.character
alignment = json.loads((folder / "alignment.json").read_text())
bpy.ops.wm.open_mainfile(filepath=str(folder / "aligned.blend"), load_ui=False, use_scripts=False)
scene = bpy.context.scene
rig = next(o for o in scene.objects if o.type == "ARMATURE")
body = bpy.data.objects["Body"]
mesh = body.data
source_uv=np.array([loop.uv[:] for loop in mesh.uv_layers.active.data],dtype=np.float32)
source_materials=np.array([p.material_index for p in mesh.polygons],dtype=np.int32)
source_uv_hash=hashlib.sha256(source_uv.tobytes()).hexdigest()
source_material_hash=hashlib.sha256(source_materials.tobytes()).hexdigest()
donor = bpy.data.objects["Raised arm donor"]
heads = {b.name: rig.matrix_world @ b.head_local for b in rig.data.bones}
for bone in rig.pose.bones:
    bone.matrix_basis.identity()
for obj in scene.objects:
    if obj.type == "MESH" and obj.data.shape_keys:
        for key in obj.data.shape_keys.key_blocks[1:]:
            key.value = 0
bpy.context.view_layer.update()
source_objects = [o for o in scene.objects if o.type == "MESH" and o != donor and o.name != "Icosphere"]


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# Remove image-derived relief and tiny internal donor surfaces before sampling.
bpy.ops.object.select_all(action="DESELECT")
donor.select_set(True)
bpy.context.view_layer.objects.active = donor
donor.data.remesh_voxel_size = .0035
donor.data.use_remesh_preserve_volume = True
bpy.ops.object.voxel_remesh()
modifier = donor.modifiers.new("Remove embossed texture from geometry donor", "SMOOTH")
modifier.factor = .55
modifier.iterations = 18
bpy.ops.object.modifier_apply(modifier=modifier.name)
donor_points = np.array([v.co[:] for v in donor.data.vertices])
donor.data.calc_loop_triangles()
triangles = [tuple(t.vertices) for t in donor.data.loop_triangles]
donor_tree = BVHTree.FromPolygons([Vector(v) for v in donor_points], triangles, all_triangles=True)

original = np.array([body.matrix_world @ v.co for v in mesh.vertices])
points = original.copy()
vertex_materials=[set() for _ in mesh.vertices]
for polygon in mesh.polygons:
    name=mesh.materials[polygon.material_index].name.lower()
    for index in polygon.vertices:
        vertex_materials[index].add(name)
is_arm=np.array([any('mrcolor arm' in name for name in names) for names in vertex_materials])
is_body=np.array([any('mrcolor body' in name for name in names) for names in vertex_materials])
is_head=np.array([any('mrcolor head' in name for name in names) for names in vertex_materials])
surface_guard=np.ones(len(points))
if args.preserve_original_surface:
    arm_z=np.mean([heads[s+'Arm'].z for s in ['Left','Right']])
    surface_guard=np.where(is_arm,1,np.where(is_body,smooth(arm_z-.125,arm_z-.045,original[:,2]),0))
    surface_guard[is_head]=0
    # UV splits can duplicate seam vertices. Every copy gets the same deformation.
    _,source_welded=np.unique(np.round(original,6),axis=0,return_inverse=True)
    weld_guard=np.zeros(int(source_welded.max())+1)
    np.maximum.at(weld_guard,source_welded,surface_guard)
    surface_guard=weld_guard[source_welded]
    head_guard=np.zeros(len(weld_guard),dtype=bool)
    np.logical_or.at(head_guard,source_welded,is_head)
    surface_guard[head_guard[source_welded]]=0
groups = {g.name: g.index for g in body.vertex_groups}
report = {"character": args.character, "method": "raised donor cross sections + anatomical weights + shoulder pose correctives", "donor": str(folder / "tripo-arms-up.glb"), "sides": {}}
profiles = {}
longitudinal = np.linspace(0, 1, 31)
angles = np.linspace(0, 2 * math.pi, 64, endpoint=False)

for side, sign in [("Left", 1), ("Right", -1)]:
    arm = np.array(heads[side + "Arm"])
    elbow = np.array(heads[side + "ForeArm"])
    length = np.linalg.norm(elbow - arm)
    axis = np.array(alignment["axes"][side]["axis"])
    anchor = np.array(alignment["axes"][side]["anchor"])
    depth = np.array([0., 1., 0.])
    depth -= axis * np.dot(axis, depth)
    depth /= np.linalg.norm(depth)
    height = np.cross(axis, depth) * sign
    # The elbow is the narrow transition after the humerus, before forearm bulk.
    sections = alignment["axes"][side]["sections"]
    elbow_x = .42 if args.character == "mr-color" else .39
    donor_length = (elbow_x - abs(anchor[0])) / abs(axis[0])
    radii = np.zeros((len(longitudinal), len(angles)))
    for row, t in enumerate(longitudinal):
        center = anchor + axis * (max(.015, t * donor_length))
        # The anatomical joint axis is not the center of the skin cross section.
        # Recenter the rays on the actual arm volume instead of treating that
        # offset as extra radius and inflating the biceps.
        for _ in range(2):
            relative=donor_points-center
            along=relative@axis
            radial_distance=np.linalg.norm(relative-along[:,None]*axis,axis=1)
            ring=relative[(np.abs(along)<.008)&(radial_distance<.145)&(donor_points[:,0]*sign>.19)]
            if len(ring)>25:
                d=ring@depth;h=ring@height
                center+=depth*(np.quantile(d,.05)+np.quantile(d,.95))*.5+height*(np.quantile(h,.05)+np.quantile(h,.95))*.5
        for column, theta in enumerate(angles):
            direction = depth * math.cos(theta) + height * math.sin(theta)
            hit, _, _, distance = donor_tree.ray_cast(Vector(center), Vector(direction), .30)
            # Large inside-body rays at the root are restricted to a shoulder cap.
            cap=(.083-.010*float(smooth(.05,.7,t))) if args.character=="mr-color" else (.068-.008*float(smooth(.05,.7,t)))
            radii[row, column] = np.clip(distance if hit is not None else cap*.8, .028, cap)
    for _ in range(5):
        radii = .5 * radii + .25 * np.roll(radii, 1, axis=1) + .25 * np.roll(radii, -1, axis=1)
    for _ in range(3):
        radii[1:-1] = radii[1:-1] * .5 + (radii[:-2] + radii[2:]) * .25
    median=np.median(radii,axis=1)[:,None]
    radii=np.clip(radii,median*.78,median*1.22)
    profiles[side] = radii

    x = original[:, 0] * sign
    t = (x - arm[0] * sign) / length
    radial = original[:, 1:3] - arm[1:3]
    theta = np.mod(np.arctan2(radial[:, 1], radial[:, 0]), 2 * math.pi)
    along = np.clip(t, 0, 1) * (len(longitudinal) - 1)
    across = theta / (2 * math.pi) * len(angles)
    a = np.floor(along).astype(int)
    b = np.minimum(a + 1, len(longitudinal) - 1)
    c = np.floor(across).astype(int) % len(angles)
    d = (c + 1) % len(angles)
    u = along - a
    v = across - np.floor(across)
    radius = ((1-u) * radii[a,c] + u * radii[b,c]) * (1-v) + ((1-u) * radii[a,d] + u * radii[b,d]) * v
    factor = smooth(.135, .285, x) * (1 - smooth(abs(elbow[0]) - .035, abs(elbow[0]) + .055, x))
    factor *= (1 - smooth(.16, .205, np.linalg.norm(radial, axis=1)))
    factor *= smooth(arm[2] - .25, arm[2] - .17, original[:, 2]) * (1 - smooth(arm[2] + .13, arm[2] + .18, original[:, 2]))
    factor *= surface_guard
    target = original.copy()
    target[:, 1] = arm[1] + radius * np.cos(theta)
    target[:, 2] = arm[2] + radius * np.sin(theta)
    points += (target - original) * factor[:, None]
    report["sides"][side] = {"profileMinRadius": float(radii.min()), "profileMaxRadius": float(radii.max()), "donorUpperArmLength": donor_length, "fittedVertices": int(np.count_nonzero(factor > .001)), "raiseDegrees": alignment["axes"][side]["angleDegrees"]}

# One continuous displacement preserves all former welds and the existing UVs.
delta = points - original
inverse_world = body.matrix_world.inverted()
if mesh.shape_keys:
    for key in mesh.shape_keys.key_blocks:
        positions = np.array([body.matrix_world @ p.co for p in key.data]) + delta
        local = np.array([inverse_world @ Vector(p) for p in positions])
        key.data.foreach_set("co", local.ravel())
else:
    local = np.array([inverse_world @ Vector(p) for p in points])
    mesh.vertices.foreach_set("co", local.ravel())
    body.shape_key_add(name="Basis", from_mix=False)
mesh.update()

# Humerus vertices follow the humerus. Only a short collar blends at the elbow;
# heat diffusion across the entire torso was assigning distant joint influences.
weight_region = np.zeros(len(points), dtype=bool)
for side, sign in [("Left", 1), ("Right", -1)]:
    arm = heads[side + "Arm"]
    elbow = heads[side + "ForeArm"]
    x = points[:, 0] * sign
    radial = np.linalg.norm(points[:, 1:3] - np.array(arm)[1:3], axis=1)
    region = (x > .12) & (x < abs(elbow.x) + .075) & (radial < .245) & (points[:,2] > arm.z - .25) & (points[:,2] < arm.z + .18)
    arm_weight = smooth(.13, .275, x)
    forearm_weight = smooth(abs(elbow.x) - .025, abs(elbow.x) + .045, x)
    for index in np.flatnonzero(region):
        index=int(index)
        vertex = mesh.vertices[index]
        fade = float(smooth(.12,.18,x[index]) * (1-smooth(abs(elbow.x)+.035,abs(elbow.x)+.075,x[index]))
            * (1-smooth(.15,.245,radial[index])) * smooth(arm.z-.25,arm.z-.17,points[index,2])
            * (1-smooth(arm.z+.10,arm.z+.18,points[index,2])))
        old = {g.group:g.weight for g in vertex.groups}
        shoulder_weight = float((1-arm_weight[index]) * .23 * smooth(arm.z-.035,arm.z+.06,points[index,2]))
        new = {groups[side+"Arm"]:float(arm_weight[index]*(1-forearm_weight[index])),
               groups[side+"ForeArm"]:float(arm_weight[index]*forearm_weight[index]),
               groups[side+"Shoulder"]:shoulder_weight,
               groups["Spine2"]:float(1-arm_weight[index])-shoulder_weight}
        combined = {g:(1-fade)*old.get(g,0)+fade*new.get(g,0) for g in set(old)|set(new)}
        combined = sorted(((g,w) for g,w in combined.items() if w>1e-7),key=lambda pair:-pair[1])[:4]
        total = sum(w for _,w in combined)
        for g in list(vertex.groups):
            body.vertex_groups[g.group].remove([index])
        for group, value in combined:
            body.vertex_groups[group].add([index],value/total,"REPLACE")
    weight_region |= region

edges = np.array([e.vertices[:] for e in mesh.edges], dtype=np.int32)
degree = np.maximum(1,np.bincount(edges.ravel(),minlength=len(points)))
_, welded = np.unique(np.round(points,6),axis=0,return_inverse=True)
weld_counts = np.bincount(welded)
skin_indices=sorted({group.group for vertex in mesh.vertices for group in vertex.groups if weight_region[vertex.index]})
skin_column={group:column for column,group in enumerate(skin_indices)}
skin=np.zeros((len(points),len(skin_indices)))
for vertex in mesh.vertices:
    for group in vertex.groups:
        if group.group in skin_column:
            skin[vertex.index,skin_column[group.group]]=group.weight
for _ in range(12):
    sums=np.zeros_like(skin)
    np.add.at(sums,edges[:,0],skin[edges[:,1]])
    np.add.at(sums,edges[:,1],skin[edges[:,0]])
    skin[weight_region]=skin[weight_region]*.65+(sums/degree[:,None])[weight_region]*.35
weld_sums=np.zeros((len(weld_counts),len(skin_indices)))
np.add.at(weld_sums,welded,skin)
skin=(weld_sums/weld_counts[:,None])[welded]
for index in np.flatnonzero(weight_region):
    index=int(index)
    vertex=mesh.vertices[index]
    selected=np.argsort(skin[index])[-4:]
    total=skin[index,selected].sum()
    for group in list(vertex.groups):
        body.vertex_groups[group.group].remove([index])
    for column in selected:
        value=float(skin[index,column]/total)
        if value>1e-7:
            body.vertex_groups[skin_indices[column]].add([index],value,'REPLACE')
world_rest = {bone.name:rig.matrix_world @ bone.matrix_local for bone in rig.data.bones}
group_names = [g.name for g in body.vertex_groups]

for side, sign in [("Left", 1), ("Right", -1)]:
    for bone in rig.pose.bones:
        bone.matrix_basis.identity()
    bpy.context.view_layer.update()
    angle = alignment["axes"][side]["angleDegrees"]
    bone = rig.pose.bones[side+"Arm"]
    world = rig.matrix_world @ bone.matrix
    position = world.translation.copy()
    world = Matrix.Rotation(-sign*math.radians(angle),4,"Y") @ world
    world.translation = position
    bone.matrix = rig.matrix_world.inverted() @ world
    bpy.context.view_layer.update()
    matrices = {name:np.array(rig.matrix_world @ rig.pose.bones[name].matrix @ world_rest[name].inverted()) for name in group_names if name in world_rest}

    # Move the donor's arm centerline to the exact existing humerus pivot.
    anchor = np.array(alignment["axes"][side]["anchor"])
    shift = np.array(heads[side+"Arm"]) - anchor
    normalized_donor = donor_points.copy()
    donor_blend = smooth(.10,.27,donor_points[:,0]*sign)
    normalized_donor += donor_blend[:,None]*shift
    target_tree = BVHTree.FromPolygons([Vector(p) for p in normalized_donor],triangles,all_triangles=True)
    arm = heads[side+"Arm"]
    x = points[:,0]*sign
    mask = smooth(.085,.16,x) * (1-smooth(.30,.375,x))
    mask *= smooth(arm.z-.24,arm.z-.16,points[:,2]) * (1-smooth(arm.z+.11,arm.z+.17,points[:,2]))
    mask *= surface_guard
    corrections = np.zeros_like(points)
    for index in np.flatnonzero(mask>.0001):
        index=int(index)
        vertex = mesh.vertices[index]
        matrix = np.zeros((4,4))
        for group in vertex.groups:
            if group_names[group.group] in matrices:
                matrix += matrices[group_names[group.group]]*group.weight
        posed = (matrix @ np.append(points[index],1))[:3]
        location, _, _, distance = target_tree.find_nearest(Vector(posed))
        if location is None:
            continue
        change = np.array(location) - posed
        magnitude = np.linalg.norm(change)
        if magnitude>.065:
            change *= .065/magnitude
        corrections[index] = np.linalg.solve(matrix[:3,:3],change)*mask[index]
    for _ in range(14):
        sums=np.zeros_like(corrections)
        np.add.at(sums,edges[:,0],corrections[edges[:,1]])
        np.add.at(sums,edges[:,1],corrections[edges[:,0]])
        corrections = (corrections*.65+(sums/degree[:,None])*.35)*(mask>0)[:,None]
    # UV/material duplicates share exactly the same position and correction.
    weld_sums=np.zeros((len(weld_counts),3))
    np.add.at(weld_sums,welded,corrections)
    corrections=(weld_sums/weld_counts[:,None])[welded]
    key=body.shape_key_add(name="ArmRaise"+side,from_mix=False)
    positions=points+corrections
    local=np.array([inverse_world @ Vector(p) for p in positions])
    key.data.foreach_set("co",local.ravel())
    key.value=0
    body["afterglow_arm_raise_degrees_"+side.lower()]=float(angle)
    report["sides"][side]["correctiveVertices"]=int(np.count_nonzero(np.linalg.norm(corrections,axis=1)>.0001))
    report["sides"][side]["maxCorrectiveDistance"]=float(np.linalg.norm(corrections,axis=1).max())

for bone in rig.pose.bones:
    bone.matrix_basis.identity()
for key in mesh.shape_keys.key_blocks[1:]:
    key.value=0
if mesh.has_custom_normals and not args.preserve_original_surface:
    mesh.normals_split_custom_set([(0,0,0)]*len(mesh.loops))
mesh.update()
body["afterglow_reconstruction"]="color-arms-up-v2"
body["afterglow_shoulder_source"]="JustImagine raised front/back/side -> Tripo 3.1 -> continuous arm fit and pose correctives"
report["reweightedVertices"]=int(weight_region.sum())
report["maximumBindDisplacement"]=float(np.linalg.norm(delta,axis=1).max())
report["morphs"]=[key.name for key in mesh.shape_keys.key_blocks]
if args.preserve_original_surface:
    current_uv=np.array([loop.uv[:] for loop in mesh.uv_layers.active.data],dtype=np.float32)
    current_materials=np.array([p.material_index for p in mesh.polygons],dtype=np.int32)
    assert np.array_equal(source_uv,current_uv),'Original UV coordinates changed'
    assert np.array_equal(source_materials,current_materials),'Original material assignments changed'
    protected=surface_guard==0
    assert np.max(np.linalg.norm(delta[protected],axis=1))<1e-9,'Protected torso/head geometry changed'
    report['originalSurface']={'uvSHA256':source_uv_hash,'materialSHA256':source_material_hash,
        'protectedVertices':int(protected.sum()),'protectedMaxDisplacement':float(np.linalg.norm(delta[protected],axis=1).max()),
        'source':'artifacts/color-reconstruction/pre-install/mr-color.glb','topologyAndUVsUnchanged':True}
for obj in source_objects:
    obj.hide_render=False
donor.hide_render=True
donor.hide_set(True)
for obj in scene.objects:
    if obj.name=="Icosphere":
        obj.hide_render=True

scene.render.resolution_x=1300
scene.render.resolution_y=1000
scene.camera.data.ortho_scale=1.65
target=Vector((0,0,1.4))
for pose, elevation, flex in [("tpose",0,0),("raised",45,0),("bent",0,90),("overhead",75,70),("lowered",-65,0)]:
    if args.no_render:
        break
    for bone in rig.pose.bones:
        bone.matrix_basis.identity()
    for key in mesh.shape_keys.key_blocks[1:]:
        key.value=0
    bpy.context.view_layer.update()
    for side,sign in [("Left",1),("Right",-1)]:
        bone=rig.pose.bones[side+"Arm"]
        world=rig.matrix_world@bone.matrix
        position=world.translation.copy()
        world=Matrix.Rotation(-sign*math.radians(elevation),4,"Y")@world
        world.translation=position
        bone.matrix=rig.matrix_world.inverted()@world
        bpy.context.view_layer.update()
        if flex:
            bone=rig.pose.bones[side+"ForeArm"]
            world=rig.matrix_world@bone.matrix
            position=world.translation.copy()
            world=Matrix.Rotation(sign*math.radians(flex),4,"Z")@world
            world.translation=position
            bone.matrix=rig.matrix_world.inverted()@world
            bpy.context.view_layer.update()
        t=float(np.clip(elevation/alignment["axes"][side]["angleDegrees"],0,1))
        mesh.shape_keys.key_blocks["ArmRaise"+side].value=t*t*(3-2*t)
    for view,offset in [("front",(0,-5,.08)),("oblique",(3,-5,.08)),("back",(0,5,.08))]:
        scene.camera.location=target+Vector(offset)
        scene.camera.rotation_euler=(target-scene.camera.location).to_track_quat("-Z","Y").to_euler()
        scene.render.filepath=str(folder/("merged-"+pose+"-"+view+".png"))
        bpy.ops.render.render(write_still=True)

for bone in rig.pose.bones:
    bone.matrix_basis.identity()
for obj in source_objects:
    if obj.data.shape_keys:
        for key in obj.data.shape_keys.key_blocks[1:]:
            key.value=0
bpy.context.view_layer.update()
bpy.ops.object.select_all(action="DESELECT")
rig.select_set(True)
for obj in source_objects:
    obj.select_set(True)
bpy.context.view_layer.objects.active=rig
models=OUT/"models"
models.mkdir(exist_ok=True)
bpy.ops.export_scene.gltf(filepath=str(models/(args.character+".glb")),export_format="GLB",use_selection=True,
    export_animations=False,export_skins=True,export_extras=True,export_def_bones=False,export_apply=False,
    export_morph=True,export_morph_normal=True,export_morph_tangent=False,export_yup=True,export_image_format="AUTO")
bpy.ops.wm.save_as_mainfile(filepath=str(folder/"merged.blend"),compress=True)
(folder/"merge-report.json").write_text(json.dumps(report,indent=2))
print("MERGED_ARMS_UP",json.dumps(report),flush=True)
