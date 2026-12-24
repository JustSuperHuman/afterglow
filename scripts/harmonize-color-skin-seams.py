"""Repair Mr. Color's authored skin atlases without moving UVs or tattoo ink.

Run with Blender --background --disable-autoexec --python THIS -- --input ...
  --output candidate.blend [--glb candidate.glb] [--base-source hybrid|v1]

The source atlases themselves contain the angular side streaks. A harmonic color
field follows the welded skin surface through the damaged flank and a 6cm band
around the Body/Arm boundary. Its boundary values come from intact neighboring
skin. The correction is rasterized into the existing UV tiles, then the separate
authored ink is multiplied in. No nearest-triangle UV projection is involved.
"""
import argparse
import hashlib
import heapq
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--input', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--glb', type=Path)
parser.add_argument('--base-source', choices=['hybrid', 'v1'], default='hybrid')
parser.add_argument('--width', type=float, default=.065)
parser.add_argument('--render', action='store_true')
parser.add_argument('--repair-normal', action=argparse.BooleanOptionalAction, default=True)
parser.add_argument('--flank-feather-start',type=float,default=.060)
parser.add_argument('--flank-feather-end',type=float,default=.135)
parser.add_argument('--mask-reference',type=Path,default=ROOT/'artifacts/color-side-repair/mr-color/aligned.blend')
args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
args.input=args.input.resolve();args.output=args.output.resolve()
if args.glb:args.glb=args.glb.resolve()
args.output.parent.mkdir(parents=True, exist_ok=True)
if args.input.suffix.lower() == '.blend':
    bpy.ops.wm.open_mainfile(filepath=str(args.input), load_ui=False, use_scripts=False)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.input))
body = next(o for o in bpy.context.scene.objects if o.type == 'MESH' and o.name == 'Body')
mesh = body.data
rig = next(m.object for m in body.modifiers if m.type == 'ARMATURE')
for bone in rig.pose.bones:
    bone.matrix_basis.identity()
for obj in bpy.context.scene.objects:
    if obj.type == 'MESH' and obj.data.shape_keys:
        for key in obj.data.shape_keys.key_blocks[1:]:
            key.value = 0
bpy.context.view_layer.update()


def smooth(a, b, value):
    t = np.clip((value-a)/(b-a), 0, 1)
    return t*t*(3-2*t)


def linear(value):
    return np.where(value <= .04045, value/12.92, ((value+.055)/1.055)**2.4)


def encoded(value):
    value = np.clip(value, 0, 1)
    return np.where(value <= .0031308, value*12.92, 1.055*value**(1/2.4)-.055)


def image_pixels(image):
    w, h = image.size
    values = np.empty(w*h*4, dtype=np.float32)
    image.pixels.foreach_get(values)
    return values.reshape(h, w, 4)


def sample(image, coordinates):
    h, w = image.shape[:2]
    xy = (coordinates % 1)*np.array([w-1, h-1])
    a = np.floor(xy).astype(int); b = np.minimum(a+1, [w-1, h-1]); t = xy-a
    return ((image[a[:,1], a[:,0], :3]*(1-t[:,0,None]) + image[a[:,1], b[:,0], :3]*t[:,0,None])*(1-t[:,1,None])
        + (image[b[:,1], a[:,0], :3]*(1-t[:,0,None]) + image[b[:,1], b[:,0], :3]*t[:,0,None])*t[:,1,None])


uv_values = np.empty(len(mesh.loops)*2, np.float32)
mesh.uv_layers.active.data.foreach_get('uv', uv_values)
uv_values = uv_values.reshape(-1, 2)
uv_hash = hashlib.sha256(uv_values.tobytes()).hexdigest()
material_indices = np.array([p.material_index for p in mesh.polygons], dtype=np.int32)
material_hash = hashlib.sha256(material_indices.tobytes()).hexdigest()
loop_vertices = np.empty(len(mesh.loops), np.int32)
mesh.loops.foreach_get('vertex_index', loop_vertices)
loop_materials = np.repeat(material_indices, [p.loop_total for p in mesh.polygons])
points = np.array([body.matrix_world @ v.co for v in mesh.vertices])
mask_points=points.copy()
if args.mask_reference.exists():
    with bpy.data.libraries.load(str(args.mask_reference.resolve()),link=False) as (available,requested):
        if 'Body' in available.objects:requested.objects=['Body']
    reference=requested.objects[0]
    if len(reference.data.vertices)!=len(mesh.vertices) or len(reference.data.loops)!=len(mesh.loops):
        raise RuntimeError('Pristine mask reference topology differs')
    reference_uv=np.empty(len(reference.data.loops)*2,np.float32)
    reference.data.uv_layers.active.data.foreach_get('uv',reference_uv)
    if hashlib.sha256(reference_uv.tobytes()).hexdigest()!=uv_hash:
        raise RuntimeError('Pristine mask reference UV order differs')
    # The reference object is intentionally not linked to the scene, so its
    # dependency-graph world matrix is not evaluated. Geometry-only preparation
    # retains the body's authored object transform; use the live body's matrix.
    mask_points=np.array([body.matrix_world@v.co for v in reference.data.vertices])
_, welded = np.unique(np.round(points, 6), axis=0, return_inverse=True)
count = int(welded.max())+1
weld_counts = np.bincount(welded, minlength=count)
weld_points = np.zeros((count, 3))
np.add.at(weld_points, welded, mask_points)
weld_points /= weld_counts[:,None]
edges = np.array([e.vertices[:] for e in mesh.edges], dtype=np.int32)
edges = welded[edges]
edges.sort(axis=1)
edges = np.unique(edges[edges[:,0] != edges[:,1]], axis=0)
lengths = np.linalg.norm(weld_points[edges[:,1]]-weld_points[edges[:,0]], axis=1)

parts = {}
for part in ['Body', 'Arm']:
    slots = [i for i, m in enumerate(mesh.materials) if m and 'MrColor '+part in m.name]
    if not slots:
        raise RuntimeError('Missing original '+part+' material')
    base_path = (ROOT/'assets/characters/mr-color/hybrid/tex' if args.base_source == 'hybrid'
        else ROOT/'assets/characters/shared/mr-color-v1/tex/out4k')/(part+'_base.png')
    image = bpy.data.images.load(str(base_path), check_existing=False)
    pixels = image_pixels(image)
    selected = np.flatnonzero(np.isin(loop_materials, slots))
    vertices, first = np.unique(loop_vertices[selected], return_index=True)
    coordinates = uv_values[selected[first]]
    colors = linear(sample(pixels, coordinates))
    parts[part] = {'slots': slots, 'image': image, 'pixels': pixels, 'vertices': vertices,
        'coordinates': coordinates, 'colors': colors}

color_sum = np.zeros((count, 3)); color_count = np.zeros(count)
membership = {}
for part, data in parts.items():
    ids = welded[data['vertices']]
    present = np.zeros(count, bool); present[ids] = True; membership[part] = present
    np.add.at(color_sum, ids, data['colors']); np.add.at(color_count, ids, 1)
skin = color_count > 0
source_color = color_sum/np.maximum(1, color_count[:,None])
seam = membership['Body'] & membership['Arm']
if seam.sum() < 20:
    raise RuntimeError('Original Body/Arm seam correspondence was not retained')
adjacency = [[] for _ in range(count)]
for (a, b), distance in zip(edges, lengths):
    if skin[a] and skin[b]:
        adjacency[a].append((int(b), float(distance))); adjacency[b].append((int(a), float(distance)))
distance = np.full(count, np.inf)
queue = [(0., int(i)) for i in np.flatnonzero(seam)]
for _, i in queue:
    distance[i] = 0
heapq.heapify(queue)
while queue:
    cost, a = heapq.heappop(queue)
    if cost != distance[a] or cost > args.width:
        continue
    for b, edge_length in adjacency[a]:
        trial = cost+edge_length
        if trial < distance[b] and trial <= args.width:
            distance[b] = trial; heapq.heappush(queue, (trial, b))

arm_z = float((rig.matrix_world @ rig.data.bones['LeftArm'].head_local).z)
x = np.abs(weld_points[:,0]); z = weld_points[:,2]
flank = smooth(args.flank_feather_start,args.flank_feather_end, x) * smooth(1.045, 1.115, z) * (1-smooth(arm_z-.015, arm_z+.07, z))
flank *= membership['Body']
shoulder = (1-smooth(.29, .40, x))*membership['Arm']
seam_mask = 1-smooth(.008, args.width, distance)
mask = np.maximum(np.maximum(flank, shoulder), seam_mask)*skin
# The source atlas has two known corrupted underarm strips between its front
# and back charts. Their UV placement is authored and unchanged by the geometry
# fit, so cover those strips completely even when the fitted flank moved inward.
body_uv=parts['Body']['coordinates']%1
side_u=np.minimum(body_uv[:,0],1-body_uv[:,0])
damaged_strip=smooth(.10,.15,side_u)*(1-smooth(.255,.315,side_u))
damaged_strip*=smooth(.43,.53,body_uv[:,1])*(1-smooth(.885,.95,body_uv[:,1]))
np.maximum.at(mask,welded[parts['Body']['vertices']],damaged_strip)
domain = mask > .0001
fixed = skin & ~domain
if fixed.sum() < 100:
    raise RuntimeError('No intact neighboring skin to anchor the repair')
domain_ids = np.flatnonzero(domain)
local = np.full(count, -1, dtype=np.int32); local[domain_ids] = np.arange(len(domain_ids))
valid_edges = skin[edges].all(axis=1)
skin_edges = edges[valid_edges]
weights = 1/np.maximum(lengths[valid_edges], .0004)
degree = np.bincount(skin_edges.ravel(), weights=np.repeat(weights, 2), minlength=count)
internal = domain[skin_edges].all(axis=1)
links = local[skin_edges[internal]]; link_weights = weights[internal]
boundary = domain[skin_edges[:,0]] ^ domain[skin_edges[:,1]]
boundary_edges = skin_edges[boundary]; boundary_weights = weights[boundary]
rhs = np.zeros((len(domain_ids), 3))
for end in [0, 1]:
    selected = domain[boundary_edges[:,end]]
    np.add.at(rhs, local[boundary_edges[selected,end]],
        source_color[boundary_edges[selected,1-end]]*boundary_weights[selected,None])
diagonal = degree[domain_ids]


def multiply(values):
    result = values*diagonal
    result -= np.bincount(links[:,0], weights=values[links[:,1]]*link_weights, minlength=len(values))
    result -= np.bincount(links[:,1], weights=values[links[:,0]]*link_weights, minlength=len(values))
    return result


harmonic = source_color.copy()
iterations = []
for channel in range(3):
    solution = np.full(len(domain_ids), np.median(source_color[fixed, channel]))
    residual = rhs[:,channel]-multiply(solution)
    preconditioned = residual/diagonal
    direction = preconditioned.copy(); scalar = float(residual@preconditioned)
    initial = max(scalar, 1e-16)
    for iteration in range(2400):
        product = multiply(direction)
        alpha = scalar/max(float(direction@product), 1e-20)
        solution += alpha*direction; residual -= alpha*product
        preconditioned = residual/diagonal
        updated = float(residual@preconditioned)
        if updated < initial*1e-12:
            break
        direction = preconditioned+(updated/scalar)*direction; scalar = updated
    harmonic[domain_ids,channel] = np.clip(solution, .01, .9)
    iterations.append(iteration+1)
print('SKIN_FIELD', int(seam.sum()), int(domain.sum()), iterations, flush=True)

mesh.calc_loop_triangles()
healthy=parts['Body']['pixels']
healthy=linear(healthy[int(healthy.shape[0]*.40):int(healthy.shape[0]*.54),
    int(healthy.shape[1]*.045):int(healthy.shape[1]*.125),:3])
gray=healthy@np.array([.2126,.7152,.0722])
def box_blur(channel,radius=18):
    padded=np.pad(channel,((0,0),(radius,radius)),mode='reflect')
    running=np.pad(np.cumsum(padded,axis=1),((0,0),(1,0)))
    horizontal=(running[:,2*radius+1:]-running[:,:-2*radius-1])/(2*radius+1)
    padded=np.pad(horizontal,((radius,radius),(0,0)),mode='reflect')
    running=np.pad(np.cumsum(padded,axis=0),((1,0),(0,0)))
    return (running[2*radius+1:]-running[:-2*radius-1])/(2*radius+1)
pore_detail=np.clip(gray/np.maximum(box_blur(gray),.005),.92,1.08)
# A borrowed patch must be periodic before world-space repetition. Direct modulo
# sampling otherwise introduces a horizontal seam every 1/12m, which looks like
# an anatomical contour even in an unlit albedo render. Cosine overlap with a
# half-period-shifted copy makes both tile borders meet smoothly.
pore_detail=pore_detail[:pore_detail.shape[0]//2*2,:pore_detail.shape[1]//2*2]
wx=np.sin(np.arange(pore_detail.shape[1])*math.pi/pore_detail.shape[1])**2
pore_detail=pore_detail*wx[None,:]+np.roll(pore_detail,pore_detail.shape[1]//2,axis=1)*(1-wx[None,:])
wy=np.sin(np.arange(pore_detail.shape[0])*math.pi/pore_detail.shape[0])**2
pore_detail=pore_detail*wy[:,None]+np.roll(pore_detail,pore_detail.shape[0]//2,axis=0)*(1-wy[:,None])
reports = {}
for part, data in parts.items():
    pixels = data['pixels']; h, w = pixels.shape[:2]
    old_linear = linear(pixels[:,:,:3])
    repaired = old_linear.copy()
    vertex_color = np.zeros((len(points), 3))
    vertex_color[data['vertices']] = data['colors']
    # Every raster vertex in this material has its own authored chart sample.
    source = vertex_color
    target = harmonic[welded]
    vertex_mask = mask[welded]
    changed = np.zeros((h,w), bool)
    coverage = np.zeros((h,w), np.float32)
    triangles = 0
    for triangle in mesh.loop_triangles:
        if triangle.material_index not in data['slots']:
            continue
        ids = np.array(triangle.vertices)
        if vertex_mask[ids].max() <= .0001:
            continue
        tex = uv_values[np.array(triangle.loops)]
        tex = tex-np.floor(tex.mean(axis=0))
        tex = tex*np.array([w-1,h-1])
        lo = np.maximum(0,np.floor(tex.min(axis=0)).astype(int)); hi = np.minimum([w-1,h-1],np.ceil(tex.max(axis=0)).astype(int))
        if np.any(hi < lo):
            continue
        ax, ay = tex[0]; bx, by = tex[1]; cx, cy = tex[2]
        determinant = (by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
        if abs(determinant) < 1e-8:
            continue
        yy, xx = np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        a = ((by-cy)*(xx-cx)+(cx-bx)*(yy-cy))/determinant
        b = ((cy-ay)*(xx-cx)+(ax-cx)*(yy-cy))/determinant
        c = 1-a-b
        inside = (a>=-1e-5)&(b>=-1e-5)&(c>=-1e-5)
        if not inside.any():
            continue
        barycentric = np.stack((a,b,c),axis=-1)
        target_field = barycentric @ target[ids]
        amount = np.clip(barycentric @ vertex_mask[ids],0,1)
        window = old_linear[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        world=barycentric@points[ids]
        pore_x=np.floor(((world[:,:,0]+world[:,:,1]*.37)*12%1)*pore_detail.shape[1]).astype(int)
        pore_y=np.floor(((world[:,:,2]+world[:,:,1]*.19)*12%1)*pore_detail.shape[0]).astype(int)
        detail=pore_detail[pore_y,pore_x][:,:,None]
        corrected = window*(1-amount[:,:,None])+target_field*detail*amount[:,:,None]
        dest = repaired[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        dest[inside] = corrected[inside]
        changed[lo[1]:hi[1]+1,lo[0]:hi[0]+1] |= inside&(amount>.001)
        patch=coverage[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
        patch[inside]=np.maximum(patch[inside],amount[inside])
        triangles += 1
    # Island-edge texture filtering samples just outside the exact triangle.
    # Bleed corrected color and its normal mask into the original atlas padding;
    # otherwise a one-pixel remnant of the old Arm/Body band survives at the seam.
    filled=coverage>.0001
    for _ in range(12):
        sums=np.zeros_like(repaired);mask_sum=np.zeros_like(coverage);neighbors=np.zeros_like(coverage)
        for axis,shift in [(0,1),(0,-1),(1,1),(1,-1)]:
            adjacent=np.roll(filled,shift,axis=axis)
            sums+=np.roll(repaired,shift,axis=axis)*adjacent[:,:,None]
            mask_sum+=np.roll(coverage,shift,axis=axis)*adjacent
            neighbors+=adjacent
        grow=(~filled)&(neighbors>0)
        repaired[grow]=sums[grow]/neighbors[grow,None]
        coverage[grow]=mask_sum[grow]/neighbors[grow]
        filled|=grow
    # Remove residual piecewise triangle/padding contour lines in the substrate.
    # Ink is still absent here, so its authored edges are never blurred.
    valid=filled.astype(np.float32)
    denominator=np.maximum(box_blur(valid,10),1e-5)
    blend=smooth(.12,.92,coverage)
    for channel in range(3):
        filtered=box_blur(repaired[:,:,channel]*valid,10)/denominator
        repaired[:,:,channel]=repaired[:,:,channel]*(1-blend)+filtered*blend
    # Original separate ink never participates in the skin-color solve.
    tattoo_path = ROOT/'assets/characters/mr-color/hybrid/tex'/(part+'_tattoo.png')
    ink_image = bpy.data.images.load(str(tattoo_path),check_existing=False)
    ink = image_pixels(ink_image)
    if ink.shape != pixels.shape:
        raise RuntimeError('Tattoo atlas dimensions differ from the preserved skin UV tile')
    encoded_repair = encoded(repaired)
    result = pixels.copy()
    result[:,:,:3] = encoded_repair*ink[:,:,:3]
    image = bpy.data.images.new('MrColor '+part+' harmonized original atlas',width=w,height=h,alpha=True)
    image.colorspace_settings.name = 'sRGB'
    image.pixels.foreach_set(np.ascontiguousarray(result,dtype=np.float32).ravel())
    image.filepath_raw = str(args.output.parent/('MrColor-'+part+'-seamless.png'))
    image.file_format = 'PNG'; image.save(); image.pack()
    normal_repaired=False
    for slot in data['slots']:
        material = mesh.materials[slot]
        bsdf = next(n for n in material.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
        for link in list(bsdf.inputs['Base Color'].links):
            material.node_tree.links.remove(link)
        texture = material.node_tree.nodes.new('ShaderNodeTexImage'); texture.image = image
        material.node_tree.links.new(texture.outputs['Color'],bsdf.inputs['Base Color'])
        bsdf.inputs['Base Color'].default_value = (1,1,1,1)
        material['afterglow_pbr'] = True
        if args.repair_normal and bsdf.inputs['Normal'].links:
            normal=bsdf.inputs['Normal'].links[0].from_node
            if normal.type=='NORMAL_MAP' and normal.inputs['Color'].links:
                source_texture=normal.inputs['Color'].links[0].from_node
                if source_texture.type=='TEX_IMAGE' and source_texture.image:
                    normal_pixels=image_pixels(source_texture.image)
                    if normal_pixels.shape[:2]!=(h,w):
                        raise RuntimeError('Normal map resolution differs from authored skin tile')
                    vectors=normal_pixels[:,:,:3]*2-1
                    vectors*=1-coverage[:,:,None]
                    vectors[:,:,2]+=coverage
                    vectors/=np.maximum(np.linalg.norm(vectors,axis=2)[:,:,None],1e-8)
                    normal_pixels[:,:,:3]=(vectors+1)/2
                    normal_image=bpy.data.images.new('MrColor '+part+' repaired side normals',width=w,height=h,alpha=True)
                    normal_image.colorspace_settings.name='Non-Color'
                    normal_image.pixels.foreach_set(np.ascontiguousarray(normal_pixels,np.float32).ravel())
                    normal_image.filepath_raw=str(args.output.parent/('MrColor-'+part+'-side-normals.png'))
                    normal_image.file_format='PNG';normal_image.save();normal_image.pack()
                    source_texture.image=normal_image
                    normal_repaired=True
    reports[part] = {'changedSkinTexels':int(changed.sum()),'triangles':triangles,'texture':image.filepath_raw,
        'UVTileMin':data['coordinates'].min(axis=0).tolist(),'UVTileMax':data['coordinates'].max(axis=0).tolist(),
        'normalsRepairedInSameMask':normal_repaired}
    print('HARMONIZED_ATLAS',part,json.dumps(reports[part]),flush=True)

after_uv = np.empty(len(mesh.loops)*2,np.float32); mesh.uv_layers.active.data.foreach_get('uv',after_uv)
assert hashlib.sha256(after_uv.tobytes()).hexdigest() == uv_hash, 'Authored UVs changed'
assert hashlib.sha256(np.array([p.material_index for p in mesh.polygons],np.int32).tobytes()).hexdigest() == material_hash, 'Material assignments changed'
report = {'input':str(args.input),'baseSource':args.base_source,'seamVertices':int(seam.sum()),
    'harmonicVertices':int(domain.sum()),'iterations':iterations,'UVHash':uv_hash,'materialHash':material_hash,
    'geometryChanged':False,'tattooCoordinatesChanged':False,'atlases':reports,
    'maskReference':str(args.mask_reference),'skinSubstrateSmoothingPixels':10,
    'maskCoordinates':'pristine surface and authored corrupted-strip UV regions',
    'islandPaddingBleedPixels':12,'tattooCompositing':'authored separate ink after skin correction'}
args.output.with_suffix('.skin-report.json').write_text(json.dumps(report,indent=2))
export_objects = [o for o in bpy.context.scene.objects if o.type == 'MESH' and o.name != 'Icosphere'
    and any(m.type == 'ARMATURE' and m.object == rig for m in o.modifiers)]
bpy.ops.object.select_all(action='DESELECT');rig.select_set(True)
for obj in export_objects:
    obj.select_set(True)
bpy.context.view_layer.objects.active=rig
glb = args.glb or (args.output if args.output.suffix.lower()=='.glb' else None)
if glb:
    glb.parent.mkdir(parents=True,exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(glb),export_format='GLB',use_selection=True,
        export_animations=False,export_skins=True,export_extras=True,export_def_bones=False,export_apply=False,
        export_morph=True,export_morph_normal=True,export_morph_tangent=False,export_yup=True,export_image_format='AUTO')
if args.output.suffix.lower()=='.blend':
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output),compress=True)
if args.render:
    scene=bpy.context.scene
    for obj in scene.objects:
        obj.hide_render = obj.type=='MESH' and obj not in export_objects
    scene.render.engine='CYCLES';scene.cycles.samples=8;scene.cycles.use_denoising=True
    scene.world=bpy.data.worlds.new('Skin repair studio');scene.world.use_nodes=True
    scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.3,.3,.3,1)
    scene.world.node_tree.nodes['Background'].inputs[1].default_value=.7
    scene.render.resolution_x=1100;scene.render.resolution_y=1100;scene.render.resolution_percentage=100
    scene.view_settings.view_transform='Standard'
    for obj in list(scene.objects):
        if obj.type=='LIGHT':obj.hide_render=True
    for location in [(0,-4,4),(0,4,4)]:
        light=bpy.data.lights.new('Softbox','AREA');light.energy=350;light.size=5
        obj=bpy.data.objects.new('Softbox',light);scene.collection.objects.link(obj)
        obj.location=location;obj.rotation_euler=(Vector((0,0,1.3))-obj.location).to_track_quat('-Z','Y').to_euler()
    camera=bpy.data.objects.new('Skin review',bpy.data.cameras.new('Skin review'));scene.collection.objects.link(camera)
    camera.data.type='ORTHO';camera.data.ortho_scale=1.3;scene.camera=camera
    for side,sign in [('Left',1),('Right',-1)]:
        bone=rig.pose.bones[side+'Arm'];world=rig.matrix_world@bone.matrix;position=world.translation.copy()
        world=Matrix.Rotation(-sign*math.radians(55),4,'Y')@world;world.translation=position;bone.matrix=rig.matrix_world.inverted()@world
        if mesh.shape_keys and 'ArmRaise'+side in mesh.shape_keys.key_blocks:
            mesh.shape_keys.key_blocks['ArmRaise'+side].value=1
        bpy.context.view_layer.update()
    target=Vector((0,0,1.34))
    for label,location in [('side',(5,0,1.34)),('back',(0,5,1.34)),('oblique',(3,-5,1.34))]:
        camera.location=location;camera.rotation_euler=(target-camera.location).to_track_quat('-Z','Y').to_euler()
        scene.render.filepath=str(args.output.parent/('harmonized-'+label+'.png'));bpy.ops.render.render(write_still=True)
    for obj in export_objects:
        for material in obj.data.materials:
            if not material or not material.use_nodes:continue
            bsdf=next((n for n in material.node_tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
            output=next((n for n in material.node_tree.nodes if n.type=='OUTPUT_MATERIAL'),None)
            if not bsdf or not output:continue
            emission=material.node_tree.nodes.new('ShaderNodeEmission')
            if bsdf.inputs['Base Color'].links:
                material.node_tree.links.new(bsdf.inputs['Base Color'].links[0].from_socket,emission.inputs['Color'])
            else:emission.inputs['Color'].default_value=bsdf.inputs['Base Color'].default_value
            material.node_tree.links.new(emission.outputs[0],output.inputs['Surface'])
    for label,location in [('side',(5,0,1.34)),('back',(0,5,1.34))]:
        camera.location=location;camera.rotation_euler=(target-camera.location).to_track_quat('-Z','Y').to_euler()
        scene.render.filepath=str(args.output.parent/('harmonized-albedo-'+label+'.png'));bpy.ops.render.render(write_still=True)
print('SKIN_HARMONIZATION_READY',str(args.output),flush=True)
