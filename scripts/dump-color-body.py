"""Dump a CC4-rigged Body to npz for the shoulder rebuild: cage, Multires surface at the dance level, skin weights
and skeleton, all at rest and in world space. The .blend is only read.

    blender -b --factory-startup --disable-autoexec -P scripts/dump-color-body.py -- in.blend out.npz [level] [--subdiv]

--subdiv gives a body without Multires (the CC4 reference, Dan) the same subdivision, so its vertices line up."""
import bpy, sys, numpy as np
argv = sys.argv[sys.argv.index('--') + 1:]
src, out = argv[0], argv[1]; level = int(argv[2]) if len(argv) > 2 and argv[2].isdigit() else 2
bpy.ops.wm.open_mainfile(filepath=src, load_ui=False, use_scripts=False)
rig = bpy.data.objects.get('DanRig') or bpy.data.objects.get('Armature')
rig.animation_data_clear(); rig.data.pose_position = 'REST'
body = bpy.data.objects['Body']
if body.data.shape_keys:
    for k in body.data.shape_keys.key_blocks[1:]: k.value = 0.0
bpy.context.scene.frame_set(0)

def mesh_arrays(obj, mesh):
    M = np.array(obj.matrix_world)
    nv = len(mesh.vertices); co = np.empty(nv * 3); mesh.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    npoly = len(mesh.polygons)
    ls = np.empty(npoly, np.int32); lt = np.empty(npoly, np.int32); pm = np.empty(npoly, np.int32)
    mesh.polygons.foreach_get('loop_start', ls); mesh.polygons.foreach_get('loop_total', lt); mesh.polygons.foreach_get('material_index', pm)
    lv = np.empty(len(mesh.loops), np.int32); mesh.loops.foreach_get('vertex_index', lv)
    uv = np.empty(len(mesh.loops) * 2, np.float32); mesh.uv_layers.active.data.foreach_get('uv', uv)
    names = [g.name for g in obj.vertex_groups]
    W = np.zeros((nv, len(names)), np.float32)
    for v in mesh.vertices:
        for g in v.groups: W[v.index, g.group] = g.weight
    return dict(co=co.astype(np.float64), loop_start=ls, loop_total=lt, poly_mat=pm, loop_vert=lv, loop_uv=uv.reshape(-1, 2), W=W, groups=np.array(names))

res = {}
# cage: Basis coordinates of the base mesh
cage = mesh_arrays(body, body.data)
if body.data.shape_keys:
    b = np.empty(len(body.data.vertices) * 3); body.data.shape_keys.key_blocks[0].data.foreach_get('co', b)
    M = np.array(body.matrix_world); cage['co'] = b.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
for k, v in cage.items(): res['cage_' + k] = v
# evaluated Multires, no armature, no particles
mods = {m.name: (m.show_viewport) for m in body.modifiers}
SUB = '--subdiv' in argv
if SUB and not any(m.type == 'MULTIRES' for m in body.modifiers):
    if body.data.shape_keys: body.shape_key_clear()
    bpy.context.view_layer.objects.active = body; body.select_set(True)
    mr = body.modifiers.new('Multires', 'MULTIRES'); mr.quality = 4; mr.uv_smooth = 'PRESERVE_BOUNDARIES'; mr.boundary_smooth = 'ALL'; mr.use_creases = True; mr.use_custom_normals = False
    for _ in range(level): bpy.ops.object.multires_subdivide(modifier='Multires', mode='CATMULL_CLARK')
for m in body.modifiers:
    if m.type == 'MULTIRES': print('MULTIRES', m.quality, m.uv_smooth, m.boundary_smooth, m.use_creases, m.use_custom_normals, m.levels, m.total_levels, flush=True)
for m in body.modifiers:
    if m.type == 'MULTIRES': m.levels = min(level, m.total_levels); m.show_viewport = True
    else: m.show_viewport = False
bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()
ev = bpy.data.meshes.new_from_object(body.evaluated_get(deps), preserve_all_data_layers=True, depsgraph=deps)
tmp = bpy.data.objects.new('tmp', ev); bpy.context.scene.collection.objects.link(tmp); tmp.matrix_world = body.matrix_world.copy()
for g in body.vertex_groups: tmp.vertex_groups.new(name=g.name)
dense = mesh_arrays(tmp, ev)
for k, v in dense.items(): res['dense_' + k] = v
# skeleton
Mr = np.array(rig.matrix_world)
names = [b.name for b in rig.data.bones]
res['bone_names'] = np.array(names)
res['bone_parent'] = np.array([names.index(b.parent.name) if b.parent else -1 for b in rig.data.bones], np.int32)
res['bone_rest'] = np.stack([Mr @ np.array(b.matrix_local) for b in rig.data.bones])
res['bone_head'] = np.stack([Mr[:3, :3] @ np.array(b.head_local) + Mr[:3, 3] for b in rig.data.bones])
res['bone_tail'] = np.stack([Mr[:3, :3] @ np.array(b.tail_local) + Mr[:3, 3] for b in rig.data.bones])
res['rig_world'] = Mr
res['materials'] = np.array([s.material.name if s.material else '' for s in body.material_slots])
np.savez_compressed(out, **res)
print('DUMPED', src, 'cage', cage['co'].shape, 'dense', dense['co'].shape, 'groups', len(cage['groups']), 'bones', len(names), flush=True)
