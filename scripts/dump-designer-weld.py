"""Dump a designer's re-topologised Color dancer (head welded onto the body) next to our GLB, for apply-designer-weld.py.

    blender -b --factory-startup --disable-autoexec <designer.blend> --python scripts/dump-designer-weld.py -- <dancer.glb> <dump.npz>

On 2026-11-16 the designer sent Ms. Color back with her Head mesh joined into Body: seam duplicates merged, the head cut
flat below the jaw, the body's neck top and the head's skirt deleted and a band of new faces bridging the two. Vertex
order is gone, so nothing can be matched by index. This imports our GLB into the same file (same armature space) and
writes the designer's mesh (positions, faces, corner UVs and normals, materials, top-4 skin weights by joint name, _DQS)
with the imported Body and Head positions, so the apply step can match every kept vertex by position exactly.
"""
import bpy, sys, numpy as np

glb, out = sys.argv[sys.argv.index('--') + 1:][:2]
designer = bpy.data.objects['Body']
before = set(bpy.data.objects)
bpy.ops.import_scene.gltf(filepath=glb)
new = [o for o in bpy.data.objects if o not in before and o.type == 'MESH']
to_local = designer.matrix_world.inverted()


def basis(o):
    me = o.data; n = len(me.vertices); a = np.zeros(n * 3, np.float32)
    (me.shape_keys.key_blocks[0].data if me.shape_keys else me.vertices).foreach_get('co', a)
    m = np.array(to_local @ o.matrix_world)
    p = a.reshape(n, 3).astype(np.float64)
    return p @ m[:3, :3].T + m[:3, 3]


imported_body = max((o for o in new if 'Body' in o.data.name or 'Body' in o.name), key=lambda o: len(o.data.vertices))
imported_head = max((o for o in new if o.name.startswith('Head') or o.data.name.startswith('Head')), key=lambda o: len(o.data.vertices))
print('imported', imported_body.name, len(imported_body.data.vertices), imported_head.name, len(imported_head.data.vertices))

me = designer.data; n = len(me.vertices)
co = np.zeros(n * 3, np.float32); me.vertices.foreach_get('co', co)
loopv = np.zeros(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', loopv)
ls = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get('loop_start', ls)
lt = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get('loop_total', lt)
pm = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get('material_index', pm)
uv = np.zeros(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get('uv', uv)
cn = np.zeros(len(me.loops) * 3, np.float32); me.corner_normals.foreach_get('vector', cn)
dqs = np.zeros(n, np.float32)
if '_DQS' in me.attributes: me.attributes['_DQS'].data.foreach_get('value', dqs)
names = [g.name for g in designer.vertex_groups]
J = np.zeros((n, 4), np.int32); W = np.zeros((n, 4), np.float32)
for v in me.vertices:
    gs = sorted(((g.weight, g.group) for g in v.groups if g.weight > 0), reverse=True)[:4]
    for c, (w, g) in enumerate(gs): J[v.index, c] = g; W[v.index, c] = w
np.savez_compressed(out, co=co.reshape(n, 3), loopv=loopv, ls=ls, lt=lt, pmat=pm, uv=uv.reshape(-1, 2), cnormal=cn.reshape(-1, 3),
                    dqs=dqs, J=J, W=W, groups=np.array(names), mats=np.array([m.name if m else '' for m in me.materials]),
                    body=basis(imported_body), head=basis(imported_head))
print('saved', out, n, 'vertices', len(ls), 'faces')
