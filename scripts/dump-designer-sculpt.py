import bpy, sys, numpy as np
glb, out = sys.argv[sys.argv.index('--') + 1:][:2]
designer = {o.name: o for o in bpy.data.objects}
before = set(bpy.data.objects)
bpy.ops.import_scene.gltf(filepath=glb)
new = [o for o in bpy.data.objects if o not in before]
body = next(o for o in new if o.type == 'MESH' and len(o.data.vertices) > 100000)
d = next(o for o in designer.values() if o.type == 'MESH' and len(o.data.vertices) == len(body.data.vertices))
n = len(body.data.vertices)
def co(src):
    a = np.zeros(n * 3, np.float32); src.foreach_get('co', a); return a.reshape(n, 3)
kb = body.data.shape_keys.key_blocks
base = co(kb[0].data); des = co(d.data.vertices)
keys = {k.name: co(k.data) - base for k in kb[1:]}
names = {g.index: g.name for g in d.vertex_groups}
dom = []
for v in d.data.vertices:
    g = max(v.groups, key=lambda g: g.weight) if len(v.groups) else None
    dom.append(names[g.group] if g else '')
faces = np.zeros(len(d.data.polygons) * 3, np.int32); d.data.polygons.foreach_get('vertices', faces)
mat = np.zeros(len(d.data.polygons), np.int32); d.data.polygons.foreach_get('material_index', mat)
np.savez_compressed(out, base=base, des=des, dom=np.array(dom), faces=faces.reshape(-1, 3), mat=mat, key_names=np.array(list(keys)), keys=np.stack(list(keys.values())))
print('saved', out, n, len(keys))
