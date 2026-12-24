"""Open a packed file under --disable-autoexec. Test actual poses and driven helper bones."""

from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

path=Path(bpy.data.filepath)
who=path.stem
folder=path.parents[1]/'test'/('edit_'+path.parent.name)/who
motion=np.load(folder/'reference.npz')
results=[]
names = motion["names"].tolist()
rig = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
body = bpy.data.objects["Body"]
keys = body.data.shape_keys
assert all(i.packed_file for i in bpy.data.images if i.source == "FILE")
mods = list(body.modifiers)
assert [m.type for m in mods[:2]] == ["ARMATURE", "ARMATURE"]
assert mods[0].object == mods[1].object == rig
assert mods[1].use_multi_modifier and mods[1].use_deform_preserve_volume
assert mods[1].vertex_group == "Volume preservation"
# Older packs have only the two deformers. With split corner normals the
# third modifier must be the smoothing graph, after both deformers.
if "color_fan_id" in body.data.attributes:
    assert len(mods) == 3 and mods[2].type == "NODES"
    assert mods[2].name == "Continuous skin normals"
    assert mods[2].show_viewport and mods[2].show_render and mods[2].node_group
    assert "color_fan_angle" in body.data.attributes
else:
    assert len(mods) == 2
print("Skin stack", [(m.name, m.type) for m in mods])
assert max(abs(k.value) for k in list(keys.key_blocks)[1:]) < 0.00005
conv = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
cinv = conv.inverted()
work = []
check = []
for pb in rig.pose.bones:
    if pb.name not in names:
        continue
    B = rig.matrix_world @ pb.bone.matrix_local
    par = pb.parent
    while par and par.name not in names:
        par = par.parent
    if "ShareBone" in pb.name or ("Twist0" in pb.name and any(k in pb.name for k in ("Upperarm","Forearm","Thigh","Calf"))):
        check.append((pb, names.index(pb.name), B.copy()))
    else:
        work.append(
            (pb, names.index(pb.name), names.index(par.name) if par else None, B.copy(), B.inverted())
        )
errors = {}
twist = {}
for i, mat in enumerate(motion["mat"]):
    bones = [conv @ Matrix(x.tolist()) @ cinv for x in mat]
    inverse = [b.inverted_safe() for b in bones]
    for pb, j, parent, B, Bi in work:
        pb.matrix_basis = Bi @ (bones[j] if parent is None else inverse[parent] @ bones[j]) @ B
    bpy.context.view_layer.update()
    if i in motion["frames"]:
        obj = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        result = np.empty((len(obj.data.vertices), 3), "f")
        obj.data.vertices.foreach_get("co", result.ravel())

        def world(p):
            m = np.asarray(body.matrix_world)
            return p @ m[:3, :3].T + m[:3, 3]

        if not i:
            rest = np.empty_like(result)
            keys.key_blocks[0].data.foreach_get("co", rest.ravel())
            bind=world(rest)
        results.append(world(result))
    for key, expect in zip(motion["shapes"].tolist(), motion["w"][i]):
        if key.endswith("Hip30"):
            continue
        errors[key] = max(errors.get(key, 0.0), abs(float(keys.key_blocks[key].value - expect)))
    for pb, j, B in check:
        expect = (bones[j] @ B).to_quaternion()
        actual = (rig.matrix_world @ pb.matrix).to_quaternion()
        angle = np.degrees(2 * np.arccos(np.clip(abs(actual.dot(expect)), 0, 1)))
        twist[pb.name] = max(twist.get(pb.name, 0), float(angle))
np.savez(folder/'output.npz',p=bind,v=results)
print("Key activation", sorted(errors.items(), key=lambda v: -v[1])[:5])
print("Helper rotations", sorted(twist.items(), key=lambda v: -v[1]))
for o in [keys, rig, *bpy.context.scene.objects]:
    if o.animation_data:
        for f in o.animation_data.drivers:
            assert f.driver.is_valid and f.driver.is_simple_expression, (o.name, f.data_path)
assert max(errors.values()) < 0.003
assert max(twist.values()) < 0.5
print(
    "PASS",
    who,
    len(errors),
    "shape channels",
    len(twist),
    "helper bones",
    len([i for i in bpy.data.images if i.packed_file]),
    "packed textures",
)
