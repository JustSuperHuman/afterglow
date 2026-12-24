"""Open a packed file under --disable-autoexec. Test actual poses and driven helper bones."""

from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

root = Path(__file__).resolve().parents[1] / "artifacts/color-finish"
who = Path(bpy.data.filepath).stem
folder = root / "demo" / who
motion = np.load(folder / "motion.npz")
features = np.load(folder / "after-weights.npz")
names = motion["names"].tolist()
rig = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
body = bpy.data.objects["Body"]
keys = body.data.shape_keys
assert all(i.packed_file for i in bpy.data.images if i.source == "FILE")
assert (
    len(body.modifiers) == 2
    and body.modifiers[-1].use_multi_modifier
    and body.modifiers[-1].use_deform_preserve_volume
)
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
    if "ShareBone" in pb.name or "armTwist" in pb.name:
        check.append((pb, names.index(pb.name), B.copy()))
    else:
        work.append(
            (pb, names.index(pb.name), names.index(par.name) if par else None, B.copy(), B.inverted())
        )
errors = {}
twist = {}
for i, mat in enumerate(motion["mat"]):
    if i % 4 != 0 and i not in (25, 73, 121, 169, 217):
        continue
    bones = [conv @ Matrix(x.tolist()) @ cinv for x in mat]
    inverse = [b.inverted_safe() for b in bones]
    for pb, j, parent, B, Bi in work:
        pb.matrix_basis = Bi @ (bones[j] if parent is None else inverse[parent] @ bones[j]) @ B
    bpy.context.view_layer.update()
    if i in (0, 25, 73, 121, 169, 217):
        obj = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        result = np.empty((len(obj.data.vertices), 3), "f")
        obj.data.vertices.foreach_get("co", result.ravel())

        def world(p):
            m = np.asarray(body.matrix_world)
            return p @ m[:3, :3].T + m[:3, 3]

        if not i:
            rest = np.empty_like(result)
            keys.key_blocks[0].data.foreach_get("co", rest.ravel())
            np.save(folder / "edit-bind.npy", world(rest))
        np.save(folder / f"edit-{i:03}.npy", world(result))
    for key, expect in zip(features["names"].tolist(), features["w"][i]):
        if key.endswith("Hip30"):
            continue
        errors[key] = max(errors.get(key, 0.0), abs(float(keys.key_blocks[key].value - expect)))
    for pb, j, B in check:
        expect = (bones[j] @ B).to_quaternion()
        actual = (rig.matrix_world @ pb.matrix).to_quaternion()
        angle = np.degrees(2 * np.arccos(np.clip(abs(actual.dot(expect)), 0, 1)))
        twist[pb.name] = max(twist.get(pb.name, 0), float(angle))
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
