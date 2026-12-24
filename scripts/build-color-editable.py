"""Build a self-contained editable Blender rig from one of the finished Color GLBs."""

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

root = Path(__file__).resolve().parents[1] / "artifacts/color-finish"
name = sys.argv[-1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(root / "after" / f"{name}.glb"))
rig = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
print(
    "bones",
    [
        (b.name, b.parent.name if b.parent else None)
        for b in rig.pose.bones
        if "Neck" in b.name or b.name == "Head"
    ],
)
for o in bpy.context.scene.objects:
    if o.type == "ARMATURE":
        o.hide_set(False)
        o.display_type = "WIRE"
        o.data.display_type = "STICK"
    if o.type != "MESH":
        continue
    if o.data.shape_keys:
        assert all(abs(s.value) < 0.00001 for s in list(o.data.shape_keys.key_blocks)[1:])
    for m in o.data.materials:
        if m and m.use_nodes:
            for n in m.node_tree.nodes:
                if n.type == "TEX_IMAGE" and n.image:
                    assert n.image.packed_file
bpy.ops.object.select_all(action="DESELECT")
bo = bpy.data.objects["Body"]
bo.select_set(True)
bpy.context.view_layer.objects.active = bo
for area in bpy.context.screen.areas:
    if area.type == "VIEW_3D":
        space = area.spaces.active
        space.region_3d.view_distance = 3.1
        space.region_3d.view_location = (0, 0, 0.96)
        space.region_3d.view_rotation = Vector((0, 1, -0.055)).to_track_quat("-Z", "Y")
        space.region_3d.view_perspective = "ORTHO"
        space.overlay.show_overlays = False
        space.shading.color_type = "TEXTURE"
# Pose measurements in the local frame of the animated upper torso.
# LocDiff is invariant to translation and rotation of the whole character.

scene = bpy.context.scene
coll = bpy.data.collections.new("Rig measurements")
scene.collection.children.link(coll)


def helper(name):
    o = bpy.data.objects.new(name, None)
    coll.objects.link(o)
    o.empty_display_size = 0.003
    o.hide_render = True
    o.hide_select = True
    return o


def location(b):
    return rig.matrix_world @ rig.pose.bones[b].head


up = (location("Neck") - location("Spine1")).normalized()
out = location("LeftForeArm") - location("LeftArm")
out = (out - up * out.dot(up)).normalized()
forward = out.cross(up).normalized()
origin = (location("LeftArm") + location("RightArm")) * 0.5
# Make the measurement frame follow the chest. Blender bone-parented children are relative to the bone tail.
anchors = {}
right = location("RightForeArm") - location("RightArm")
right = (right - up * right.dot(up)).normalized()
for axis, vec in [
    ("Up", up),
    ("LeftOut", out),
    ("LeftForward", forward),
    ("RightOut", right),
    ("RightForward", up.cross(right).normalized()),
]:
    for sign in [-1, 1]:
        o = helper(axis + (" minus" if sign < 0 else " plus"))
        o.parent = rig
        o.parent_type = "BONE"
        o.parent_bone = "Spine2"
        bpy.context.view_layer.update()
        o.matrix_world = Matrix.Translation(origin + vec * 0.18 * sign)
        bpy.context.view_layer.update()
        assert (o.matrix_world.translation - (origin + vec * 0.18 * sign)).length < 1e-5
        anchors[axis, sign] = o


def prop(o, key):
    return (o, '["' + key + '"]')


def make_driver(o, path, expression, variables):
    driver = o.driver_add(path).driver
    driver.type = "SCRIPTED"
    for name, value in variables.items():
        v = driver.variables.new()
        v.name = name
        if isinstance(value[1], str) and value[1].startswith('["'):
            v.type = "SINGLE_PROP"
            v.targets[0].id = value[0]
            v.targets[0].data_path = value[1]
        else:
            v.type = "LOC_DIFF"
            for tr, item in zip(v.targets, value):
                if isinstance(item, str):
                    tr.id = rig
                    tr.bone_target = item
                else:
                    tr.id = item
                tr.transform_space = "WORLD_SPACE"
    driver.expression = expression
    return driver


def control(o, k, expr, variables):
    o[k] = 0.0
    return make_driver(o, '["' + k + '"]', expr, variables)


def ramp(angle, stops, at):
    i = stops.index(at)
    terms = ["1"]
    if i > 0:
        terms.append(f"(({angle})-({stops[i - 1]:.12g}))/({at - stops[i - 1]:.12g})")
    if i < len(stops) - 1:
        terms.append(f"(({stops[i + 1]:.12g})-({angle}))/({stops[i + 1] - at:.12g})")
    return "max(0,min(" + ",".join(terms) + "))"


keydata = bo.data.shape_keys
armkeys = json.loads(bo["afterglow_arm_correctives"])
bends = json.loads(bo["afterglow_bend_correctives"])
reach = json.loads(bo["afterglow_reach_correctives"])
for side in ["Left", "Right"]:
    ctl = helper(side + " shoulder angles")
    arm, elb, hand = [side + n for n in ["Arm", "ForeArm", "Hand"]]
    for axis in ["Up", "Out", "Forward"]:
        neg, pos = [anchors[axis if axis == "Up" else side + axis, sign] for sign in [-1, 1]]
        control(
            ctl,
            axis,
            "(en*en-ep*ep-an*an+ap*ap)/(2*max(span*bone,1e-9))",
            {
                "en": (elb, neg),
                "ep": (elb, pos),
                "an": (arm, neg),
                "ap": (arm, pos),
                "span": (neg, pos),
                "bone": (arm, elb),
            },
        )
    control(ctl, "Elevation", "asin(min(1,max(-1,u)))", {"u": prop(ctl, "Up")})
    control(ctl, "Azimuth", "atan2(f,o)", {"f": prop(ctl, "Forward"), "o": prop(ctl, "Out")})
    control(
        ctl,
        "Elbow",
        "acos(min(1,max(-1,(aw*aw-ae*ae-ew*ew)/(2*max(ae*ew,1e-9)))))",
        {"aw": (arm, hand), "ae": (arm, elb), "ew": (elb, hand)},
    )
    for rows, attr, variable, rest in [
        (
            armkeys[side.lower()],
            "elevation",
            "Elevation",
            math.asin((location(elb) - location(arm)).normalized().dot(up)),
        ),
        (next(d["keys"] for d in bends if d["joint"] == elb.lower()), "degrees", "Elbow", 0.0),
    ]:
        stops = sorted([0.0] + [math.radians(r[attr]) for r in rows])
        for r in rows:
            expr = ramp(f"v-({rest:.12g})", stops, math.radians(r[attr]))
            if variable == "Elbow":
                expr = "0 if v<0.001 else " + expr
            make_driver(keydata.key_blocks[r["shape"]], "value", expr, {"v": prop(ctl, variable)})
    for row in reach[side.lower()]:
        e = math.radians(45)
        col = ramp("a", [0.0, e, 2 * e], math.radians(row["azimuth"]))
        rowweight = (
            f"(min(1,2*(cos(v)*cos(v))) if v<{-e} else min(1,max(0,-v/{e})))"
            if row["elevation"] < 0
            else f"((cos(v)*cos(v)) if v>0 else min(1,max(0,1+v/{e})))"
        )
        make_driver(
            keydata.key_blocks[row["shape"]],
            "value",
            col + "*" + rowweight,
            {"a": prop(ctl, "Azimuth"), "v": prop(ctl, "Elevation")},
        )

# Additional joints use the same distance-based measurements. The empty first hip
# key stays at zero. It sets the neutral range and has no offsets in the GLB.

index = {p.name.lower(): p.name for p in rig.pose.bones}
for bend in bends:
    if bend["joint"].endswith("forearm"):
        continue
    a, b, c = [index[bend[q]] for q in ("from", "joint", "to")]
    ctl = helper(b + " bend")
    control(
        ctl,
        "Angle",
        "acos(min(1,max(-1,(ac*ac-ab*ab-bc*bc)/(2*max(ab*bc,1e-9)))))",
        {"ac": (a, c), "ab": (a, b), "bc": (b, c)},
    )
    stops = [0.0] + [math.radians(row["degrees"]) for row in bend["keys"]]
    for row, at in zip(bend["keys"], stops[1:]):
        if row["shape"].endswith("Hip30"):
            continue
        expr = "0 if v<0.001 else " + ramp("v", stops, at)
        make_driver(keydata.key_blocks[row["shape"]], "value", expr, {"v": prop(ctl, "Angle")})


# Drive helper bones in their own rest bases, with simple expressions which
# Blender evaluates even with Python scripts disabled. Siblings are independent.
def basis(bone):
    return rig.data.bones[bone].matrix_local.to_quaternion().normalized()


def var_quaternion(driver, source):
    for axis in "WXYZ":
        v = driver.variables.new()
        v.name = "q" + axis.lower()
        v.type = "TRANSFORMS"
        t = v.targets[0]
        t.id = rig
        t.bone_target = source
        t.transform_type = "ROT_" + axis
        t.transform_space = "LOCAL_SPACE"
        t.rotation_mode = "QUATERNION"


def quat_driver(dst, component, source, expression):
    pb = rig.pose.bones[dst]
    pb.rotation_mode = "QUATERNION"
    d = pb.driver_add("rotation_quaternion", component).driver
    d.type = "SCRIPTED"
    var_quaternion(d, source)
    d.expression = expression
    assert len(expression) < 255


def dot_expr(v):
    return "+".join(f"({k:.10g})*q{axis}" for k, axis in zip(v, "xyz"))


def share(dst, source, sgn):
    # Quaternion square root on the short arc. At an elbow/knee undo half
    # the parent's bend. The toe share is a sibling, so add half instead.
    rel = (basis(dst).inverted() @ basis(source)).to_matrix()
    quat_driver(dst, 0, source, "sqrt(0.5*(1+abs(qw)))")
    for axis in range(3):
        quat_driver(
            dst,
            axis + 1,
            source,
            f"({sgn} if qw>=0 else {-sgn})*({dot_expr(rel[axis])})/sqrt(2*(1+abs(qw)))",
        )


def twist(dst, source, direction, fraction):
    # Project the source quaternion onto the long axis of the bone. Rotate
    # the twist bone about the same axis expressed in that bone's bind basis.
    axis = basis(source).inverted() @ direction
    local = basis(dst).inverted() @ direction
    theta = f"({fraction:.10g})*atan2((1 if qw>=0 else -1)*({dot_expr(axis)}),max(abs(qw),1e-8))"
    quat_driver(dst, 0, source, "cos(" + theta + ")")
    for k, x in enumerate(local):
        quat_driver(dst, k + 1, source, f"({x:.10g})*sin({theta})")
    if dst.endswith("02"):
        # Its parent twists too. Undo the parent's orbit of the off-axis
        # second pivot without changing the joint hierarchy or the rest pose.
        bone = rig.data.bones[dst]
        offset = bone.head_local - bone.parent.head_local
        local_offset = basis(dst).inverted() @ (offset - direction * offset.dot(direction))
        tangent = basis(dst).inverted() @ direction.cross(offset)
        parent_angle = f"({-2 * (shares[0] - 1 if 'Upperarm' in dst else 1 / 3):.10g})*atan2((1 if qw>=0 else -1)*({dot_expr(axis)}),max(abs(qw),1e-8))"
        ctl = helper(dst + " pivot")
        ctl["Angle"] = 0.0
        driver = ctl.driver_add('["Angle"]').driver
        driver.type = "SCRIPTED"
        var_quaternion(driver, source)
        driver.expression = parent_angle
        for k in range(3):
            d = rig.pose.bones[dst].driver_add("location", k).driver
            d.type = "SCRIPTED"
            var = d.variables.new()
            var.name = "a"
            var.type = "SINGLE_PROP"
            var.targets[0].id = ctl
            var.targets[0].data_path = '["Angle"]'
            d.expression = f"({local_offset[k]:.10g})*(cos(a)-1)+({tangent[k]:.10g})*sin(a)"


for side in ("Left", "Right"):
    cc = "CC_Base_" + side[0] + "_"
    arm, fore, hand = [side + k for k in ("Arm", "ForeArm", "Hand")]
    share(cc + "ElbowShareBone", fore, -1)
    share(cc + "KneeShareBone", side + "Leg", -1)
    share(cc + "ToeBaseShareBone", side + "ToeBase", 1)
    rest = lambda k: rig.data.bones[k].head_local
    upper = (rest(fore) - rest(arm)).normalized()
    lower = (rest(hand) - rest(fore)).normalized()
    shares = list(rig.get("afterglow_upperarm_twist", [0.35, 1.0]))
    for j in (1, 2):
        twist(cc + "UpperarmTwist0" + str(j), arm, upper, shares[j - 1] - (shares[0] if j == 2 else 1.0))
        twist(cc + "ForearmTwist0" + str(j), hand, lower, 1 / 3)

# The glTF importer keeps the DQS mask as a point attribute, but does not
# connect it to a preserve-volume armature. Blend the two deformations per point.
data = np.empty(len(bo.data.vertices), "f")
bo.data.attributes["_DQS"].data.foreach_get("value", data)
mask = bo.vertex_groups.new(name="Volume preservation")
quant = np.rint(data * 4096).astype(int)
order = np.argsort(quant)
for k, j, count in zip(*np.unique(quant[order], return_index=True, return_counts=True)):
    if k:
        mask.add(order[j : j + count].tolist(), float(k) / 4096, "REPLACE")
mod = bo.modifiers.new("Blended dual quaternion skin", "ARMATURE")
mod.object = rig
mod.use_deform_preserve_volume = True
mod.use_multi_modifier = True
mod.vertex_group = mask.name
for o in coll.objects:
    o.hide_set(True)
bpy.context.view_layer.update()
print(
    "Pose drivers",
    len(keydata.animation_data.drivers),
    "helper channels",
    len(rig.animation_data.drivers),
    "rest",
    max(abs(k.value) for k in list(keydata.key_blocks)[1:]),
)
assert max(abs(k.value) for k in list(keydata.key_blocks)[1:]) < 0.00005
for owner in [keydata, rig, *coll.objects]:
    if owner.animation_data:
        for f in owner.animation_data.drivers:
            assert f.driver.is_valid and f.driver.is_simple_expression, (
                owner.name,
                f.data_path,
                f.driver.expression,
            )
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(root / "after" / (name + ".blend")), compress=True)
