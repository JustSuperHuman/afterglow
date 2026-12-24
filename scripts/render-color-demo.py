"""Cycles studio for the matching left and right performances. Run in background Blender."""

import math
import re
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

root = Path(__file__).resolve().parents[1] / "artifacts/color-finish"
who = sys.argv[sys.argv.index("--") + 1]
cache = root / "demo" / who
output = cache / "frames"
output.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
frames = np.load(cache / "motion.npz")
names = frames["names"].tolist()
conv = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
cinv = conv.inverted()
models = []
for tag in ["before", "after"]:
    old = set(scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(root / tag / (who + ".glb")))
    objs = set(scene.objects) - old
    rig = next(o for o in objs if o.type == "ARMATURE")
    body = next(o for o in objs if o.type == "MESH" and o.name.startswith("Body"))
    # Replace the render mesh with the exact per-vertex deformation of the player.
    body.hide_render = True
    group = bpy.data.objects.new(tag, None)
    scene.collection.objects.link(group)
    for o in objs:
        if not o.parent:
            o.parent = group
    work = []
    for pb in rig.pose.bones:
        if pb.name not in names:
            continue
        B = rig.matrix_world @ pb.bone.matrix_local
        par = pb.parent
        while par and par.name not in names:
            par = par.parent
        work.append(
            (pb, names.index(pb.name), names.index(par.name) if par else None, B.copy(), B.inverted())
        )
    data = np.load(cache / (tag + "-mesh.npz"))
    f, uv = data["f"], data["uv"]
    me = bpy.data.meshes.new(tag + " skin")
    me.vertices.add(len(uv))
    me.loops.add(f.size)
    me.polygons.add(len(f))
    me.loops.foreach_set("vertex_index", f.ravel())
    me.polygons.foreach_set("loop_start", np.arange(0, f.size, 3, dtype="i"))
    me.polygons.foreach_set("loop_total", np.full(len(f), 3, "i"))
    me.vertices.foreach_set("co", np.load(cache / (tag + "-000.npz"))["v"].ravel())
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    ob = bpy.data.objects.new("Evaluated " + tag, me)
    scene.collection.objects.link(ob)
    ob.parent = group
    for name in data["materials"]:
        matches = [
            m
            for m in body.data.materials
            if re.sub(r"\.\d{3}$", "", m.name) == re.sub(r"\.\d{3}$", "", str(name))
        ]
        assert len(matches) == 1
        me.materials.append(matches[0])
    me.polygons.foreach_set("material_index", data["mat"])
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv[f.ravel()].ravel())
    col = me.color_attributes.new("Color", "FLOAT_COLOR", "POINT")
    col.data.foreach_set("color", np.ones(len(uv) * 4, dtype="f"))
    me.color_attributes.active_color = col
    models.append((tag, group, work, me))

s = scene
s.render.engine = "CYCLES"
s.cycles.samples = 12
s.cycles.use_denoising = True
s.cycles.max_bounces = 4
s.cycles.transparent_max_bounces = 14
s.render.use_persistent_data = True
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.refresh_devices()
for dev in prefs.devices:
    dev.use = dev.type == "OPTIX"
if any(d.use for d in prefs.devices):
    s.cycles.device = "GPU"
s.world = bpy.data.worlds.new("Studio")
s.world.use_nodes = True
tree = s.world.node_tree
light = tree.nodes["Background"]
light.inputs[0].default_value = (0.49, 0.54, 0.65, 1)
light.inputs[1].default_value = 0.52
coords = tree.nodes.new("ShaderNodeTexCoord")
xyz = tree.nodes.new("ShaderNodeSeparateXYZ")
tree.links.new(coords.outputs["Window"], xyz.inputs[0])
ramp = tree.nodes.new("ShaderNodeValToRGB")
tree.links.new(xyz.outputs["Y"], ramp.inputs[0])
for e, col in zip(ramp.color_ramp.elements, [(0.295, 0.342, 0.39, 1), (0.088, 0.113, 0.152, 1)]):
    e.color = col
back = tree.nodes.new("ShaderNodeBackground")
tree.links.new(ramp.outputs[0], back.inputs[0])
ray = tree.nodes.new("ShaderNodeLightPath")
mix = tree.nodes.new("ShaderNodeMixShader")
tree.links.new(ray.outputs["Is Camera Ray"], mix.inputs[0])
tree.links.new(light.outputs[0], mix.inputs[1])
tree.links.new(back.outputs[0], mix.inputs[2])
tree.links.new(mix.outputs[0], tree.nodes["World Output"].inputs[0])
lights = []
for dr, power, angle, tint in [
    ((0.65, 1, -0.97), 3.3, 0.67, (1, 0.924, 0.856)),
    ((-0.92, 1, -0.18), 1.23, 0.84, (0.84, 0.93, 1)),
    ((-0.5, -1, -0.73), 3.2, 0.47, (0.93, 0.964, 1)),
]:
    d = bpy.data.lights.new("Softbox", "SUN")
    d.energy = power
    d.angle = angle
    d.color = tint
    o = bpy.data.objects.new("Softbox", d)
    s.collection.objects.link(o)
    lights.append((o, Vector(dr)))

cam = bpy.data.cameras.new("Ortho")
co = bpy.data.objects.new("Studio camera", cam)
s.collection.objects.link(co)
s.camera = co
cam.type = "ORTHO"
s.render.resolution_x = 2304
s.render.resolution_y = 900
s.render.resolution_percentage = 100
s.render.image_settings.file_format = "PNG"
s.render.image_settings.compression = 12
s.render.image_settings.color_mode = "RGB"
order = frames["priority"].tolist()
if "preview" not in sys.argv:
    order += [i for i in range(len(frames["mat"])) if i not in order]
for i in order:
    dest = output / f"{i:03}.png"
    if dest.exists() and "redo" not in sys.argv:
        continue
    m = frames["mat"][i]
    bones = [conv @ Matrix(v.tolist()) @ cinv for v in m]
    inv = [v.inverted_safe() for v in bones]
    az = math.radians(frames["angles"][i])
    x = Vector((math.cos(az), math.sin(az), 0))
    view = Vector((math.sin(az), -math.cos(az), 0))
    for o, dr in lights:
        o.rotation_euler = (
            (x * dr.x - view * dr.y + Vector((0, 0, dr.z))).to_track_quat("-Z", "Y").to_euler()
        )
    width = frames["scales"][i]
    target = Vector(frames["centers"][i])
    co.location = target + (view + Vector((0, 0, 0.065 if i < 144 else 0.035))) * 3
    co.rotation_euler = (target - co.location).to_track_quat("-Z", "Y").to_euler()
    cam.ortho_scale = width * 2304 / 900
    for j, (tag, group, work, me) in enumerate(models):
        group.location = x * (j - 0.5) * width * 1404 / 900
        for pb, idx, par, B, bi in work:
            pb.matrix_basis = bi @ (bones[idx] if par is None else inv[par] @ bones[idx]) @ B
        cachefile = cache / f"{tag}-{i:03}.npz"
        for _ in range(120):
            if cachefile.exists():
                break
            time.sleep(1)
        with np.load(cachefile) as data:
            me.vertices.foreach_set("co", data["v"].ravel())
            me.update()
            me.normals_split_custom_set_from_vertices(data["n"])
    s.render.filepath = str(dest)
    bpy.ops.render.render(write_still=True)
