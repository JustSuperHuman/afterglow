import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

name, tag = sys.argv[sys.argv.index("--") + 1 :]
root = Path(__file__).resolve().parents[1] / "artifacts/color-finish"
folder = root / tag
prefix = root / "review" / f"{tag}-{name}"
prefix.parent.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(Path(folder, f"{name}.glb").resolve()))
s = bpy.context.scene
s.render.engine = "CYCLES"
s.cycles.samples = 24
s.cycles.use_denoising = True
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.refresh_devices()
    if any(d.type == "OPTIX" for d in prefs.devices):
        for d in prefs.devices:
            d.use = d.type == "OPTIX"
        s.cycles.device = "GPU"
except (KeyError, TypeError, RuntimeError) as error:
    print(f"Using CPU rendering because OptiX was unavailable ({error}).")
s.render.resolution_x = 1280
s.render.resolution_y = 900
s.render.resolution_percentage = 100
s.world = bpy.data.worlds.new("Studio")
s.world.use_nodes = True
s.world.node_tree.nodes["Background"].inputs[0].default_value = (0.22, 0.24, 0.27, 1)
s.world.node_tree.nodes["Background"].inputs[1].default_value = 0.72


def aim(o, t):
    o.rotation_euler = (Vector(t) - o.location).to_track_quat("-Z", "Y").to_euler()


for pos, e, size in [
    ((-0.9, -1.8, 2.5), 90, 1.25),
    ((1.4, -0.7, 1.8), 45, 1),
    ((0.3, 1.5, 2.4), 95, 1.15),
]:
    d = bpy.data.lights.new("Softbox", "AREA")
    d.energy = e
    d.size = size
    o = bpy.data.objects.new("Softbox", d)
    s.collection.objects.link(o)
    o.location = pos
    aim(o, (0, 0, 1.5))
d = bpy.data.cameras.new("cam")
o = bpy.data.objects.new("cam", d)
s.collection.objects.link(o)
s.camera = o
d.type = "ORTHO"
s.render.use_persistent_data = True
f = name.startswith("ms")
views = [
    ("portrait", (0, -0.06, 1.662 if f else 1.691), 18, 3, 0.368 if f else 0.446),
    ("fabric", (0.019, -0.07, 1.31 if f else 0.935), 18, 2, 0.337 if f else 0.459),
]
for label, t, az, el, scale in views:
    a, b = math.radians(az), math.radians(el)
    o.location = (
        Vector(t) + Vector((math.sin(a) * math.cos(b), -math.cos(a) * math.cos(b), math.sin(b))) * 2
    )
    aim(o, t)
    d.ortho_scale = scale
    s.render.filepath = str(Path(f"{prefix}-{label}.png").resolve())
    bpy.ops.render.render(write_still=True)
