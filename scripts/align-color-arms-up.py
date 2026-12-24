"""Align reviewed raised-arm Tripo sculpts in the existing character's space."""
import argparse
import bpy
import json
import math
import numpy as np
import sys
from pathlib import Path
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/color-arms-up-v2"
parser = argparse.ArgumentParser()
parser.add_argument("character")
parser.add_argument("--no-render", action="store_true")
parser.add_argument("--source", type=Path)
parser.add_argument("--output-root", type=Path)
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
donor_file=OUT/args.character/"tripo-arms-up.glb"
if args.output_root:
    OUT=args.output_root
folder = OUT / args.character
folder.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(args.source or ROOT / "assets/public/models" / (args.character + ".glb")))
original = set(bpy.context.scene.objects)
rig = next(o for o in original if o.type == "ARMATURE")
heads = {b.name: rig.matrix_world @ b.head_local for b in rig.data.bones}
for obj in original:
    if obj.type == "MESH" and obj.data.shape_keys:
        for key in obj.data.shape_keys.key_blocks[1:]:
            key.value = 0
source = np.concatenate([np.array([o.matrix_world @ v.co for v in o.data.vertices]) for o in original if o.type == "MESH" and o.name in ["Body", "Head", "Hair", "Headband"]])
bpy.ops.import_scene.gltf(filepath=str(donor_file))
donors = [o for o in bpy.context.scene.objects if o not in original and o.type == "MESH"]
bpy.ops.object.select_all(action="DESELECT")
for obj in donors:
    obj.select_set(True)
bpy.context.view_layer.objects.active = donors[0]
bpy.ops.object.join()
donor = donors[0]
donor.name = "Raised arm donor"
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
p = np.array([v.co[:] for v in donor.data.vertices])
if np.ptp(p[:, 1]) > np.ptp(p[:, 0]):
    rotation = np.array(Matrix.Rotation(-math.pi / 2, 3, "Z"))
    p = p @ rotation.T
p[:, 0] -= (p[:, 0].min() + p[:, 0].max()) / 2
p[:, 2] -= p[:, 2].min()
height = p[np.abs(p[:, 0]) < .08 * np.ptp(p[:, 2]), 2].max()
scale = (source[:, 2].max() - source[:, 2].min()) / height
p *= scale
p[:, 2] += source[:, 2].min()
mid = (p[:, 2] > heads["Spine2"].z - .04) & (p[:, 2] < heads["Spine2"].z + .04) & (np.abs(p[:, 0]) < .12)
source_mid = (source[:, 2] > heads["Spine2"].z - .04) & (source[:, 2] < heads["Spine2"].z + .04) & (np.abs(source[:, 0]) < .12)
p[:, 1] += (np.quantile(source[source_mid, 1], .05) + np.quantile(source[source_mid, 1], .95) - np.quantile(p[mid, 1], .05) - np.quantile(p[mid, 1], .95)) / 2
axes = {}
for side, sign in [("Left", 1), ("Right", -1)]:
    arm = heads[side + "Arm"]
    # Fit the humerus, not the forearm: generated elbows are not perfectly straight.
    region = (p[:, 0] * sign > .26) & (p[:, 0] * sign < .43) & (p[:, 2] > arm.z - .10)
    values = p[region]
    center = values.mean(0)
    _, _, vectors = np.linalg.svd(values - center, full_matrices=False)
    axis = vectors[0]
    if axis[0] * sign < 0:
        axis *= -1
    anchor = center + axis * ((arm.x - center[0]) / axis[0])
    sections=[]
    for x in np.arange(.22,.65,.025):
        selected=p[(np.abs(p[:,0]*sign-x)<.009)&(p[:,2]>arm.z-.10)]
        if len(selected):
            sections.append({"x":float(x),"center":((np.quantile(selected,.05,axis=0)+np.quantile(selected,.95,axis=0))/2).tolist(),"span":np.ptp(selected,axis=0).tolist()})
    centers=np.array([section['center'] for section in sections if .27<=section['x']<=.42])
    independent=np.abs(centers[:,0])
    yline=np.polyfit(independent,centers[:,1],1)
    zline=np.polyfit(independent,centers[:,2],1)
    axis=np.array([sign,yline[0],zline[0]]);axis/=np.linalg.norm(axis)
    anchor=np.array([arm.x,np.polyval(yline,abs(arm.x)),np.polyval(zline,abs(arm.x))])
    axes[side] = {"axis": axis.tolist(), "anchor": anchor.tolist(), "angleDegrees": float(math.degrees(math.atan2(axis[2], abs(axis[0])))),"sections":sections}
donor.data.vertices.foreach_set("co", p.ravel())
donor.data.update()
for obj in original:
    obj.hide_render = True
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "SINGLE"
scene.display.shading.single_color = (.57, .62, .68)
scene.display.shading.show_cavity = True
scene.display.shading.show_shadows = True
scene.render.resolution_x = 1200
scene.render.resolution_y = 1400
scene.render.resolution_percentage = 100
camera_data = bpy.data.cameras.new("Arm donor review")
camera_data.type = "ORTHO"
camera_data.ortho_scale = 2.42
camera = bpy.data.objects.new("Arm donor review", camera_data)
scene.collection.objects.link(camera)
scene.camera = camera
target = Vector((0, 0, 1.08))
for view, offset in [("front", (0, -5, .04)), ("oblique", (3, -5, .04)), ("side", (5, 0, .04)), ("back", (0, 5, .04))]:
    if args.no_render:
        break
    camera.location = target + Vector(offset)
    camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(folder / ("donor-" + view + ".png"))
    bpy.ops.render.render(write_still=True)
report = {"character": args.character, "scale": scale, "bounds": [p.min(0).tolist(), p.max(0).tolist()], "axes": axes, "bones": {k: list(v) for k, v in heads.items()}}
(folder / "alignment.json").write_text(json.dumps(report, indent=2))
bpy.ops.wm.save_as_mainfile(filepath=str(folder / "aligned.blend"), compress=True)
print("ALIGNED_ARMS_UP", json.dumps({"scale": scale, "axes": {k:{n:v for n,v in axis.items() if n!='sections'} for k,axis in axes.items()}}), flush=True)
